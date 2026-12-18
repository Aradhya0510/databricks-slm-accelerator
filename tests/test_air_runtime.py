"""The AI Runtime integration: launching, the run manifest, and command scripts."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from src.engine.launch import build_torchrun_argv
from src.utils.manifest import (
    ManifestMismatch,
    check_manifest_experiment,
    check_manifest_run,
    read_run_manifest,
    update_run_manifest,
    write_run_manifest,
)

REPO = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# torchrun relaunch
# ---------------------------------------------------------------------------

def test_single_node_runs_standalone():
    argv = build_torchrun_argv("jobs/train.py", ["--config_path", "c.yaml"], 8, env={})

    assert argv[:4] == [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=8"]
    assert "--standalone" in argv
    assert not any(a.startswith("--rdzv") for a in argv)
    assert argv[-3:] == ["jobs/train.py", "--config_path", "c.yaml"]


def test_multi_node_uses_a_static_rendezvous_on_the_ai_runtime_master():
    # c10d rendezvous hangs on AI Runtime: it gives the workers the rank-0
    # node's hostname, and every node is called main.host.local.
    env = {"NUM_NODES": "2", "NODE_RANK": "1", "MASTER_ADDR": "10.0.0.5", "MASTER_PORT": "7501"}
    argv = build_torchrun_argv("jobs/train.py", [], 8, env=env)

    assert "--nnodes=2" in argv
    assert "--node_rank=1" in argv
    assert "--master_addr=10.0.0.5" in argv
    assert "--master_port=7501" in argv
    assert not any(a.startswith("--rdzv") for a in argv)
    assert "--standalone" not in argv


def test_multi_node_without_a_node_rank_fails_clearly():
    # The old c10d launch hung silently on AI Runtime; failing names the fix.
    env = {"NUM_NODES": "2", "MASTER_ADDR": "10.0.0.5", "MASTER_PORT": "7501"}
    with pytest.raises(RuntimeError, match="NODE_RANK is not set"):
        build_torchrun_argv("jobs/train.py", [], 8, env=env)


def test_multi_node_without_a_master_fails_clearly():
    with pytest.raises(RuntimeError, match="MASTER_ADDR"):
        build_torchrun_argv("jobs/train.py", [], 8, env={"NUM_NODES": "2"})


def _load_train_job():
    import importlib.util

    spec = importlib.util.spec_from_file_location("train_job", REPO / "jobs/train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def train_job(monkeypatch):
    """jobs/train.py with torchrun and training recorded rather than run."""
    job = _load_train_job()
    calls = {}

    def fake_run_torchrun(script, args, nproc):
        calls["torchrun"] = (script, args, nproc)
        return 0

    def fake_train(config_path):
        calls["train"] = config_path
        return {"run_id": "r1", "metrics": {}}

    monkeypatch.setattr("src.engine.launch.run_torchrun", fake_run_torchrun)
    monkeypatch.setattr("src.pipeline.train", fake_train)
    for var in ("LOCAL_RANK", "NUM_NODES", "LOCAL_WORLD_SIZE"):
        monkeypatch.delenv(var, raising=False)
    return job, calls


def test_a_multi_gpu_node_relaunches_under_torchrun(train_job, monkeypatch):
    job, calls = train_job
    monkeypatch.setattr("src.utils.environment.gpus_per_node", lambda: 8)
    monkeypatch.setattr(sys, "argv", ["train.py", "--config_path", "configs/sft_phi3_config.yaml"])

    assert job.main() == 0
    script, args, nproc = calls["torchrun"]
    assert nproc == 8
    # Absolute, because the workers start from torchrun's working directory.
    assert Path(args[1]).is_absolute()
    assert args[1] == str(REPO / "configs/sft_phi3_config.yaml")
    assert "train" not in calls


def test_a_launched_worker_trains_instead_of_relaunching(train_job, monkeypatch):
    job, calls = train_job
    monkeypatch.setattr("src.utils.environment.gpus_per_node", lambda: 8)
    monkeypatch.setenv("LOCAL_RANK", "2")
    monkeypatch.setattr(sys, "argv", ["train.py", "--config_path", "configs/sft_phi3_config.yaml"])

    assert job.main() == 0
    assert "torchrun" not in calls
    assert calls["train"] == str(REPO / "configs/sft_phi3_config.yaml")


def test_one_gpu_trains_in_process_with_the_pipeline_env_config(train_job, monkeypatch):
    job, calls = train_job
    monkeypatch.setattr("src.utils.environment.gpus_per_node", lambda: 1)
    monkeypatch.delenv("SLM_CONFIG_PATH", raising=False)
    monkeypatch.setattr(sys, "argv", ["train.py"])

    assert job.main() == 0
    assert calls["train"] == str(REPO / "configs/sft_phi3_config.yaml")


def test_multiple_nodes_relaunch_even_with_one_gpu_each(train_job, monkeypatch):
    job, calls = train_job
    monkeypatch.setattr("src.utils.environment.gpus_per_node", lambda: 1)
    monkeypatch.setenv("NUM_NODES", "2")
    monkeypatch.setattr(sys, "argv", ["train.py"])

    assert job.main() == 0
    assert calls["torchrun"][2] == 1


# ---------------------------------------------------------------------------
# Run manifest
# ---------------------------------------------------------------------------

def test_manifest_round_trips(tmp_path):
    results = tmp_path / "results"
    write_run_manifest(str(results), run_id="abc", run_name="dev-train", task_type="dpo")

    assert read_run_manifest(str(results)) == {
        "run_id": "abc", "run_name": "dev-train", "task_type": "dpo",
    }
    assert not list(results.glob("*.partial"))


def test_update_merges_into_the_existing_manifest(tmp_path):
    write_run_manifest(str(tmp_path), run_id="abc", run_name="dev-train")
    update_run_manifest(str(tmp_path), serving_model_uri="models:/m-1")

    assert read_run_manifest(str(tmp_path)) == {
        "run_id": "abc", "run_name": "dev-train", "serving_model_uri": "models:/m-1",
    }


def test_update_needs_a_training_manifest_to_attach_to(tmp_path):
    with pytest.raises(FileNotFoundError, match="Train first"):
        update_run_manifest(str(tmp_path), model_version="3")


def test_manifest_from_another_target_is_refused_by_name():
    with pytest.raises(ManifestMismatch, match="dev-train"):
        check_manifest_run({"run_id": "a", "run_name": "dev-train"}, "prod-train")
    check_manifest_run({"run_id": "a", "run_name": "prod-train"}, "prod-train")
    check_manifest_run({"run_id": "a"}, None)


def test_manifest_from_another_experiment_is_refused():
    """GPU stages cannot be told a run name; their experiment identifies the target."""
    with pytest.raises(ManifestMismatch, match="experiment 11"):
        check_manifest_experiment({"run_id": "a", "experiment_id": "11"}, "22")
    check_manifest_experiment({"run_id": "a", "experiment_id": "22"}, "22")
    check_manifest_experiment({"run_id": "a", "experiment_id": "11"}, None)


# ---------------------------------------------------------------------------
# Command scripts, in both layouts AI Runtime extracts
# ---------------------------------------------------------------------------

SCRIPTS = {
    "train.sh": "jobs/train.py",
    "evaluate.sh": "jobs/evaluate.py",
    "package.sh": "jobs/package.py",
}


@pytest.fixture
def fake_python(tmp_path):
    """A `python` on PATH that records its working directory and arguments."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "python.log"
    shim = bin_dir / "python"
    shim.write_text(f'#!/usr/bin/env bash\necho "$PWD $*" > "{log}"\n')
    shim.chmod(0o755)
    return bin_dir, log


def _layout(tmp_path, tarball: bool) -> tuple[Path, Path]:
    """Return (extracted root, $CODE_SOURCE_PATH) for one of the two layouts."""
    root = tmp_path / "extracted"
    for entry in ("src", "jobs", "configs"):
        shutil.copytree(REPO / entry, root / entry,
                        ignore=shutil.ignore_patterns("__pycache__"))
    # A `databricks air run` snapshot points at the repo; the bundle's tarball
    # extracts src/, jobs/, configs/ side by side and points at the first one.
    return root, (root / "configs" if tarball else root)


@pytest.mark.parametrize("tarball", [False, True], ids=["air-snapshot", "bundle-tarball"])
@pytest.mark.parametrize("script, entry_point", SCRIPTS.items())
def test_command_script_runs_its_entry_point_from_the_project_root(
    tmp_path, fake_python, script, entry_point, tarball,
):
    bin_dir, log = fake_python
    root, code_source = _layout(tmp_path, tarball)

    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}",
           "CODE_SOURCE_PATH": str(code_source)}
    env.pop("SLM_CONFIG_PATH", None)
    subprocess.run(["bash", str(root / "jobs/air" / script)], env=env, check=True)

    cwd, *args = log.read_text().split()
    assert Path(cwd) == root
    assert args == [entry_point, "--config_path", "configs/sft_phi3_config.yaml"]


def test_command_script_takes_the_config_from_the_environment(tmp_path, fake_python):
    """`databricks air run --override env_variables.SLM_CONFIG_PATH=...` works."""
    bin_dir, log = fake_python
    root, code_source = _layout(tmp_path, tarball=False)

    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}",
           "CODE_SOURCE_PATH": str(code_source),
           "SLM_CONFIG_PATH": "configs/sft_llama3_config.yaml"}
    subprocess.run(["bash", str(root / "jobs/air/train.sh")], env=env, check=True)

    assert log.read_text().split()[-1] == "configs/sft_llama3_config.yaml"


# ---------------------------------------------------------------------------
# jobs/monitor.py exit status
# ---------------------------------------------------------------------------

def _run_monitor(monkeypatch, outcome):
    import runpy

    from src import pipeline

    def fake_monitor(config_path, endpoint_name=None, output_path=None, fail_on_breach=False):
        if outcome == "breach":
            raise pipeline.ThresholdBreach("error_rate=0.4 exceeds 0.05")
        return {"threshold_breaches": [], "status": "OK"}

    monkeypatch.setattr(pipeline, "monitor", fake_monitor)
    monkeypatch.setattr(sys, "argv", ["monitor.py", "--endpoint_name", "ep", "--fail_on_breach"])
    exits = []
    monkeypatch.setattr(sys, "exit", lambda code=0: exits.append(code))
    runpy.run_path(str(REPO / "jobs" / "monitor.py"), run_name="__main__")
    return exits


def test_healthy_monitoring_run_does_not_exit(monkeypatch):
    """sys.exit(0) is reported as a failed Databricks Python task."""
    assert _run_monitor(monkeypatch, "healthy") == []


def test_a_breach_fails_the_monitoring_run(monkeypatch):
    assert _run_monitor(monkeypatch, "breach") == [1]
