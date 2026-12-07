"""The bundle and the AI Runtime workload files.

These are YAML the suite never executes, and bundle validation only checks the
schema: it accepts a classic cluster, a script that does not exist, and two
dependency lists that disagree -- all of which fail at run time, after GPUs
are provisioned.  The invariants are checked here instead.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parent.parent
BUNDLE = yaml.safe_load((REPO / "databricks.yml").read_text())
JOBS = BUNDLE["resources"]["jobs"]
PIPELINE = JOBS["slm_finetuning_pipeline"]
TASKS = {t["task_key"]: t for t in PIPELINE["tasks"]}
AIR_WORKLOADS = sorted((REPO / "air").glob("*.yaml"))

ACCELERATORS = {"GPU_1xA10", "GPU_1xH100", "GPU_8xH100", "GPU_8xB300"}
GPU_STAGES = ["train", "evaluate", "package"]

# Fields that only exist on classic compute.
_CLASSIC_KEYS = {
    "job_clusters", "job_cluster_key", "new_cluster", "existing_cluster_id",
    "spark_version", "node_type_id",
}


def _keys(node):
    if isinstance(node, dict):
        for key, value in node.items():
            yield key
            yield from _keys(value)
    elif isinstance(node, list):
        for item in node:
            yield from _keys(item)


def _requirement_lines(path: Path) -> list[str]:
    return [
        line.split("#", 1)[0].strip()
        for line in path.read_text().splitlines()
        if line.split("#", 1)[0].strip()
    ]


RUNTIME_REQUIREMENTS = _requirement_lines(REPO / "requirements_runtime.txt")


def _environment(job: dict, key: str) -> dict:
    return next(e["spec"] for e in job["environments"] if e["environment_key"] == key)


# ---------------------------------------------------------------------------
# Compute
# ---------------------------------------------------------------------------

def test_bundle_defines_no_classic_compute():
    found = _CLASSIC_KEYS & set(_keys(BUNDLE))
    assert not found, f"classic compute fields in databricks.yml: {sorted(found)}"


@pytest.mark.parametrize("variable", ["accelerator_type", "stage_accelerator_type"])
def test_default_accelerators_are_real_ai_runtime_types(variable):
    assert BUNDLE["variables"][variable]["default"] in ACCELERATORS


def test_the_stages_run_in_order():
    assert list(TASKS) == ["train", "evaluate", "package", "register_and_deploy"]
    for upstream, task in zip(list(TASKS), list(TASKS)[1:]):
        assert TASKS[task]["depends_on"] == [{"task_key": upstream}]


@pytest.mark.parametrize("stage", GPU_STAGES)
def test_gpu_stages_are_ai_runtime_tasks_running_shipped_scripts(stage):
    task = TASKS[stage]
    spec = task["ai_runtime_task"]
    artifact = BUNDLE["artifacts"]["code"]

    assert task["environment_key"] == "gpu"
    assert spec["code_source_path"] == artifact["files"][0]["source"]
    (deployment,) = spec["deployments"]
    script = REPO / deployment["command_path"]
    assert script.is_file() and os.access(script, os.X_OK), script
    assert deployment["command_path"].split("/")[1] in artifact["include"]


def test_code_artifact_includes_only_real_directories():
    for included in BUNDLE["artifacts"]["code"]["include"]:
        assert (REPO / included).is_dir(), included


def test_every_stage_has_its_own_mlflow_run():
    names = [TASKS[s]["ai_runtime_task"]["mlflow_run"] for s in GPU_STAGES]
    assert len(set(names)) == len(names)


@pytest.mark.parametrize("job_key, task_key", [
    ("slm_finetuning_pipeline", "register_and_deploy"),
    ("slm_endpoint_monitoring", "monitor"),
])
def test_serverless_tasks_run_existing_scripts_in_a_defined_environment(job_key, task_key):
    job = JOBS[job_key]
    task = next(t for t in job["tasks"] if t["task_key"] == task_key)
    assert (REPO / task["spark_python_task"]["python_file"]).is_file()
    assert _environment(job, task["environment_key"])


# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------

def test_gpu_environment_matches_requirements_runtime():
    spec = _environment(PIPELINE, "gpu")
    assert spec["base_environment"] == "databricks_ai_v6"
    assert spec["dependencies"] == RUNTIME_REQUIREMENTS


@pytest.mark.parametrize("path", AIR_WORKLOADS, ids=lambda p: p.name)
def test_air_workload_environment_matches_requirements_runtime(path):
    workload = yaml.safe_load(path.read_text())
    assert workload["environment"]["version"] == "databricks_ai_v6"
    assert workload["environment"]["dependencies"] == RUNTIME_REQUIREMENTS


def test_runtime_requirements_never_pin_torch():
    """Overriding the environment's CUDA-matched torch build breaks it."""
    names = {re.split(r"[<>=!~ ]", r, maxsplit=1)[0].lower() for r in RUNTIME_REQUIREMENTS}
    assert "torch" not in names


def test_the_lock_ci_runs_satisfies_the_runtime_floors():
    """CI installs requirements.txt; it must be a set the runtime floors accept."""
    from packaging.requirements import Requirement

    pins = {}
    for line in _requirement_lines(REPO / "requirements.txt"):
        req = Requirement(line)
        (spec,) = req.specifier
        pins[req.name.lower()] = spec.version

    for line in RUNTIME_REQUIREMENTS:
        req = Requirement(line)
        name = req.name.lower()
        assert name in pins, f"{name} is required at runtime but not pinned in requirements.txt"
        assert req.specifier.contains(pins[name]), (
            f"requirements.txt pins {name}=={pins[name]}, outside the runtime's {req.specifier}"
        )


# ---------------------------------------------------------------------------
# AI Runtime workloads (`databricks air run`)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("path", AIR_WORKLOADS, ids=lambda p: p.name)
def test_air_workload_runs_a_script_that_ships_in_the_snapshot(path):
    workload = yaml.safe_load(path.read_text())
    snapshot = workload["code_source"]["snapshot"]
    root = (path.parent / snapshot["root_path"]).resolve()
    assert root == REPO

    script = re.search(r"\$CODE_SOURCE_PATH/(\S+)", workload["command"]).group(1)
    assert (root / script).is_file()
    assert script.split("/", 1)[0] in snapshot["include_paths"]
    assert re.fullmatch(r"[A-Za-z0-9_-]{1,100}", workload["experiment_name"])


# ---------------------------------------------------------------------------
# One config source
# ---------------------------------------------------------------------------

def test_pipeline_config_has_one_source():
    """The serverless stages must not take a config the GPU stages don't see."""
    assert "config_path" not in BUNDLE["variables"]
    for job in JOBS.values():
        assert "parameters" not in job, "job parameters cannot reach an ai_runtime_task"
        for task in job["tasks"]:
            params = task.get("spark_python_task", {}).get("parameters", [])
            assert "--config_path" not in params, task["task_key"]


def test_pipeline_env_default_config_exists(monkeypatch):
    from src.utils.pipeline_env import pipeline_config_path

    monkeypatch.delenv("SLM_CONFIG_PATH", raising=False)
    path = pipeline_config_path(REPO)
    assert path.is_file()
    assert path.parent == REPO / "configs"


def test_environment_overrides_pipeline_env_like_the_shell_does(monkeypatch):
    from src.utils.pipeline_env import pipeline_config_path

    monkeypatch.setenv("SLM_CONFIG_PATH", "configs/sft_llama3_config.yaml")
    assert pipeline_config_path(REPO) == REPO / "configs/sft_llama3_config.yaml"


# ---------------------------------------------------------------------------
# Target isolation
# ---------------------------------------------------------------------------
#
# When dev and prod resolved to the same UC model and endpoint, running the dev
# pipeline moved prod's "champion" alias and redeployed prod's endpoint.

TARGETS = sorted(BUNDLE["targets"])


def _resolved(target: str) -> dict:
    """Variable values for *target*: defaults overlaid with its overrides."""
    values = {k: v.get("default") for k, v in BUNDLE["variables"].items()}
    values.update(BUNDLE["targets"][target].get("variables") or {})
    return values


@pytest.mark.parametrize("key", ["experiment_name", "endpoint_name"])
def test_every_target_has_its_own(key):
    resolved = {t: _resolved(t)[key] for t in TARGETS}
    assert len(set(resolved.values())) == len(TARGETS), resolved


def test_every_target_registers_its_own_model():
    models = {t: "{catalog}.{schema}.{model_name}".format(**_resolved(t)) for t in TARGETS}
    assert len(set(models.values())) == len(TARGETS), models


def test_unqualified_defaults_point_at_dev_not_prod():
    """A target added without overrides must not inherit prod's resources."""
    defaults = {k: v.get("default") for k, v in BUNDLE["variables"].items()}
    prod = _resolved("prod")
    for key in ("experiment_name", "schema", "endpoint_name"):
        assert defaults[key] != prod[key], f"default {key} is prod's"


def test_registration_receives_the_targets_model_name():
    """The GPU stages cannot be given it; the serverless task that registers is."""
    params = TASKS["register_and_deploy"]["spark_python_task"]["parameters"]
    assert params[params.index("--model_name") + 1] == "${var.catalog}.${var.schema}.${var.model_name}"
    assert params[params.index("--endpoint_name") + 1] == "${var.endpoint_name}"


def test_deploy_only_accepts_its_own_targets_training_run():
    params = TASKS["register_and_deploy"]["spark_python_task"]["parameters"]
    expected = params[params.index("--expected_run_name") + 1]
    assert expected == TASKS["train"]["ai_runtime_task"]["mlflow_run"]


def test_gpu_stages_share_their_targets_experiment():
    """Their manifest guard compares experiments, so they must all log to one."""
    experiments = {TASKS[s]["ai_runtime_task"]["experiment"] for s in GPU_STAGES}
    assert experiments == {"${var.experiment_name}"}


def test_the_pipeline_never_runs_concurrently_with_itself():
    assert PIPELINE["max_concurrent_runs"] == 1
