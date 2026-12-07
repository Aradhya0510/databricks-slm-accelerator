"""The Lakehouse app's AI Runtime job submission, against a fake workspace.

The request body is assembled by hand (the SDK in the Apps runtime can predate
ai_runtime_task), so nothing else checks it until a job fails to create.
"""

from __future__ import annotations

import io
import shlex
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("databricks.sdk")

REPO = Path(__file__).resolve().parent.parent


def _load_client_module():
    """Load the client by file: the app's utils package imports Streamlit."""
    import importlib.util

    path = REPO / "lakehouse_app" / "utils" / "databricks_client.py"
    spec = importlib.util.spec_from_file_location("slm_app_databricks_client", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DatabricksJobClient = _load_client_module().DatabricksJobClient


class _FakeWorkspace:
    """Workspace files: a project tree in, uploads recorded."""

    def __init__(self, files):
        self.files = files  # path -> bytes
        self.uploads = {}

    def mkdirs(self, path):
        pass

    def upload(self, path, content, format=None, overwrite=False):
        self.uploads[path] = content.read()

    def get_status(self, path):
        if path in self.files:
            return SimpleNamespace(path=path, object_type=SimpleNamespace(value="FILE"))
        if any(p.startswith(path + "/") for p in self.files):
            return SimpleNamespace(path=path, object_type=SimpleNamespace(value="DIRECTORY"))
        raise FileNotFoundError(path)

    def list(self, path, recursive=False):
        return [self.get_status(p) for p in self.files if p.startswith(path + "/")]

    def download(self, path):
        return io.BytesIO(self.files[path])


@pytest.fixture
def client():
    root = "/Workspace/Users/me/slm"
    ws = _FakeWorkspace({
        f"{root}/src/pipeline.py": b"# pipeline",
        f"{root}/jobs/train.py": b"# train",
        f"{root}/configs/sft.yaml": b"model: {}",
        f"{root}/requirements_runtime.txt": b"trl>=1.17",
        f"{root}/README.md": b"not shipped",
    })
    created = {}

    def do(method, path, body):
        created.update(method=method, path=path, body=body)
        return {"job_id": 42}

    c = DatabricksJobClient.__new__(DatabricksJobClient)
    c.workspace_client = SimpleNamespace(workspace=ws, api_client=SimpleNamespace(do=do))
    return c, ws, created, root


def test_training_job_bakes_the_config_into_its_command(client):
    c, ws, created, root = client
    cfg = "/Volumes/main/slm/results/configs/my job's.yaml"

    job_id = c.create_training_job(
        job_name="j1", config_path=cfg, project_path=root,
        experiment_name="/Users/me@x.com/slm", accelerator_type="GPU_8xH100",
        accelerator_count=16,
    )

    assert job_id == "42"
    script = ws.uploads[f"{root}/.air_jobs/j1.sh"].decode()
    # Quoted, so a path with spaces or quotes reaches argparse intact.
    assert f"--config_path {shlex.quote(cfg)}" in script
    assert 'cd "$CODE_SOURCE_PATH"' in script


def test_training_job_body_is_an_ai_runtime_task_on_the_ai_environment(client):
    c, ws, created, root = client
    c.create_training_job(
        job_name="j1", config_path="/Volumes/v/c.yaml", project_path=root,
        experiment_name="/Users/me@x.com/slm", accelerator_type="GPU_8xH100",
        accelerator_count=16,
    )
    body = created["body"]
    (task,) = body["tasks"]
    spec = task["ai_runtime_task"]

    assert created["path"] == "/api/2.2/jobs/create"
    assert spec["deployments"][0]["compute"] == {
        "accelerator_type": "GPU_8xH100", "accelerator_count": 16,
    }
    assert spec["experiment"] == "slm"
    assert spec["mlflow_experiment_directory"] == "/Workspace/Users/me@x.com"
    (env,) = body["environments"]
    assert env["spec"]["base_environment"] == "databricks_ai_v6"
    assert env["spec"]["dependencies"] == [f"-r {root}/requirements_runtime.txt"]
    assert body["max_concurrent_runs"] == 1


def test_code_tarball_ships_the_code_under_one_top_level_directory(client):
    """AI Runtime sets $CODE_SOURCE_PATH to the archive's first top-level entry."""
    c, ws, created, root = client
    c.create_training_job(
        job_name="j1", config_path="/Volumes/v/c.yaml", project_path=root,
        experiment_name="slm",
    )
    data = ws.uploads[f"{root}/.air_jobs/j1.tgz"]
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        names = sorted(tar.getnames())

    assert names == [
        "project/configs/sft.yaml",
        "project/jobs/train.py",
        "project/requirements_runtime.txt",
        "project/src/pipeline.py",
    ]
    assert created["body"]["tasks"][0]["ai_runtime_task"]["experiment"] == "slm"
