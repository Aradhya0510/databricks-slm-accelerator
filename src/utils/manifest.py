"""The hand-off between pipeline stages.

AI Runtime tasks cannot pass job task values, so the training run's identity
is written to a small JSON file in ``output.results_dir``, and registration
adds the version it created.  When that directory is a UC Volume, a later
task in the same job -- or a later manual run -- finds the model without
being told a run ID or version.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

MANIFEST_NAME = "run_manifest.json"


def manifest_path(results_dir: str) -> str:
    return os.path.join(results_dir, MANIFEST_NAME)


def write_run_manifest(results_dir: str, **fields: Any) -> str:
    """Atomically write *fields* as the run manifest and return its path."""
    os.makedirs(results_dir, exist_ok=True)
    path = manifest_path(results_dir)
    partial = f"{path}.partial"
    with open(partial, "w") as f:
        json.dump(fields, f, indent=2, sort_keys=True)
    os.replace(partial, path)
    return path


def read_run_manifest(results_dir: str) -> Dict[str, Any]:
    """Read the manifest written by the last training run into *results_dir*."""
    path = manifest_path(results_dir)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"No run manifest at {path}. Train first, or pass --run_id "
            f"explicitly. For a multi-task job, output.results_dir must be a "
            f"UC Volume path so every task sees the same file."
        )
    with open(path) as f:
        return json.load(f)


def update_run_manifest(results_dir: str, **fields: Any) -> str:
    """Merge *fields* into the existing manifest, atomically.

    Registration uses this to record the model version it created, so the
    deploy stage can find it.  There must already be a manifest: registration
    without a training run behind it has nothing to attach to.
    """
    manifest = read_run_manifest(results_dir)
    manifest.update(fields)
    return write_run_manifest(results_dir, **manifest)


class ManifestMismatch(RuntimeError):
    """The manifest was written by a different training run than expected."""


def check_manifest_run(manifest: Dict[str, Any], expected_run_name: Optional[str]) -> None:
    """Refuse a manifest written by some other pipeline's training run.

    ``output.results_dir`` comes from the config, and every bundle target uses
    the same config unless told otherwise, so dev and prod write their
    manifests to the same file.  Without this check a prod stage that started
    after a dev training run finished would pick up dev's model.  Failing is
    the safe outcome: the fix is to give each target its own ``results_dir``,
    or to pass ``--run_id`` explicitly.
    """
    if not expected_run_name:
        return

    actual = manifest.get("run_name")
    if actual != expected_run_name:
        raise ManifestMismatch(
            f"The run manifest was written by training run "
            f"{actual!r} (run_id {manifest.get('run_id')}), but this step expects "
            f"{expected_run_name!r}. Another pipeline shares this "
            f"output.results_dir. Give each target its own results_dir, or pass "
            f"--run_id explicitly."
        )


def platform_experiment_id() -> Optional[str]:
    """The experiment of the MLflow run AI Runtime created for this task, if any.

    An ``ai_runtime_task`` cannot be passed a per-target argument, but AI
    Runtime does hand each stage its own run as ``MLFLOW_RUN_ID``, created in
    the target's experiment.  That is enough to tell whose manifest this is.
    """
    run_id = os.environ.get("MLFLOW_RUN_ID")
    if not run_id:
        return None
    try:
        import mlflow

        return mlflow.MlflowClient().get_run(run_id).info.experiment_id
    except Exception as exc:  # noqa: BLE001 - a guard, not a requirement
        print(f"Note: could not read this task's MLflow run ({exc}); "
              f"skipping the manifest ownership check.")
        return None


def check_manifest_experiment(manifest: Dict[str, Any], experiment_id: Optional[str]) -> None:
    """Refuse a manifest whose training run lives in another experiment.

    Each bundle target logs to its own experiment, so a GPU stage whose run is
    in one experiment must not act on a training run from another -- that is
    the dev pipeline's manifest, read by prod's evaluate or register stage.
    """
    if not experiment_id:
        return

    actual = manifest.get("experiment_id")
    if actual and str(actual) != str(experiment_id):
        raise ManifestMismatch(
            f"The run manifest names training run {manifest.get('run_id')} in "
            f"experiment {actual}, but this task runs in experiment "
            f"{experiment_id}. Another pipeline shares this output.results_dir. "
            f"Give each target its own results_dir, or pass --run_id explicitly."
        )
