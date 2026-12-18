"""The pipeline's stages, one function per job task.

The scripts under ``jobs/`` are thin wrappers: they parse arguments and call
one of these.  Keeping the logic here keeps it importable and testable off
Databricks.

Stages hand on to each other through the run manifest in the config's
``output.results_dir`` (see :mod:`src.utils.manifest`): an AI Runtime task can
neither receive job parameters nor read task values.  Training writes the run,
packaging adds the serving PyFunc it logged, and deploy adds the version it
registered from it; each stage falls back to the manifest when not told what
to act on.  A stage refuses a manifest another target's training run wrote:
deploy by ``expected_run_name``, the GPU stages by the experiment of the run
AI Runtime created for them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

from .config.schema import PipelineConfig, load_config
from .utils.manifest import (
    check_manifest_experiment,
    check_manifest_run,
    platform_experiment_id,
    read_run_manifest,
    update_run_manifest,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ThresholdBreach(RuntimeError):
    """A monitored endpoint breached a configured threshold."""


def resolve_config_path(config_path: Optional[Union[str, Path]] = None) -> Path:
    """Resolve a config path, taking relative paths from the project root.

    With no path, the pipeline config chosen in ``jobs/air/pipeline.env`` --
    the same one every bundle stage runs.
    """
    if not config_path:
        from .utils.pipeline_env import pipeline_config_path

        return pipeline_config_path(PROJECT_ROOT)
    path = Path(config_path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_pipeline_config(config_path: Optional[Union[str, Path]] = None) -> PipelineConfig:
    return load_config(resolve_config_path(config_path))


def _require(value: Optional[str], what: str, config_field: str) -> str:
    if not value:
        raise ValueError(
            f"No {what} given: pass it as a job parameter or set {config_field} "
            f"in the pipeline config."
        )
    return value


def _from_manifest(config: PipelineConfig, expected_run_name: Optional[str]) -> Dict[str, Any]:
    """The last training run's manifest, refusing one another target wrote.

    Two guards, because the stages differ in what they can be told: deploy is
    a serverless task and receives *expected_run_name* from the bundle; the
    GPU stages cannot be given arguments, but run in their target's
    experiment, which the training run must share.
    """
    manifest = read_run_manifest(config.output.results_dir)
    check_manifest_run(manifest, expected_run_name)
    check_manifest_experiment(manifest, platform_experiment_id())
    return manifest


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------

def train(config_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Fine-tune and log the model. Returns the MLflow run id and metrics.

    The engine also writes the run manifest the later stages read.
    """
    from .engine import TrainingEngine
    from .utils.environment import is_rank_zero

    result = TrainingEngine(load_pipeline_config(config_path)).train()
    # Only rank 0 opens the MLflow run; the other ranks have no id to return.
    if not result.run_id and is_rank_zero():
        raise RuntimeError("Training finished without an MLflow run id.")
    return {"run_id": result.run_id, "metrics": result.metrics}


def evaluate(
    config_path: Optional[Union[str, Path]] = None,
    run_id: Optional[str] = None,
    eval_type: str = "all",
    expected_run_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate the model a training run logged, and record the results on it.

    Without *run_id*, evaluates the run named in the manifest.
    """
    import mlflow

    from .evaluation.engine import EvaluationEngine

    config = load_pipeline_config(config_path)
    if not run_id:
        run_id = _from_manifest(config, expected_run_name)["run_id"]
        print(f"Evaluating training run {run_id}, from the run manifest")

    engine = EvaluationEngine(config)
    results: Dict[str, Any] = {}
    metrics: Dict[str, float] = {}

    # Perplexity, generation and the throughput benchmark all need a language
    # model; a classifier gets its own metrics instead.
    is_classifier = config.model.task_type == "text_classification"
    lm_only = ("perplexity", "generation", "benchmark")
    if is_classifier and eval_type in lm_only:
        raise ValueError(
            f"eval_type={eval_type!r} needs a language model; a text_classification "
            f"model supports 'classification' or 'all'."
        )
    if not is_classifier and eval_type == "classification":
        raise ValueError(
            f"eval_type='classification' needs a text_classification model, "
            f"not {config.model.task_type!r}."
        )

    if is_classifier and eval_type in ("classification", "all"):
        results["classification"] = engine.evaluate_classification(run_id=run_id)
        for name in ("accuracy", "precision_macro", "recall_macro", "f1_macro"):
            metrics[f"eval_{name}"] = results["classification"][name]

    if not is_classifier and eval_type in ("perplexity", "all"):
        results["perplexity"] = engine.evaluate_perplexity(run_id=run_id)
        metrics["eval_perplexity"] = results["perplexity"]["perplexity"]

    if not is_classifier and eval_type in ("generation", "all"):
        results["generation"] = engine.evaluate_generation(run_id=run_id)
        for name, value in (results["generation"].get("rouge") or {}).items():
            metrics[f"eval_{name}"] = value

    if not is_classifier and eval_type in ("benchmark", "all"):
        results["benchmark"] = engine.benchmark(run_id=run_id)
        bench = results["benchmark"]
        metrics["eval_tokens_per_second"] = bench["tokens_per_second"]
        metrics["eval_latency_p50_ms"] = bench["latency_per_generation_ms"]["p50"]

    # Without this the evaluation only ever reached stdout, which is lost the
    # moment the job run is cleaned up. The run's own experiment is adopted
    # first: a notebook defaults to its own, and MLflow refuses to reopen a
    # run under a different one.
    experiment_id = mlflow.MlflowClient().get_run(run_id).info.experiment_id
    mlflow.set_experiment(experiment_id=experiment_id)
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(metrics)

    return {"metrics": metrics, "results": results}


# A short input to run through the packaged model before anything is
# registered or deployed, so a model that cannot answer fails here.
_VALIDATION_INPUTS = {
    "text_classification": "This is a short test sentence.",
}
_DEFAULT_VALIDATION_INPUT = "Say hello."


def package(
    config_path: Optional[Union[str, Path]] = None,
    run_id: Optional[str] = None,
    expected_run_name: Optional[str] = None,
    validate: bool = True,
) -> Dict[str, Any]:
    """Package a training run's model as a serving PyFunc, logged into that run.

    The GPU half of registration: loading the model (a merged QLoRA model
    stays 4-bit, which needs CUDA), wrapping it, and checking it answers.  It
    registers nothing, so it needs no Unity Catalog model name -- which an AI
    Runtime task could not be given per target.  The deploy stage registers
    what this logs.

    Without *run_id*, packages the run named in the manifest and records the
    PyFunc's URI there.
    """
    from .serving.registration import log_serving_model
    from .utils.hub import configure_hub_access

    config = load_pipeline_config(config_path)
    # An adapter artifact is reassembled on its base model, from the Hub.
    configure_hub_access(config.hub)
    task_type = config.model.task_type

    from_manifest = not run_id
    if from_manifest:
        manifest = _from_manifest(config, expected_run_name)
        run_id = manifest["run_id"]
        task_type = manifest.get("task_type") or task_type
        print(f"Packaging training run {run_id}, from the run manifest")

    uri = log_serving_model(
        run_id,
        task_type=task_type,
        validate=validate,
        test_input=_VALIDATION_INPUTS.get(task_type, _DEFAULT_VALIDATION_INPUT),
    )

    if from_manifest:
        update_run_manifest(config.output.results_dir, serving_model_uri=uri)
    return {"run_id": run_id, "serving_model_uri": uri}


def register(
    config_path: Optional[Union[str, Path]] = None,
    run_id: Optional[str] = None,
    model_name: Optional[str] = None,
    expected_run_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Register a training run's model to Unity Catalog.

    Without *run_id*, registers the run named in the manifest, and then
    records the new version there so the deploy stage can find it.
    """
    from .serving.registration import register_model

    config = load_pipeline_config(config_path)
    model_name = _require(
        model_name or config.serving.registered_model_name,
        "Unity Catalog model name", "serving.registered_model_name",
    )

    from_manifest = not run_id
    task_type = config.model.task_type
    if from_manifest:
        manifest = _from_manifest(config, expected_run_name)
        run_id = manifest["run_id"]
        # What was actually trained wins over the config, which can differ.
        task_type = manifest.get("task_type") or task_type
        print(f"Registering training run {run_id}, from the run manifest")

    result = register_model(
        run_id=run_id,
        registered_model_name=model_name,
        task_type=task_type,
    )

    if from_manifest:
        update_run_manifest(
            config.output.results_dir,
            registered_model_name=result["registered_model_name"],
            model_version=str(result["model_version"]),
        )
    return result


def deploy(
    config_path: Optional[Union[str, Path]] = None,
    model_version: Optional[str] = None,
    model_name: Optional[str] = None,
    endpoint_name: Optional[str] = None,
    expected_run_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Register the packaged model if need be, then serve it and wait.

    Given *model_version*, deploys that existing version.  Without it, works
    from the run manifest:

    * a PyFunc the package stage logged is registered under *model_name* --
      the bundle passes each target its own, which is why registration happens
      here rather than in the GPU stage -- and that version is deployed;
    * otherwise, a version an earlier ``register`` recorded is deployed.

    A retried deploy reuses the version it already registered from the same
    PyFunc, rather than registering a duplicate.
    """
    from .serving.deployment import deploy_endpoint, wait_for_ready

    config = load_pipeline_config(config_path)
    model_name = model_name or config.serving.registered_model_name

    if not model_version:
        manifest = _from_manifest(config, expected_run_name)
        serving_uri = manifest.get("serving_model_uri")

        if serving_uri:
            model_name = _require(
                model_name, "Unity Catalog model name", "serving.registered_model_name",
            )
            already = (
                manifest.get("registered_from_uri") == serving_uri
                and manifest.get("registered_model_name") == model_name
                and manifest.get("model_version")
            )
            if already:
                model_version = manifest["model_version"]
                print(f"{model_name} version {model_version} is already registered from this run")
            else:
                from .serving.registration import register_logged_model

                registered = register_logged_model(
                    serving_uri, model_name,
                    tags={"task": manifest.get("task_type") or config.model.task_type},
                )
                model_version = str(registered["model_version"])
                update_run_manifest(
                    config.output.results_dir,
                    registered_model_name=model_name,
                    model_version=model_version,
                    registered_from_uri=serving_uri,
                )
        elif manifest.get("model_version"):
            model_version = manifest["model_version"]
            model_name = manifest.get("registered_model_name") or model_name
        else:
            raise RuntimeError(
                f"Nothing to deploy for training run {manifest.get('run_id')}: "
                f"the run manifest has neither a packaged model nor a registered "
                f"version. Run the package stage first."
            )
        print(f"Deploying {model_name} version {model_version}, from the run manifest")

    model_name = _require(
        model_name, "Unity Catalog model name", "serving.registered_model_name",
    )
    endpoint_name = _require(
        endpoint_name or config.serving.endpoint_name,
        "serving endpoint name", "serving.endpoint_name",
    )

    deploy_endpoint(
        endpoint_name=endpoint_name,
        registered_model_name=model_name,
        model_version=str(model_version),
        workload_size=config.serving.workload_size,
        workload_type=config.serving.workload_type,
        scale_to_zero=config.serving.scale_to_zero,
    )
    # Pass the version so a redeploy is not reported as done while the
    # endpoint is still serving the previous one.
    return wait_for_ready(endpoint_name, expected_version=str(model_version))


def monitor(
    config_path: Optional[Union[str, Path]] = None,
    endpoint_name: Optional[str] = None,
    output_path: Optional[str] = None,
    fail_on_breach: bool = False,
) -> Dict[str, Any]:
    """Report on an endpoint, raising on a breach so a scheduled job alerts."""
    from .monitoring.endpoint_monitor import EndpointMonitor

    config = load_pipeline_config(config_path)
    endpoint_name = _require(
        endpoint_name or config.serving.endpoint_name,
        "serving endpoint name", "serving.endpoint_name",
    )

    report = EndpointMonitor(endpoint_name, thresholds=config.monitoring).generate_report(
        output_path=output_path,
    )

    breaches = report.get("threshold_breaches", [])
    if breaches and fail_on_breach:
        details = "; ".join(
            f"{b['metric']}={b['value']} exceeds {b['threshold']}" for b in breaches
        )
        raise ThresholdBreach(f"Endpoint '{endpoint_name}' breached thresholds: {details}")
    return report
