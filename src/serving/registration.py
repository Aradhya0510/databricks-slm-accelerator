"""Model registration: save artifacts, log PyFunc, register to Unity Catalog."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional

import mlflow
from mlflow.models import infer_signature

from .artifacts import load_model_from_dir, resolve_model_dir, save_standalone_model


def _set_uc_registry() -> None:
    """Point the MLflow registry at Unity Catalog.

    Three-level ``catalog.schema.model`` names are only valid against the UC
    registry; relying on the workspace default failed with an opaque
    name-format error anywhere that default was not already UC.
    """
    try:
        if mlflow.get_registry_uri() != "databricks-uc":
            mlflow.set_registry_uri("databricks-uc")
    except Exception as exc:  # noqa: BLE001 - non-Databricks tracking backends
        print(f"Note: could not set the Unity Catalog registry URI ({exc}).")


@contextmanager
def _training_run(run_id: str) -> Iterator[None]:
    """Make *run_id* the active run while the PyFunc is logged.

    A LoggedModel records the run that is active when it is logged, and the
    registered Unity Catalog version takes its lineage from that.  Logged
    outside the training run, the served model had no link back to the run
    that trained it.

    It also supplies the experiment ``log_model`` requires: a notebook has a
    default one, but a job's Python entry point does not, and the API rejects
    the call with a missing-field error.  MLflow refuses to resume a run while
    a different experiment is active, so the run's own experiment is adopted
    first.
    """
    active = mlflow.active_run()
    if active is not None and active.info.run_id == run_id:
        yield
        return
    experiment_id = mlflow.MlflowClient().get_run(run_id).info.experiment_id
    mlflow.set_experiment(experiment_id=experiment_id)
    with mlflow.start_run(run_id=run_id, nested=active is not None):
        yield


def _quantization_method(model_dir: str) -> Optional[str]:
    """The ``quant_method`` recorded in a saved model's config, if any."""
    path = os.path.join(model_dir, "config.json")
    if not os.path.isfile(path):
        return None

    with open(path) as f:
        config = json.load(f)

    return (config.get("quantization_config") or {}).get("quant_method")


def _pip_requirements(model_dir: str) -> List[str]:
    """The packages a serving container needs to load *model_dir*.

    Read off the artifact rather than fixed, because the validation step below
    runs on the training node, where every dependency is already present.
    A hardcoded list can therefore pass validation and still fail to load in
    serving, which is exactly what a missing entry here looks like.
    """
    requirements = [
        "mlflow>=3.1",
        "torch>=2.0",
        # The saved config uses transformers 5 field names, which 4.x does not
        # understand, so serving cannot fall back to the older line.
        "transformers>=5",
        "peft>=0.10",
        "accelerate>=0.28",
    ]

    if _quantization_method(model_dir) == "bitsandbytes":
        # Merging an adapter into a 4-bit base merges into the quantised
        # weights and leaves the result quantised, so the kernels are still
        # needed at inference time even though PEFT no longer is.
        requirements.append("bitsandbytes>=0.43")

    return requirements


def log_serving_model(
    run_id: str,
    *,
    task_type: str = "instruction_tuning",
    model_uri: Optional[str] = None,
    validate: bool = True,
    test_input: Optional[str] = None,
) -> str:
    """Package a training run's model as a serving PyFunc, logged into that run.

    This is the half of registration that needs the model in memory -- and so,
    for a merged QLoRA model whose weights stay 4-bit, a GPU.  It touches no
    model registry, which is what lets the bundle run it as a GPU task that
    cannot be told which Unity Catalog model to register into, and leave
    registration to a serverless task that can.

    Args:
        run_id: MLflow run whose model artifacts to wrap.
        task_type: Selects the PyFunc wrapper class.
        model_uri: Direct artifact URI, when not the run's own.
        validate: Load the logged PyFunc and run *test_input* through it.
        test_input: A prompt (or, for classification, a text) to validate with.

    Returns:
        The logged PyFunc's model URI.

    Raises:
        RuntimeError: Validation ran and the PyFunc did not answer successfully.
    """
    # Resolve the artifacts. This handles both formats the training run may
    # have written: a merged model, or a PEFT adapter plus its recorded base
    # model. Calling AutoModelForCausalLM.from_pretrained on an adapter
    # directory — which is what the default QLoRA config produces — used to
    # raise here, so the headline workflow never reached registration.
    artifact_path, artifact_format = resolve_model_dir(
        run_id=run_id, model_uri=model_uri,
    )
    print(f"Resolved {artifact_format} artifacts from {artifact_path}")

    from transformers import AutoTokenizer

    tmpdir = tempfile.mkdtemp(prefix="slm_pyfunc_")
    model_dir = os.path.join(tmpdir, "model_artifacts")

    model = load_model_from_dir(artifact_path, task_type=task_type)
    tokenizer = AutoTokenizer.from_pretrained(artifact_path)

    # Always hand serving a standalone model directory, whichever format the
    # training run produced.
    save_standalone_model(model, tokenizer, model_dir)

    # Free the GPU before validation loads the PyFunc's own copy.
    del model
    _release_gpu_memory()

    import pandas as pd

    field = "text" if task_type == "text_classification" else "prompt"
    if task_type == "text_classification":
        input_example = pd.DataFrame([{"text": "Sample text for classification"}])
        output_example = [{"label": 0, "label_name": "class_0",
                           "confidence": 0.95, "status": "success"}]
    else:
        input_example = pd.DataFrame([{"prompt": "Explain machine learning."}])
        output_example = [{"response": "Machine learning is...", "status": "success"}]

    signature = infer_signature(input_example, output_example)

    if task_type == "text_classification":
        from .pyfunc import TextClassificationPyFuncModel
        pyfunc_model = TextClassificationPyFuncModel()
        artifact_name = "classification_pyfunc"
    else:
        from .pyfunc import TextGenerationPyFuncModel
        pyfunc_model = TextGenerationPyFuncModel()
        artifact_name = "text_generation_pyfunc"

    pip_requirements = _pip_requirements(model_dir)
    print(f"Serving requirements: {pip_requirements}")

    with _training_run(run_id):
        model_info = mlflow.pyfunc.log_model(
            name=artifact_name,
            python_model=pyfunc_model,
            artifacts={"model_dir": model_dir},
            # The wrapper is logged as a pickled instance, so loading it imports
            # the module it was defined in. Without the package alongside it,
            # serving fails on `No module named 'src'` -- but only in the
            # container, never during the validation below, which runs where the
            # source tree is already importable.
            code_paths=[str(Path(__file__).resolve().parents[1])],
            pip_requirements=pip_requirements,
            signature=signature,
            input_example=input_example,
        )

    pyfunc_model_uri = model_info.model_uri

    if validate and test_input:
        print("Validating the logged PyFunc...")
        loaded = mlflow.pyfunc.load_model(pyfunc_model_uri)
        result = loaded.predict(pd.DataFrame([{field: test_input}]))
        status = result[0].get("status", "unknown")
        print(f"Validation result: {status}")
        # Used to print and carry on, so a model that could not answer was
        # registered and deployed anyway.
        if status != "success":
            raise RuntimeError(
                f"The logged PyFunc failed validation: {result[0].get('error', result[0])}"
            )

    return pyfunc_model_uri


def register_logged_model(
    pyfunc_model_uri: str,
    registered_model_name: str,
    *,
    aliases: Optional[List[str]] = None,
    tags: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Register an already-logged serving PyFunc to Unity Catalog.

    Pure registry calls: no model is loaded, so this runs on serverless CPU,
    in the task that is given the target's UC model name.

    Args:
        pyfunc_model_uri: URI returned by :func:`log_serving_model`.
        registered_model_name: Three-level UC name (catalog.schema.model).
        aliases: Aliases for the new version (e.g. ["champion"]). "latest" is
            reserved by the registry and cannot be used.
        tags: Tags to attach to the model version.
    """
    aliases = aliases or ["champion"]
    tags = tags or {}

    _set_uc_registry()

    mv = mlflow.register_model(pyfunc_model_uri, registered_model_name)
    version = mv.version

    client = mlflow.MlflowClient()
    for alias in aliases:
        client.set_registered_model_alias(registered_model_name, alias, version)
    for k, v in tags.items():
        client.set_model_version_tag(registered_model_name, version, k, v)

    print(f"Registered {registered_model_name} version {version}")
    return {
        "model_uri": pyfunc_model_uri,
        "model_version": version,
        "registered_model_name": registered_model_name,
    }


def register_model(
    run_id: str,
    registered_model_name: str,
    *,
    task_type: str = "instruction_tuning",
    model_uri: Optional[str] = None,
    aliases: Optional[List[str]] = None,
    tags: Optional[Dict[str, str]] = None,
    validate: bool = True,
    test_prompt: Optional[str] = None,
) -> Dict[str, Any]:
    """Package a training run's model and register it to Unity Catalog, in one go.

    :func:`log_serving_model` followed by :func:`register_logged_model`, for
    notebooks and manual use where one process can do both.  The bundle runs
    them as separate tasks, so packaging gets a GPU and registration gets the
    target's model name.
    """
    pyfunc_model_uri = log_serving_model(
        run_id,
        task_type=task_type,
        model_uri=model_uri,
        validate=validate,
        test_input=test_prompt,
    )
    return register_logged_model(
        pyfunc_model_uri, registered_model_name, aliases=aliases, tags=tags,
    )


def _release_gpu_memory() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
