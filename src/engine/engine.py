"""TrainingEngine — unified orchestrator that wires task, model, data, and trainer.

Each Task creates and returns the appropriate TRL/HF Trainer directly.
The engine orchestrates the flow: config -> task -> model -> data -> trainer -> train.

Runs on Databricks AI Runtime.  How the training processes come to exist
depends on where :meth:`TrainingEngine.train` is called from:

* **Inside a launched worker** (``LOCAL_RANK`` set by ``torchrun`` or
  ``@distributed``): train in this process on its own GPU.
* **One GPU**: train in this process.
* **Several GPUs, from a notebook**: fan out with ``serverless_gpu``'s
  ``@distributed``, one process per GPU.

Scripts do not take the last path: ``jobs/train.py`` relaunches itself under
``torchrun`` before it gets here, see :mod:`src.engine.launch`.  Running one
process with several GPUs visible would give DataParallel instead of DDP.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

from ..config.schema import PipelineConfig
from ..registry import TaskRegistry
from ..serving.artifacts import LOGGED_MODEL_PARAM, log_model_artifacts
from ..utils.environment import (
    get_gpu_count,
    is_distributed_worker,
    is_rank_zero,
    pin_single_gpu,
    world_size,
)
from ..utils.hub import configure_hub_access, explain_hub_errors
from ..utils.manifest import write_run_manifest
from .callbacks import EarlyStoppingCallback, VolumeCheckpointCallback, find_latest_checkpoint

_TASK_MODULES = {
    "instruction_tuning": "src.tasks.instruction_tuning",
    "dpo": "src.tasks.dpo",
    "text_classification": "src.tasks.text_classification",
}

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class TrainingResult:
    """What a training run produced: the MLflow run that holds it, and metrics."""

    run_id: Optional[str]
    metrics: Dict[str, Any] = field(default_factory=dict)


class TrainingEngine:
    """High-level orchestrator: config in -> trained, logged model out."""

    def __init__(self, config: PipelineConfig):
        self.config = config

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def train(self, num_gpus: Optional[int] = None) -> TrainingResult:
        """Run fine-tuning on the GPUs attached to this process.

        Args:
            num_gpus: GPUs to train on. Defaults to every GPU on the node.
        """
        # Already inside a launched worker: one process, one GPU.
        if is_distributed_worker():
            return self._train_fn()

        if num_gpus is None:
            num_gpus = get_gpu_count()
        num_gpus = max(num_gpus, 1)

        if num_gpus == 1:
            if get_gpu_count() > 1:
                pin_single_gpu()
            return self._train_fn()

        return self._train_distributed(num_gpus)

    # ------------------------------------------------------------------
    # Core training flow (one process, one device)
    # ------------------------------------------------------------------
    def _train_fn(self, name_platform_run: bool = False) -> TrainingResult:
        """Core training logic for a single process.

        Args:
            name_platform_run: Apply ``mlflow.run_name`` to a run AI Runtime
                created.  Only ``@distributed`` needs this -- it names runs
                randomly -- whereas CLI and bundle runs are named by their own
                job definition, and deploy checks that name.
        """
        import importlib

        import mlflow
        from transformers import set_seed

        config = self.config
        is_writer = is_rank_zero()

        set_seed(config.training.seed)
        configure_hub_access(config.hub)

        # --- lazily import only the required task to avoid pulling heavy
        # dependencies (e.g. trl for DPO) when they are not needed ---
        task_type = config.model.task_type
        if task_type in _TASK_MODULES:
            importlib.import_module(_TASK_MODULES[task_type])
        else:
            for mod in _TASK_MODULES.values():
                importlib.import_module(mod)

        task = TaskRegistry.get(task_type)

        # --- model + tokenizer (quantization + PEFT applied inside task) ---
        # Gated or missing Hub repos fail deep inside from_pretrained;
        # explain_hub_errors turns that into a message naming the fix.
        with explain_hub_errors(config.model.model_name):
            model, tokenizer = task.load_model_and_tokenizer(config)

        # --- datasets ---
        train_ds, val_ds = task.prepare_datasets(config, tokenizer)
        print(f"Training samples: {len(train_ds)}")
        if val_ds:
            print(f"Validation samples: {len(val_ds)}")

        # --- callbacks ---
        callbacks = []
        if config.training.volume_checkpoint_dir:
            callbacks.append(
                VolumeCheckpointCallback(
                    config.training.volume_checkpoint_dir,
                    save_total_limit=config.training.save_top_k + 1,
                )
            )
        if config.training.early_stopping_patience > 0 and val_ds is not None:
            callbacks.append(
                EarlyStoppingCallback(
                    early_stopping_patience=config.training.early_stopping_patience,
                )
            )

        resume_from = self._resolve_resume_checkpoint()

        # --- MLflow: one run for the whole lifecycle ---
        # The run must be opened *before* the trainer is built.  HF's
        # MLflowCallback checks mlflow.active_run(): with no run it creates one
        # and sets _auto_end_run=True, then closes it in on_train_end -- so
        # everything logged after trainer.train() (the final evaluate, and the
        # model artifacts) landed in fresh, orphaned runs, separate from the
        # metrics.
        run_ctx = self._start_mlflow_run(name_platform_run) if is_writer else None
        run_id = run_ctx.info.run_id if run_ctx is not None else None
        status = "FAILED"

        try:
            if is_writer:
                if config.mlflow.tags:
                    mlflow.set_tags(config.mlflow.tags)
                mlflow.log_params(self._run_params())
                if resume_from:
                    mlflow.set_tag("resumed_from_checkpoint", resume_from)

            trainer = task.create_trainer(
                model=model,
                tokenizer=tokenizer,
                train_dataset=train_ds,
                val_dataset=val_ds,
                config=config,
                callbacks=callbacks,
            )

            trainer.train(resume_from_checkpoint=resume_from)

            metrics = {}
            if val_ds is not None:
                metrics = trainer.evaluate()

            # --- log the final model, inside the same run ---
            # Deliberately not wrapped in try/except: a run that trained but
            # persisted no model has failed, and used to exit cleanly with only
            # a printed warning.
            model_uri = None
            if is_writer and config.mlflow.log_model:
                model_uri = log_model_artifacts(
                    trainer.model,
                    tokenizer,
                    base_model_name=config.model.model_name,
                    artifact_format=config.mlflow.artifact_format,
                )
                mlflow.log_param(LOGGED_MODEL_PARAM, model_uri)
                if config.hub.push_to_hub:
                    from ..serving.artifacts import resolve_model_dir
                    from ..utils.hub import push_folder_to_hub

                    # The logged artifact: merged weights or an adapter,
                    # whichever mlflow.artifact_format chose.
                    folder, _ = resolve_model_dir(model_uri=model_uri)
                    url = push_folder_to_hub(
                        folder, config.hub.push_to_hub, private=config.hub.push_private,
                    )
                    mlflow.set_tag("hub_repo", url)

            if is_writer and config.training.volume_checkpoint_dir:
                mlflow.log_param("checkpoint_dir", config.training.volume_checkpoint_dir)

            # The hand-off to the evaluate, register and deploy stages, which
            # run as separate AI Runtime tasks and cannot receive task values.
            if is_writer:
                path = write_run_manifest(
                    config.output.results_dir,
                    run_id=run_id,
                    # Re-read: @distributed renames its run after it starts,
                    # and deploy checks this name to refuse another target's model.
                    run_name=mlflow.MlflowClient().get_run(run_id).info.run_name,
                    experiment_id=run_ctx.info.experiment_id,
                    model_uri=model_uri,
                    task_type=config.model.task_type,
                )
                print(f"Run manifest written to {path}")

            status = "FINISHED"
        finally:
            if run_ctx is not None:
                mlflow.end_run(status=status)

        return TrainingResult(run_id=run_id, metrics=metrics)

    def _run_params(self) -> Dict[str, Any]:
        """Parameters worth being able to find a run by, later."""
        config = self.config
        return {
            "task_type": config.model.task_type,
            "model_name": config.model.model_name,
            "quantization": config.model.quantization,
            "use_peft": config.model.use_peft,
            "lora_r": config.model.lora_r,
            "lora_alpha": config.model.lora_alpha,
            "max_epochs": config.training.max_epochs,
            "batch_size": config.data.batch_size,
            "gradient_accumulation_steps": config.training.gradient_accumulation_steps,
            "learning_rate": config.training.learning_rate,
            "max_seq_length": config.data.max_seq_length,
            "completion_only_loss": config.training.completion_only_loss,
            "num_gpus": world_size(),
            "seed": config.training.seed,
        }

    def _start_mlflow_run(self, name_platform_run: bool = False):
        """Open the run this process logs to.

        ``databricks air run``, ``ai_runtime_task`` and ``@distributed`` each
        create the MLflow run themselves and hand it over as ``MLFLOW_RUN_ID``.
        Logging anywhere else would split one training job across two runs, so
        that run wins over ``mlflow.experiment_name`` in the config.
        """
        import mlflow

        # Popped, not read: HF Trainer's MLflowCallback calls start_run whenever
        # MLFLOW_RUN_ID is set, even with that run already active, and MLflow
        # raises. With it gone the callback just reuses the active run.
        platform_run_id = os.environ.pop("MLFLOW_RUN_ID", None)
        if platform_run_id:
            print(f"Logging to the AI Runtime MLflow run {platform_run_id}")
            run = mlflow.start_run(run_id=platform_run_id)
            if name_platform_run and self.config.mlflow.run_name:
                mlflow.set_tag("mlflow.runName", self.config.mlflow.run_name)
            return run

        mlflow.set_experiment(self.config.mlflow.experiment_name)
        return mlflow.start_run(run_name=self.config.mlflow.run_name)

    def _resolve_resume_checkpoint(self) -> Optional[str]:
        requested = self.config.training.resume_from_checkpoint
        if requested != "latest":
            return requested

        latest = find_latest_checkpoint(self.config.training.volume_checkpoint_dir)
        print(f"Resuming from {latest}" if latest else "No checkpoint to resume from; starting fresh")
        return latest

    # ------------------------------------------------------------------
    # Notebook multi-GPU
    # ------------------------------------------------------------------
    def _train_distributed(self, num_gpus: int) -> TrainingResult:
        """Run one training process per GPU with ``serverless_gpu``'s ``@distributed``."""
        try:
            from serverless_gpu import distributed
        except ImportError:
            raise RuntimeError(
                f"Training on {num_gpus} GPUs needs one process per GPU. From a "
                f"notebook, attach it to AI Runtime so serverless_gpu is "
                f"available; from a script, run jobs/train.py, which relaunches "
                f"itself under torchrun."
            ) from None

        import mlflow

        # @distributed creates the run; this is the only way to choose where.
        mlflow.set_experiment(self.config.mlflow.experiment_name)

        config_dict = self.config.model_dump()
        project_root = str(_PROJECT_ROOT)

        # Defined here rather than at module level so cloudpickle ships it by
        # value: the workers can only import ``src`` once this body has put the
        # project root on sys.path.
        def train_fn():
            import sys

            if project_root not in sys.path:
                sys.path.insert(0, project_root)

            from src.config.schema import PipelineConfig
            from src.engine.engine import TrainingEngine

            result = TrainingEngine(PipelineConfig(**config_dict))._train_fn(name_platform_run=True)
            return asdict(result)

        # The decorator's 3-hour default would kill most real fine-tuning runs.
        results = distributed(gpus=num_gpus, timeout=None)(train_fn).distributed()
        if isinstance(results, dict):
            results = [results]

        # Every rank returns; only rank 0 opened the run and holds its id.
        for result in results or []:
            if result and result.get("run_id"):
                return TrainingResult(**result)
        raise RuntimeError(
            f"Distributed training on {num_gpus} GPUs returned no MLflow run id."
        )
