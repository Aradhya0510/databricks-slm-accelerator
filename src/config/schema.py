"""Pydantic v2 configuration models for the SLM fine-tuning pipeline.

Single YAML config drives model selection, quantization, PEFT, data loading,
training, evaluation, serving, and monitoring.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml
from pydantic import BaseModel, field_validator, model_validator


# ---------------------------------------------------------------------------
# Model config
# ---------------------------------------------------------------------------

class ModelConfig(BaseModel):
    model_config = {"extra": "allow", "protected_namespaces": ()}

    model_name: str
    task_type: str = "instruction_tuning"

    # Defaults to False: trust_remote_code executes arbitrary Python from the
    # model repository at load time. Models that genuinely need it (Phi-3.5's
    # custom config, for one) opt in explicitly in their own config, so the
    # choice is visible where it is made rather than inherited by every fork.
    trust_remote_code: bool = False

    # "auto" tries FlashAttention-2, then SDPA, then eager, based on what is
    # actually installed and what the GPU supports.
    attn_implementation: str = "auto"

    # Quantization
    quantization: str = "4bit"  # "none", "4bit", "8bit"
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_quant_type: str = "nf4"
    use_double_quant: bool = True

    # PEFT / LoRA
    use_peft: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: Optional[List[str]] = None

    # Generation defaults
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9

    # Classification-specific
    num_labels: int = 2
    # Human-readable names for label ids 0..num_labels-1.  They are written to
    # the model config as id2label, which is what lets the served classifier
    # answer "positive" rather than "LABEL_1".
    label_names: Optional[List[str]] = None

    @field_validator("quantization")
    @classmethod
    def _validate_quantization(cls, v: str) -> str:
        allowed = {"none", "4bit", "8bit"}
        if v not in allowed:
            raise ValueError(f"quantization must be one of {allowed}, got '{v}'")
        return v

    @field_validator("task_type")
    @classmethod
    def _validate_task_type(cls, v: str) -> str:
        allowed = {"instruction_tuning", "dpo", "text_classification"}
        if v not in allowed:
            raise ValueError(f"task_type must be one of {allowed}, got '{v}'")
        return v

    @model_validator(mode="after")
    def _check_label_names(self) -> "ModelConfig":
        if self.label_names is not None and len(self.label_names) != self.num_labels:
            raise ValueError(
                f"label_names has {len(self.label_names)} entries but num_labels "
                f"is {self.num_labels}; they must match. label_names={self.label_names}"
            )
        return self


# ---------------------------------------------------------------------------
# Data config
# ---------------------------------------------------------------------------

class DataConfig(BaseModel):
    model_config = {"extra": "allow", "protected_namespaces": ()}

    # Exactly one training source: a path, a UC table or a Hub dataset.
    train_data_path: Optional[str] = None
    val_data_path: Optional[str] = None
    test_data_path: Optional[str] = None

    # A ``catalog.schema.table`` reference reads from Unity Catalog instead of
    # a file, so training data can keep its lineage and governance.
    train_table: Optional[str] = None
    val_table: Optional[str] = None

    # A Hugging Face Hub dataset ("org/name"), as a third kind of source.
    # Gated datasets need hub.token_secret.  Without hub_val_split, validation
    # is split off the training split by val_split_ratio.
    hub_dataset: Optional[str] = None
    hub_dataset_config: Optional[str] = None
    hub_train_split: str = "train"
    hub_val_split: Optional[str] = None
    hub_revision: Optional[str] = None

    data_format: str = "alpaca"  # alpaca, sharegpt, preference, csv
    max_seq_length: int = 2048
    batch_size: int = 4
    num_workers: int = 4

    # Alpaca format column mappings
    instruction_column: str = "instruction"
    input_column: str = "input"
    output_column: str = "output"
    system_prompt: Optional[str] = None

    # ShareGPT format
    conversations_column: str = "conversations"

    # Text classification
    text_column: str = "text"
    label_column: str = "label"

    # DPO preference format
    prompt_column: str = "prompt"
    chosen_column: str = "chosen"
    rejected_column: str = "rejected"

    # Dataset splitting
    val_split_ratio: float = 0.1

    @field_validator("data_format")
    @classmethod
    def _validate_format(cls, v: str) -> str:
        allowed = {"alpaca", "sharegpt", "preference", "csv"}
        if v not in allowed:
            raise ValueError(f"data_format must be one of {sorted(allowed)}, got '{v}'")
        return v

    @model_validator(mode="after")
    def _require_one_training_source(self) -> "DataConfig":
        sources = [
            name for name, value in (
                ("data.train_data_path", self.train_data_path),
                ("data.train_table", self.train_table),
                ("data.hub_dataset", self.hub_dataset),
            ) if value
        ]
        if not sources:
            raise ValueError(
                "No training data configured: set one of data.train_data_path "
                "(a file or directory), data.train_table (a Unity Catalog "
                "catalog.schema.table) or data.hub_dataset (a Hugging Face Hub "
                "dataset, org/name)."
            )
        if len(sources) > 1:
            raise ValueError(
                f"Set only one training source; got {', '.join(sources)}."
            )
        return self


# ---------------------------------------------------------------------------
# Training config
# ---------------------------------------------------------------------------

class TrainingConfig(BaseModel):
    model_config = {"extra": "allow", "protected_namespaces": ()}

    max_epochs: int = 3
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    lr_scheduler_type: str = "cosine"

    gradient_accumulation_steps: int = 4
    gradient_checkpointing: bool = True
    max_grad_norm: float = 1.0

    # Precision. "auto" probes bf16 support (Ampere+) and falls back to fp16;
    # the old bf16=True default failed outright on V100 and T4.
    precision: str = "auto"
    bf16: Optional[bool] = None
    fp16: Optional[bool] = None

    # Reproducibility: seeds torch, numpy and the dataloaders, and is used for
    # the train/val split. Logged as an MLflow param so a run can be repeated.
    seed: int = 42

    # Mask prompt tokens so the loss covers only the assistant's response.
    # Training on the prompt teaches the model to reproduce its own template
    # and measurably degrades response quality on small models.
    completion_only_loss: bool = True

    # Checkpointing
    early_stopping_patience: int = 3
    monitor_metric: str = "eval_loss"
    monitor_mode: str = "min"
    checkpoint_dir: str = "/tmp/checkpoints"
    volume_checkpoint_dir: Optional[str] = None

    # ``"latest"`` resumes from the newest complete checkpoint in
    # ``volume_checkpoint_dir`` and starts fresh when there is none, so the
    # first attempt of an AI Runtime task trains normally and its retries pick
    # up where it stopped.  Any other value is a checkpoint path.  Use a fresh
    # ``volume_checkpoint_dir`` per training run, or "latest" will resume
    # someone else's.
    resume_from_checkpoint: Optional[str] = None

    # Save (and, with it, evaluate) every N optimizer steps instead of once per
    # epoch, so a failed run loses at most N steps.  Multi-node runs use a
    # static rendezvous: if a node drops, the whole task fails and AI Runtime's
    # retry restarts it, so pair this with ``volume_checkpoint_dir`` and
    # ``resume_from_checkpoint: latest``.  Evaluation runs on the same schedule
    # because the best checkpoint is kept at the end, and early stopping then
    # counts evaluations rather than epochs.  ``None`` keeps once per epoch.
    checkpoint_every_n_steps: Optional[int] = None
    save_top_k: int = 3
    log_every_n_steps: int = 10

    # SFT-specific
    packing: bool = False
    dataset_text_field: Optional[str] = None

    # DPO-specific
    dpo_beta: float = 0.1
    dpo_loss_type: str = "sigmoid"

    # DeepSpeed
    deepspeed_config: Optional[str] = None

    # Distributed
    use_gpu: bool = True

    @model_validator(mode="after")
    def _check_resume_source(self) -> "TrainingConfig":
        if self.resume_from_checkpoint == "latest" and not self.volume_checkpoint_dir:
            raise ValueError(
                "resume_from_checkpoint: latest needs volume_checkpoint_dir — "
                "local checkpoints do not survive the AI Runtime node, so there "
                "is nothing to resume from."
            )
        return self

    @field_validator("checkpoint_every_n_steps")
    @classmethod
    def _validate_checkpoint_interval(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and v < 1:
            raise ValueError(f"checkpoint_every_n_steps must be a positive integer, got {v}")
        return v

    @field_validator("precision")
    @classmethod
    def _validate_precision(cls, v: str) -> str:
        allowed = {"auto", "bf16", "fp16", "fp32"}
        if v not in allowed:
            raise ValueError(f"precision must be one of {sorted(allowed)}, got '{v}'")
        return v

    @field_validator("monitor_mode")
    @classmethod
    def _validate_monitor_mode(cls, v: str) -> str:
        if v not in {"min", "max"}:
            raise ValueError(f"monitor_mode must be 'min' or 'max', got '{v}'")
        return v

    @field_validator("dpo_loss_type")
    @classmethod
    def _validate_dpo_loss_type(cls, v: str) -> str:
        allowed = {"sigmoid", "hinge", "ipo", "kto_pair", "robust", "exo_pair",
                   "bco_pair", "sppo_hard", "nca_pair", "aot", "aot_pair", "apo_zero",
                   "apo_down"}
        if v not in allowed:
            raise ValueError(
                f"dpo_loss_type must be one of {sorted(allowed)}, got '{v}'"
            )
        return v

    @model_validator(mode="after")
    def _reconcile_precision_flags(self) -> "TrainingConfig":
        """Let the legacy bf16/fp16 booleans drive ``precision`` when set."""
        if self.precision == "auto":
            if self.bf16 is True:
                self.precision = "bf16"
            elif self.fp16 is True:
                self.precision = "fp16"
        return self

    @field_validator("lr_scheduler_type")
    @classmethod
    def _validate_scheduler(cls, v: str) -> str:
        allowed = {"cosine", "linear", "constant", "constant_with_warmup",
                    "cosine_with_restarts", "polynomial"}
        if v not in allowed:
            raise ValueError(f"lr_scheduler_type must be one of {allowed}, got '{v}'")
        return v


# ---------------------------------------------------------------------------
# MLflow config
# ---------------------------------------------------------------------------

class MLflowConfig(BaseModel):
    model_config = {"extra": "allow", "protected_namespaces": ()}

    experiment_name: str = "slm_fine_tuning"
    run_name: str = "default_run"
    log_model: bool = True
    tags: Dict[str, str] = {}

    # How PEFT weights are persisted. "merged" folds the adapter into the base
    # weights so serving is an ordinary from_pretrained; "adapter" saves the
    # adapter alone and records the base model id, which is smaller but
    # requires the base model to stay reachable at serving time.
    artifact_format: str = "merged"

    @field_validator("artifact_format")
    @classmethod
    def _validate_artifact_format(cls, v: str) -> str:
        if v not in {"merged", "adapter"}:
            raise ValueError(
                f"artifact_format must be 'merged' or 'adapter', got '{v}'"
            )
        return v


# ---------------------------------------------------------------------------
# Output config
# ---------------------------------------------------------------------------

class OutputConfig(BaseModel):
    model_config = {"extra": "allow", "protected_namespaces": ()}

    results_dir: str = "/tmp/results"
    save_predictions: bool = True


# ---------------------------------------------------------------------------
# Serving config
# ---------------------------------------------------------------------------

class ServingConfig(BaseModel):
    model_config = {"extra": "allow", "protected_namespaces": ()}

    registered_model_name: Optional[str] = None
    endpoint_name: Optional[str] = None
    workload_size: str = "Small"
    workload_type: str = "GPU_SMALL"
    scale_to_zero: bool = True


# ---------------------------------------------------------------------------
# Monitoring config
# ---------------------------------------------------------------------------

class MonitoringConfig(BaseModel):
    model_config = {"extra": "allow", "protected_namespaces": ()}

    drift_threshold: float = 0.1
    error_rate_threshold: float = 0.05
    latency_p95_threshold_ms: float = 1000


# ---------------------------------------------------------------------------
# Top-level pipeline config
# ---------------------------------------------------------------------------

class HubConfig(BaseModel):
    """Hugging Face Hub access.  See src/utils/hub.py."""

    model_config = {"extra": "allow", "protected_namespaces": ()}

    # A Databricks secret holding a Hugging Face token, as "scope/key".  Needed
    # for gated models (Llama, Gemma, Mistral, ...), private repos and pushing.
    token_secret: Optional[str] = None

    # Publish the trained model to this Hub repo ("org/name") after training.
    push_to_hub: Optional[str] = None
    push_private: bool = True

    @field_validator("token_secret")
    @classmethod
    def _validate_secret_ref(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        scope, sep, key = v.partition("/")
        if not sep or not scope or not key or "/" in key:
            raise ValueError(f"hub.token_secret must be 'scope/key', got {v!r}")
        return v

    @field_validator("push_to_hub")
    @classmethod
    def _validate_repo_id(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and v.count("/") != 1:
            raise ValueError(f"hub.push_to_hub must be a Hub repo id 'org/name', got {v!r}")
        return v


class PipelineConfig(BaseModel):
    model_config = {"extra": "allow", "protected_namespaces": ()}

    model: ModelConfig
    data: DataConfig
    training: TrainingConfig = TrainingConfig()
    mlflow: MLflowConfig = MLflowConfig()
    output: OutputConfig = OutputConfig()
    serving: ServingConfig = ServingConfig()
    monitoring: MonitoringConfig = MonitoringConfig()
    hub: HubConfig = HubConfig()

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "PipelineConfig":
        with open(path, "r") as f:
            raw = yaml.safe_load(f)
        return cls(**raw)

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


# ---------------------------------------------------------------------------
# Convenience loader
# ---------------------------------------------------------------------------

def load_config(config_path: Union[str, Path]) -> PipelineConfig:
    """Load a YAML config and return a validated ``PipelineConfig``."""
    return PipelineConfig.from_yaml(config_path)
