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

    # Either a path or a table must be supplied; validated below.
    train_data_path: Optional[str] = None
    val_data_path: Optional[str] = None
    test_data_path: Optional[str] = None

    # A ``catalog.schema.table`` reference reads from Unity Catalog instead of
    # a file, so training data can keep its lineage and governance.
    train_table: Optional[str] = None
    val_table: Optional[str] = None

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
    def _require_a_training_source(self) -> "DataConfig":
        if not self.train_data_path and not self.train_table:
            raise ValueError(
                "No training data configured: set either data.train_data_path "
                "(a file or directory) or data.train_table (a Unity Catalog "
                "catalog.schema.table reference)."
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

class PipelineConfig(BaseModel):
    model_config = {"extra": "allow", "protected_namespaces": ()}

    model: ModelConfig
    data: DataConfig
    training: TrainingConfig = TrainingConfig()
    mlflow: MLflowConfig = MLflowConfig()
    output: OutputConfig = OutputConfig()
    serving: ServingConfig = ServingConfig()
    monitoring: MonitoringConfig = MonitoringConfig()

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
