"""PEFT (LoRA / QLoRA) configuration and application utilities."""

from __future__ import annotations

from typing import List, Optional

import torch
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

from ..config.schema import ModelConfig
from .adapters import get_model_family_config


def _present(model: torch.nn.Module, target_modules) -> bool:
    """True when at least one module name ends with one of *target_modules*."""
    if isinstance(target_modules, str):
        return True  # "all-linear" resolves for any model
    leaves = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    return any(t in leaves for t in target_modules)


def build_lora_config(
    model_cfg: ModelConfig,
    task_type: TaskType = TaskType.CAUSAL_LM,
    model: Optional[torch.nn.Module] = None,
) -> LoraConfig:
    """Build a ``LoraConfig`` from the pipeline's ``ModelConfig``.

    If ``lora_target_modules`` is not set in config, uses the model family's.
    Given the *model*, a family guess that names no module in it falls back to
    every linear layer instead of failing inside PEFT; modules the config
    names explicitly are always used as given.
    """
    target_modules = model_cfg.lora_target_modules
    if not target_modules:
        family_cfg = get_model_family_config(model_cfg.model_name)
        target_modules = family_cfg.lora_target_modules
        if model is not None and not _present(model, target_modules):
            print(
                f"Note: none of {target_modules} exist in this model; LoRA "
                f"will target all linear layers instead."
            )
            target_modules = "all-linear"

    return LoraConfig(
        r=model_cfg.lora_r,
        lora_alpha=model_cfg.lora_alpha,
        lora_dropout=model_cfg.lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type=task_type,
    )


def apply_peft(
    model: torch.nn.Module,
    model_cfg: ModelConfig,
    task_type: TaskType = TaskType.CAUSAL_LM,
) -> torch.nn.Module:
    """Prepare model for k-bit training (if quantized) and apply LoRA.

    Returns the PeftModel wrapping the original.
    """
    if model_cfg.quantization != "none":
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
        )

    lora_config = build_lora_config(model_cfg, task_type=task_type, model=model)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model
