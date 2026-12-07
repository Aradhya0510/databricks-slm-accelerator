"""Model-family-specific configuration.

SLM model-family differences are captured as lightweight dataclass configs.
Most adaptation is handled by the tokenizer's chat_template; this module
captures the remaining quirks: LoRA target modules, padding side, special
token fixes.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Dict, List, Optional, Union


@dataclass(frozen=True)
class ModelFamilyConfig:
    """Declarative config for a model family's known quirks."""

    family: str
    # A list of module names, or PEFT's "all-linear" (every linear layer
    # except the output head).
    lora_target_modules: Union[List[str], str]
    padding_side: str = "right"
    # Some models need the EOS token set as the pad token
    use_eos_as_pad: bool = False
    # Some models don't ship a default chat template
    default_system_prompt: Optional[str] = None


# ---------------------------------------------------------------------------
# Registry of known model families
# ---------------------------------------------------------------------------

_FAMILY_CONFIGS: Dict[str, ModelFamilyConfig] = {
    "phi-2": ModelFamilyConfig(
        family="phi-2",
        # transformers' native Phi (model_type "phi"): separate q/k/v plus
        # "dense", not phi-3's fused qkv_proj.  ("Wqkv"/"out_proj" belonged to
        # the retired remote-code version and match nothing today.)
        lora_target_modules=["q_proj", "k_proj", "v_proj", "dense", "fc1", "fc2"],
        padding_side="right",
        use_eos_as_pad=True,
    ),
    "phi-3": ModelFamilyConfig(
        family="phi-3",
        lora_target_modules=["qkv_proj", "o_proj", "gate_up_proj", "down_proj"],
        padding_side="right",
        use_eos_as_pad=True,
    ),
    "phi-4": ModelFamilyConfig(
        family="phi-4",
        lora_target_modules=["qkv_proj", "o_proj", "gate_up_proj", "down_proj"],
        padding_side="right",
        use_eos_as_pad=True,
    ),
    "llama": ModelFamilyConfig(
        family="llama",
        lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                              "gate_proj", "up_proj", "down_proj"],
        padding_side="right",
        use_eos_as_pad=True,
    ),
    "mistral": ModelFamilyConfig(
        family="mistral",
        lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                              "gate_proj", "up_proj", "down_proj"],
        padding_side="right",
        use_eos_as_pad=True,
    ),
    "gemma": ModelFamilyConfig(
        family="gemma",
        lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                              "gate_proj", "up_proj", "down_proj"],
        padding_side="right",
        use_eos_as_pad=True,
    ),
    "qwen": ModelFamilyConfig(
        family="qwen",
        lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                              "gate_proj", "up_proj", "down_proj"],
        padding_side="right",
        use_eos_as_pad=False,
    ),
}


# Architectures with no entry: LoRA on every linear layer, which PEFT
# resolves for any model, rather than another family's module names.
_GENERIC_CONFIG = ModelFamilyConfig(
    family="generic",
    lora_target_modules="all-linear",
    padding_side="right",
    use_eos_as_pad=True,
)

# config.json model_type -> family.  Authoritative where the name is not: a
# Volume snapshot ("/Volumes/.../base_model") or a fine-tune ("acme/support-bot").
_MODEL_TYPE_FAMILIES = {
    "phi": "phi-2",
    "phi3": "phi-3",
    "llama": "llama",
    "mistral": "mistral",
    "mixtral": "mistral",
    "gemma": "gemma",
    "gemma2": "gemma",
    "gemma3": "gemma",
    "gemma3_text": "gemma",
    "qwen2": "qwen",
    "qwen2_moe": "qwen",
    "qwen3": "qwen",
    "qwen3_moe": "qwen",
    # Qwen3.5 is hybrid: its full-attention and MLP layers carry the Qwen
    # names; the linear-attention layers (in_proj_*) are not targeted.
    "qwen3_5": "qwen",
    "qwen3_5_text": "qwen",
}

_NAME_PATTERNS = [
    ("phi-4", "phi-4"),
    ("phi-3", "phi-3"), ("phi-2", "phi-2"), ("phi", "phi-3"),
    ("llama", "llama"),
    ("mistral", "mistral"), ("mixtral", "mistral"),
    ("gemma", "gemma"),
    ("qwen", "qwen"),
]


@functools.lru_cache(maxsize=64)
def checkpoint_model_type(model_name: str) -> Optional[str]:
    """``model_type`` from the checkpoint's ``config.json``, or ``None``."""
    try:
        from transformers import AutoConfig

        return AutoConfig.from_pretrained(model_name).model_type
    except Exception:  # noqa: BLE001 - unreadable config: fall back to the name
        return None


def detect_model_family(model_name: str, strict: bool = False) -> str:
    """The model family: from ``model_type``, else the name, else ``"generic"``.

    ``model_type`` is checked first because names stop being informative as
    soon as a model is snapshotted or fine-tuned.  Name patterns cover
    configs that cannot be read (offline, gated without a token yet) and
    distinguish what one model_type covers (Phi-4 ships as ``phi3``).

    An unknown family used to fall back to llama's projection names, which
    Falcon, GPT-2 and MPT do not have; PEFT then failed deep inside target
    resolution.  It now gets ``"generic"`` -- LoRA on all linear layers --
    or, with ``strict=True``, raises.
    """
    name_lower = model_name.lower()
    for pattern, family in _NAME_PATTERNS:
        # A name that says phi-4 is more specific than model_type "phi3".
        if pattern == "phi-4" and pattern in name_lower:
            return family

    family = _MODEL_TYPE_FAMILIES.get(checkpoint_model_type(model_name) or "")
    if family:
        return family

    for pattern, family in _NAME_PATTERNS:
        if pattern in name_lower:
            return family

    if strict:
        raise ValueError(
            f"Unrecognised model family for '{model_name}'. Known families: "
            f"{sorted(_FAMILY_CONFIGS)}. Either add an entry to _FAMILY_CONFIGS "
            f"or set model.lora_target_modules explicitly in your config."
        )

    print(
        f"Note: unrecognised model family for '{model_name}'; LoRA will target "
        f"all linear layers. Set model.lora_target_modules to choose them."
    )
    return "generic"


def get_model_family_config(
    model_name: str, strict: bool = False,
) -> ModelFamilyConfig:
    """Return the ``ModelFamilyConfig`` for a model, auto-detecting the family."""
    family = detect_model_family(model_name, strict=strict)
    return _FAMILY_CONFIGS.get(family, _GENERIC_CONFIG)
