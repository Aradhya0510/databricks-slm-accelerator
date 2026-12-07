"""Model-family detection and LoRA target selection."""

from __future__ import annotations

import pytest

from src.model.adapters import (
    _FAMILY_CONFIGS,
    detect_model_family,
    get_model_family_config,
)


@pytest.mark.parametrize(
    "model_name, expected",
    [
        ("microsoft/Phi-3.5-mini-instruct", "phi-3"),
        ("microsoft/phi-4", "phi-4"),
        ("microsoft/phi-2", "phi-2"),
        ("meta-llama/Meta-Llama-3-8B-Instruct", "llama"),
        ("mistralai/Mistral-7B-v0.3", "mistral"),
        ("mistralai/Mixtral-8x7B", "mistral"),
        ("google/gemma-2-9b", "gemma"),
        ("Qwen/Qwen2.5-7B-Instruct", "qwen"),
    ],
)
def test_family_detection(model_name, expected):
    assert detect_model_family(model_name) == expected


@pytest.mark.parametrize("family, config_cls, kwargs", [
    ("phi-2", "PhiConfig", {}),
    ("phi-3", "Phi3Config", {"num_key_value_heads": 2, "pad_token_id": 0}),
    ("llama", "LlamaConfig", {"num_key_value_heads": 2}),
    ("qwen", "Qwen2Config", {"num_key_value_heads": 2}),
    ("mistral", "MistralConfig", {"num_key_value_heads": 2}),
    ("gemma", "GemmaConfig", {"num_key_value_heads": 2, "head_dim": 16}),
    ("gemma", "Gemma2Config", {"num_key_value_heads": 2, "head_dim": 16}),
])
def test_family_target_modules_exist_in_the_real_architecture(family, config_cls, kwargs):
    """Checked against transformers' own modules, not a hand-copied list.

    phi-2's entry used to name "Wqkv"/"out_proj" from the retired remote-code
    model; native Phi has neither, so PEFT matched nothing.
    """
    import transformers
    from transformers import AutoModelForCausalLM

    cfg = getattr(transformers, config_cls)(
        hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=2, vocab_size=128, **kwargs,
    )
    leaves = {n.rsplit(".", 1)[-1] for n, _ in AutoModelForCausalLM.from_config(cfg).named_modules()}
    targets = _FAMILY_CONFIGS[family].lora_target_modules
    assert set(targets) <= leaves, set(targets) - leaves


def test_model_type_identifies_a_snapshot(tmp_path):
    from transformers import Qwen2Config

    from src.model import adapters

    adapters.checkpoint_model_type.cache_clear()
    Qwen2Config().save_pretrained(tmp_path / "base_model")
    assert detect_model_family(str(tmp_path / "base_model")) == "qwen"


def test_a_family_guess_absent_from_the_model_falls_back_to_all_linear():
    from transformers import AutoModelForCausalLM, GPT2Config

    from src.config.schema import ModelConfig
    from src.model.peft_utils import build_lora_config

    model = AutoModelForCausalLM.from_config(GPT2Config(n_embd=32, n_layer=1, n_head=2, vocab_size=128))
    # A name that looks like llama, on a model with GPT-2's c_attn/c_proj.
    cfg = ModelConfig(model_name="acme/llama-ish", task_type="instruction_tuning")
    assert build_lora_config(cfg, model=model).target_modules == "all-linear"

    explicit = ModelConfig(model_name="acme/llama-ish", task_type="instruction_tuning",
                           lora_target_modules=["c_attn"])
    assert build_lora_config(explicit, model=model).target_modules == {"c_attn"}


def test_more_specific_patterns_win():
    """phi-4 must not be swallowed by the generic 'phi' pattern."""
    assert detect_model_family("microsoft/phi-4") == "phi-4"
    assert detect_model_family("microsoft/Phi-3-mini") == "phi-3"


def test_unknown_family_can_be_made_to_raise():
    """The silent llama fallback hands out projections Falcon does not have."""
    with pytest.raises(ValueError, match="Unrecognised model family"):
        detect_model_family("tiiuae/falcon-7b", strict=True)


def test_unknown_family_targets_all_linear_layers(capsys):
    # It used to be handed llama's projections, which Falcon does not have.
    assert detect_model_family("tiiuae/falcon-7b") == "generic"
    assert "unrecognised model family" in capsys.readouterr().out.lower()
    assert get_model_family_config("tiiuae/falcon-7b").lora_target_modules == "all-linear"


def test_every_family_declares_target_modules():
    for family, cfg in _FAMILY_CONFIGS.items():
        assert cfg.lora_target_modules, f"{family} has no LoRA target modules"
        assert cfg.padding_side in {"left", "right"}


def test_every_mapped_model_type_names_a_known_family():
    from src.model.adapters import _MODEL_TYPE_FAMILIES

    assert set(_MODEL_TYPE_FAMILIES.values()) <= set(_FAMILY_CONFIGS)
