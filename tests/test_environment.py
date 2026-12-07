"""Environment helpers: rank identity, precision, attention."""

from __future__ import annotations

import pytest

from src.utils.environment import (
    gpus_per_node,
    is_distributed_worker,
    is_rank_zero,
    local_rank,
    num_nodes,
    pin_single_gpu,
    resolve_precision,
    world_size,
)


def test_rank_zero_uses_global_rank(monkeypatch):
    monkeypatch.delenv("RANK", raising=False)
    assert is_rank_zero() is True

    # Second node, first local process: LOCAL_RANK is 0 but RANK is not.
    monkeypatch.setenv("RANK", "8")
    monkeypatch.setenv("LOCAL_RANK", "0")
    assert is_rank_zero() is False
    assert local_rank() == 0


def test_worker_detection_uses_local_rank(monkeypatch):
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    assert is_distributed_worker() is False

    monkeypatch.setenv("LOCAL_RANK", "3")
    assert is_distributed_worker() is True


def test_node_level_world_size_does_not_make_a_worker(monkeypatch):
    """AI Runtime sets WORLD_SIZE on every node before any launcher runs.

    Treating that as "already a worker" would train one process on an 8-GPU
    node instead of relaunching under torchrun.
    """
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.setenv("WORLD_SIZE", "16")
    monkeypatch.setenv("RANK", "1")
    assert is_distributed_worker() is False
    assert world_size() == 16


def test_topology_comes_from_ai_runtime_variables(monkeypatch):
    monkeypatch.delenv("NUM_NODES", raising=False)
    assert num_nodes() == 1
    monkeypatch.setenv("NUM_NODES", "2")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    assert num_nodes() == 2
    assert gpus_per_node() == 8


@pytest.mark.parametrize("preset, expected", [
    (None, "0"),
    ("0,1,2,3,4,5,6,7", "0"),
    ("3,5", "3"),
])
def test_pin_single_gpu_narrows_to_one_device(monkeypatch, preset, expected):
    import os

    if preset is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", preset)
    assert pin_single_gpu() == expected
    assert os.environ["CUDA_VISIBLE_DEVICES"] == expected


def test_precision_falls_back_to_fp32_without_cuda():
    """bf16 was previously hardcoded on and failed outright on unsupported GPUs."""
    assert resolve_precision("auto") == "fp32"
    assert resolve_precision("bf16") == "fp32"


def test_attention_implementation_never_returns_unavailable_flash():
    """FA2 was forced on whenever CUDA was present, with no fallback."""
    from src.utils.environment import resolve_attn_implementation

    resolved = resolve_attn_implementation("auto")
    assert resolved in {"sdpa", "eager", "flash_attention_2"}
    # No CUDA here, so it must not claim flash attention.
    assert resolved == "sdpa"


def test_explicit_attention_choice_is_respected():
    from src.utils.environment import resolve_attn_implementation

    assert resolve_attn_implementation("eager") == "eager"
