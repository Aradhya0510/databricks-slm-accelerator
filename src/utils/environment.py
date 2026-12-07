"""Runtime helpers — process rank, GPU detection, precision and attention."""

from __future__ import annotations

import os
import subprocess
from typing import Optional


# ---------------------------------------------------------------------------
# Process identity
# ---------------------------------------------------------------------------

def is_rank_zero() -> bool:
    """True when this process is global rank 0 (or not running distributed).

    Uses ``RANK`` rather than ``LOCAL_RANK`` so that in multi-node runs exactly
    one process across the whole job — not one per node — writes the MLflow
    run, checkpoints and reports.
    """
    return int(os.environ.get("RANK", "0")) == 0


def local_rank() -> int:
    """This process's GPU index on its own node."""
    return int(os.environ.get("LOCAL_RANK", "0"))


def is_distributed_worker() -> bool:
    """True inside a process started by a distributed launcher.

    ``torchrun`` and ``@distributed`` both set ``LOCAL_RANK`` per process.
    ``WORLD_SIZE`` is not a usable signal: AI Runtime sets it on every node of
    a multi-node task *before* any launcher runs, so a node-level script would
    mistake itself for a worker and train one process on an 8-GPU node.
    """
    return "LOCAL_RANK" in os.environ


def world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def num_nodes() -> int:
    """Nodes in this AI Runtime task; AI Runtime sets ``NUM_NODES`` on multi-node runs."""
    return int(os.environ.get("NUM_NODES", "1"))


def gpus_per_node() -> int:
    """GPUs this node should run one process each on.

    Prefers ``LOCAL_WORLD_SIZE``, which AI Runtime sets from the accelerator
    type on multi-node tasks, and falls back to counting devices.
    """
    local = os.environ.get("LOCAL_WORLD_SIZE")
    if local:
        return int(local)
    return get_gpu_count()


# ---------------------------------------------------------------------------
# GPU helpers
# ---------------------------------------------------------------------------

def get_gpu_count() -> int:
    """Return the number of NVIDIA GPUs.

    Prefers ``nvidia-smi`` so counting GPUs does not initialise CUDA in the
    parent process — which matters before forking training workers.
    """
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            lines = [l.strip() for l in result.stdout.strip().splitlines() if l.strip()]
            return len(lines)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    try:
        import torch

        return torch.cuda.device_count()
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# Mixed precision
# ---------------------------------------------------------------------------

def resolve_precision(requested: str = "auto") -> str:
    """Resolve a precision setting against the hardware actually present.

    ``bf16`` needs Ampere or newer. Every AI Runtime accelerator has it, but
    the same code runs on CPU in CI, where neither half precision is usable.

    Returns one of ``"bf16"``, ``"fp16"`` or ``"fp32"``.
    """
    import torch

    if not torch.cuda.is_available():
        return "fp32"

    def _bf16_ok() -> bool:
        try:
            return bool(torch.cuda.is_bf16_supported())
        except Exception:
            return False

    if requested == "auto":
        return "bf16" if _bf16_ok() else "fp16"

    if requested == "bf16" and not _bf16_ok():
        print(
            "Warning: precision 'bf16' requested but this GPU does not support "
            "it; falling back to fp16."
        )
        return "fp16"

    return requested


def resolve_attn_implementation(requested: str = "auto") -> Optional[str]:
    """Pick an attention implementation that is actually installed and usable.

    FlashAttention-2 is not part of the AI Runtime environment, and it needs
    Ampere or newer.  ``auto`` tries FA2, then SDPA, then eager.
    """
    import torch

    if requested and requested != "auto":
        return requested

    if not torch.cuda.is_available():
        return "sdpa"

    try:
        import flash_attn  # noqa: F401

        if torch.cuda.is_bf16_supported():
            return "flash_attention_2"
    except ImportError:
        pass

    return "sdpa"


def pin_single_gpu() -> str:
    """Restrict this process to one GPU so HF Trainer cannot pick DataParallel.

    Narrows ``CUDA_VISIBLE_DEVICES`` to its first entry rather than only
    setting it when unset: a platform that pre-sets it to every GPU on the
    node would otherwise leave all of them visible, and a single process that
    sees several GPUs silently falls back to DataParallel.

    Must run before CUDA is initialised; afterwards the device count is cached
    and the change has no effect, which is warned about rather than ignored.

    Returns:
        The device id now visible.
    """
    import sys

    current = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    devices = [d.strip() for d in current.split(",") if d.strip()]
    chosen = devices[0] if devices else "0"
    os.environ["CUDA_VISIBLE_DEVICES"] = chosen

    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized() and torch.cuda.device_count() > 1:
        print(
            "Warning: CUDA was initialised before pinning to one GPU, so "
            f"{torch.cuda.device_count()} GPUs remain visible and HF Trainer will "
            "use DataParallel. Restart the Python process before training."
        )
    return chosen
