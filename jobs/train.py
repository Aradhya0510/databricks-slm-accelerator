"""Fine-tune a small language model on Databricks AI Runtime.

Usage (one process per GPU on this node):
    python jobs/train.py --config_path configs/sft_phi3_config.yaml

Usage (force a single process, e.g. for debugging on an 8-GPU node):
    python jobs/train.py --config_path configs/... --num_gpus 1

Submitted through ``databricks air run`` or an ``ai_runtime_task``, AI Runtime
runs this once per node.  When there is more than one process to start -- more
than one GPU on the node, or more than one node -- it relaunches itself under
``torchrun``; each worker lands back here with ``LOCAL_RANK`` set and trains.
See ``src/engine/launch.py``.  The run manifest the later stages read is
written to the config's ``output.results_dir``.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Support running this file straight from a checkout (the AI Runtime code
# snapshot at $CODE_SOURCE_PATH, a serverless Python task, `python jobs/...`).
# Only the project root goes on the path -- adding src/ too would make both
# `import config` and `import src.config` resolve, to two module objects.
try:
    _this_file = Path(__file__).resolve()
except NameError:  # Databricks spark_python_task exec() context
    _this_file = Path(sys.argv[0]).resolve() if sys.argv else Path(os.getcwd())

_PROJECT_ROOT = _this_file.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune a small language model")
    parser.add_argument(
        "--config_path", type=str, default=None,
        help="Pipeline config (default: the one chosen in jobs/air/pipeline.env)",
    )
    parser.add_argument(
        "--num_gpus", type=int, default=None,
        help="Training processes per node (default: every GPU on the node)",
    )
    args = parser.parse_args()

    from src import pipeline
    from src.engine.launch import run_torchrun
    from src.utils.environment import gpus_per_node, is_distributed_worker, is_rank_zero, num_nodes

    config_path = str(pipeline.resolve_config_path(args.config_path))

    from src.utils.hub import configure_hub_access

    # Once per node, before any workers exist: they inherit HF_TOKEN.
    configure_hub_access(pipeline.load_pipeline_config(config_path).hub)

    if not is_distributed_worker():
        nproc = max(args.num_gpus or gpus_per_node(), 1)
        if nproc * num_nodes() > 1:
            # Absolute path: the workers start from torchrun's working directory.
            return run_torchrun(__file__, ["--config_path", config_path], nproc)

    result = pipeline.train(config_path)

    if is_rank_zero():
        print(f"\nTraining complete. MLflow run: {result['run_id']}")
        for k, v in sorted(result["metrics"].items()):
            print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
