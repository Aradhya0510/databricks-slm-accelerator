"""Evaluate a trained model: perplexity, generation quality and latency for a
language model; accuracy and macro precision/recall/F1 for a classifier.

Usage:
    python jobs/evaluate.py                       # the last run, from the manifest
    python jobs/evaluate.py --run_id <mlflow-run>
    python jobs/evaluate.py --config_path configs/sft_phi3_config.yaml --eval_type perplexity

The results are logged as metrics on the training run.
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
    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned SLM")
    parser.add_argument("--config_path", type=str, default=None,
                        help="Pipeline config (default: the one chosen in jobs/air/pipeline.env)")
    parser.add_argument("--run_id", type=str, default=None,
                        help="Training run to evaluate (default: the run manifest's)")
    parser.add_argument("--eval_type", type=str, default="all",
                        choices=["perplexity", "generation", "benchmark", "classification", "all"])
    parser.add_argument("--expected_run_name", type=str, default=None,
                        help="Refuse a run manifest written by any other training run")
    args = parser.parse_args()

    from src import pipeline

    result = pipeline.evaluate(
        args.config_path,
        run_id=args.run_id,
        eval_type=args.eval_type,
        expected_run_name=args.expected_run_name,
    )
    for k, v in sorted(result["metrics"].items()):
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    # Exit only on failure. A bare sys.exit(0) is reported as a failed task
    # when this file is exec'd as a Databricks Python task.
    _status = main()
    if _status:
        sys.exit(_status)
