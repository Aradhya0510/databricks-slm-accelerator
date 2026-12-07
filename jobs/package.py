"""Package a trained model as a serving PyFunc, logged into its training run.

Usage:
    python jobs/package.py                        # the last run, from the manifest
    python jobs/package.py --run_id <mlflow-run>

Runs on a GPU: a merged QLoRA model keeps its 4-bit weights, and loading them
needs CUDA.  It checks the packaged model answers a test input, and registers
nothing -- jobs/deploy.py registers it under the target's Unity Catalog name,
which an AI Runtime task like this one cannot be given.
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
    parser = argparse.ArgumentParser(description="Package a fine-tuned SLM for serving")
    parser.add_argument("--config_path", type=str, default=None,
                        help="Pipeline config (default: the one chosen in jobs/air/pipeline.env)")
    parser.add_argument("--run_id", type=str, default=None,
                        help="Training run to package (default: the run manifest's)")
    parser.add_argument("--skip_validation", action="store_true",
                        help="Do not run a test input through the packaged model")
    parser.add_argument("--expected_run_name", type=str, default=None,
                        help="Refuse a run manifest written by any other training run")
    args = parser.parse_args()

    from src import pipeline

    result = pipeline.package(
        args.config_path,
        run_id=args.run_id,
        expected_run_name=args.expected_run_name,
        validate=not args.skip_validation,
    )
    print(f"Packaged training run {result['run_id']} as {result['serving_model_uri']}")
    return 0


if __name__ == "__main__":
    # Exit only on failure. A bare sys.exit(0) is reported as a failed task
    # when this file is exec'd as a Databricks Python task.
    _status = main()
    if _status:
        sys.exit(_status)
