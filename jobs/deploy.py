"""Register the packaged model to Unity Catalog, then serve it.

Usage:
    python jobs/deploy.py --model_name main.slm.phi3_sft --expected_run_name prod-train
    python jobs/deploy.py --model_name main.slm.phi3_sft --model_version 3   # an existing version

Without --model_version it registers the PyFunc jobs/package.py logged, under
--model_name, and deploys that version.  Runs on serverless CPU: registering
is registry calls only, and waiting for an endpoint needs no GPU.  The bundle
passes each target its own model and endpoint names, and --expected_run_name
so a run manifest written by another target's training run is refused.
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
    parser = argparse.ArgumentParser(description="Register and deploy a fine-tuned SLM")
    parser.add_argument("--config_path", type=str, default=None,
                        help="Pipeline config (default: the one chosen in jobs/air/pipeline.env)")
    parser.add_argument("--model_version", type=str, default=None,
                        help="Existing version to deploy (default: register the packaged model)")
    parser.add_argument("--model_name", type=str, default=None,
                        help="UC model name, catalog.schema.model (default: serving.registered_model_name)")
    parser.add_argument("--endpoint_name", type=str, default=None,
                        help="Serving endpoint (default: serving.endpoint_name)")
    parser.add_argument("--expected_run_name", type=str, default=None,
                        help="Refuse a run manifest written by any other training run")
    args = parser.parse_args()

    from src import pipeline

    result = pipeline.deploy(
        args.config_path,
        model_version=args.model_version,
        model_name=args.model_name,
        endpoint_name=args.endpoint_name,
        expected_run_name=args.expected_run_name,
    )
    print(f"Endpoint {result['endpoint_name']} is {result['state']}")
    return 0


if __name__ == "__main__":
    # Exit only on failure. A bare sys.exit(0) is reported as a failed task
    # when this file is exec'd as a Databricks Python task.
    _status = main()
    if _status:
        sys.exit(_status)
