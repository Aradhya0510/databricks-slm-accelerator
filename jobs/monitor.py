"""Report on a serving endpoint, failing the run on a threshold breach.

Usage:
    python jobs/monitor.py --fail_on_breach
    python jobs/monitor.py --endpoint_name phi3-sft-endpoint --output_path /Volumes/.../report.json

Thresholds come from the pipeline config's monitoring section.
"""

from __future__ import annotations

import argparse
import json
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
    parser = argparse.ArgumentParser(description="Monitor a deployed SLM endpoint")
    parser.add_argument("--config_path", type=str, default=None,
                        help="Pipeline config (default: the one chosen in jobs/air/pipeline.env)")
    parser.add_argument("--endpoint_name", type=str, default=None,
                        help="Serving endpoint (default: serving.endpoint_name)")
    parser.add_argument("--output_path", type=str, default=None,
                        help="Also write the report as JSON here")
    parser.add_argument("--fail_on_breach", action="store_true",
                        help="Exit non-zero on a threshold breach, so the job's "
                             "failure notification is the alert")
    args = parser.parse_args()

    from src import pipeline

    try:
        report = pipeline.monitor(
            args.config_path,
            endpoint_name=args.endpoint_name,
            output_path=args.output_path,
            fail_on_breach=args.fail_on_breach,
        )
    except pipeline.ThresholdBreach as breach:
        print(f"BREACH: {breach}")
        return 1

    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    # Exit only on failure. A bare sys.exit(0) is reported as a failed task
    # when this file is exec'd as a Databricks Python task.
    _status = main()
    if _status:
        sys.exit(_status)
