#!/usr/bin/env bash
# Packages the last training run's model as a serving PyFunc and records it in
# the run manifest; the serverless deploy stage registers it. Runs on a GPU: a
# merged QLoRA model keeps 4-bit weights, and loading them needs CUDA.
set -euo pipefail

# AI Runtime points $CODE_SOURCE_PATH at the first top-level entry of the
# extracted code: the repo itself for a `databricks air run` snapshot, but one
# of src/, jobs/, configs/ for the bundle's tarball, which extracts them side
# by side.
if [[ -f "$CODE_SOURCE_PATH/jobs/train.py" ]]; then
  cd "$CODE_SOURCE_PATH"
else
  cd "$(dirname "$CODE_SOURCE_PATH")"
fi
source jobs/air/pipeline.env

exec python jobs/package.py --config_path "$SLM_CONFIG_PATH"
