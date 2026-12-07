"""The one place the bundle's pipeline config is chosen.

An ``ai_runtime_task`` cannot pass arguments to its command, so the GPU stages
(train, evaluate, register) read their config from ``jobs/air/pipeline.env``.
The serverless deploy and monitoring tasks read the same file through this
module rather than taking a separate bundle variable, which would drift from
it the moment anyone deployed with an override: training would run one config
and deployment package another.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional, Union

PIPELINE_ENV = Path("jobs") / "air" / "pipeline.env"
_DEFAULT_RE = re.compile(r'SLM_CONFIG_PATH="?\$\{SLM_CONFIG_PATH:-([^}]+)\}"?')


def pipeline_config_path(project_root: Union[str, Path]) -> Path:
    """Return the pipeline config, as an absolute path.

    ``SLM_CONFIG_PATH`` in the environment wins, exactly as it does when the
    shell scripts source ``pipeline.env``; otherwise the file's default.
    """
    root = Path(project_root)
    chosen: Optional[str] = os.environ.get("SLM_CONFIG_PATH")

    if not chosen:
        env_file = root / PIPELINE_ENV
        match = _DEFAULT_RE.search(env_file.read_text()) if env_file.is_file() else None
        if not match:
            raise FileNotFoundError(
                f"No config given and no SLM_CONFIG_PATH default in {env_file}. "
                f"Pass --config_path, or set SLM_CONFIG_PATH."
            )
        chosen = match.group(1).strip()

    path = Path(chosen)
    return path if path.is_absolute() else root / path
