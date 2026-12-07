"""Repo-wide invariants that nothing else checks.

Notebooks and Streamlit pages are never imported by the rest of the suite, so
a mistake in them ships silently. These are cheap and catch that.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


def _repo_python_files():
    """Python files that are part of the repo: tracked, or new but not ignored.

    Globbing the directory instead also picked up generated trees inside the
    checkout -- MLflow's ``mlruns/``, virtualenvs, build output -- whose
    contents are not the repo's code.
    """
    import subprocess

    try:
        out = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "--", "*.py"],
            cwd=REPO, capture_output=True, text=True, check=True,
        ).stdout
        paths = [REPO / line for line in out.splitlines() if line]
    except (OSError, subprocess.CalledProcessError):
        skip = {".git", ".github", "build", "dist", "mlruns", ".venv", "venv"}
        paths = [p for p in REPO.rglob("*.py") if not skip & set(p.relative_to(REPO).parts)]

    return sorted(
        p for p in paths
        if p.is_file() and ".github" not in p.relative_to(REPO).parts
    )


PYTHON_FILES = _repo_python_files()


def test_there_are_python_files_to_check():
    assert len(PYTHON_FILES) > 10


@pytest.mark.parametrize(
    "path", PYTHON_FILES, ids=lambda p: str(p.relative_to(REPO)),
)
def test_file_parses(path):
    """Every Python file in the repo must be syntactically valid."""
    ast.parse(path.read_text(), filename=str(path))


NOTEBOOKS = sorted((REPO / "notebooks").glob("*.py"))
JOB_SCRIPTS = sorted((REPO / "jobs").glob("*.py"))

_HEADER = "# Databricks notebook source"
_CELL = "# COMMAND ----------"


def _cells(path):
    return path.read_text().removeprefix(_HEADER).split(_CELL)


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: str(p.relative_to(REPO)))
def test_notebooks_are_databricks_source(path):
    """Without the header, a bundle deploys the file as a plain script, and a
    notebook task pointed at it fails to start."""
    assert path.read_text().startswith(_HEADER), f"{path.name} lacks the notebook header"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: str(p.relative_to(REPO)))
def test_magic_cells_hold_only_magic(path):
    """A plain Python line ahead of ``# MAGIC %pip`` in the same cell turns the
    whole cell into Python, and the install silently never runs."""
    for cell in _cells(path):
        lines = [l for l in cell.strip().splitlines() if l.strip()]
        if any(l.startswith("# MAGIC %") for l in lines):
            stray = [l for l in lines if not l.startswith("# MAGIC")]
            assert not stray, f"{path.name}: non-magic line in a magic cell: {stray[0]!r}"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: str(p.relative_to(REPO)))
def test_notebooks_install_from_the_runtime_requirements(path):
    """Notebooks run on the databricks_ai_v6 environment, like the jobs, and add
    only requirements_runtime.txt -- so a notebook cannot drift onto versions
    the jobs do not run."""
    for line in path.read_text().splitlines():
        if line.startswith("# MAGIC %pip install"):
            assert "requirements_runtime.txt" in line, f"{path.name}: unexpected install: {line!r}"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: str(p.relative_to(REPO)))
def test_notebooks_do_not_add_src_to_the_path(path):
    """Adding both the root and src/ makes one module importable under two names.

    ``import config`` and ``import src.config`` would then resolve to two
    different module objects, each with its own registry state.
    """
    source = path.read_text()
    assert '"src"' not in source and "'src'" not in source, (
        f"{path.name} appears to add src/ to sys.path"
    )


# ---------------------------------------------------------------------------
# Job entry points
# ---------------------------------------------------------------------------

def test_there_are_job_scripts():
    assert {p.name for p in JOB_SCRIPTS} >= {
        "train.py", "evaluate.py", "package.py", "deploy.py", "monitor.py",
    }


@pytest.mark.parametrize("path", JOB_SCRIPTS, ids=lambda p: p.name)
def test_job_entry_points_are_scripts_not_notebooks(path):
    """AI Runtime and serverless Python tasks run these with python, not as notebooks."""
    assert not path.read_text().startswith(_HEADER), f"{path.name} is a notebook"
    assert "dbutils" not in path.read_text(), f"{path.name} depends on dbutils"


@pytest.mark.parametrize("path", JOB_SCRIPTS, ids=lambda p: p.name)
def test_job_entry_points_have_no_import_side_effects(path):
    """Importing a job module must not install packages or start work."""
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        dumped = ast.dump(node)
        assert "check_call" not in dumped, f"{path.name} runs a subprocess at import time"
        assert "pip" not in dumped.lower() or "pipeline" in dumped, (
            f"{path.name} may install packages at import time"
        )


@pytest.mark.parametrize("path", JOB_SCRIPTS, ids=lambda p: p.name)
def test_job_entry_points_do_not_add_src_to_the_path(path):
    source = path.read_text()
    assert '"src"' not in source and "'src'" not in source, (
        f"{path.name} appears to add src/ to sys.path"
    )


@pytest.mark.parametrize("name", ["deploy.py", "monitor.py", "evaluate.py", "package.py"])
def test_python_task_scripts_exit_only_on_failure(name):
    """A bare sys.exit(0) is reported as a failed Databricks Python task, which
    made every healthy monitoring run look like a failed job."""
    source = (REPO / "jobs" / name).read_text()
    assert "sys.exit(main())" not in source, f"{name} calls sys.exit with a success code"
