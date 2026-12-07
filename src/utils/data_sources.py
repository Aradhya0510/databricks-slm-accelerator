"""One loader for every task's training and validation data.

Three kinds of source, chosen by which config field is set:

* a **file or directory** -- ``.jsonl``/``.json``/``.csv``/``.parquet``, or a
  directory of them (``data.train_data_path``);
* a **Unity Catalog table** (``data.train_table``), read over Spark Connect;
* a **Hugging Face Hub dataset** (``data.hub_dataset``), with an optional
  config name, revision and named splits.

Each task used to carry its own copy of the file loader, and they had drifted:
only instruction tuning read UC tables, so DPO and text classification failed
on a config the schema accepted, and every copy ended in a bare
``load_dataset(path)`` fallback that turned a typo into a confusing Hub error.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from datasets import Dataset, load_dataset

_FILE_FORMATS = {
    ".jsonl": "json",
    ".json": "json",
    ".csv": "csv",
    ".parquet": "parquet",
    ".pq": "parquet",
}


def has_validation_source(data_cfg) -> bool:
    """True when validation data comes from its own source, not a split."""
    if data_cfg.hub_dataset:
        return bool(data_cfg.hub_val_split)
    return bool(data_cfg.val_data_path or data_cfg.val_table)


def load_split(data_cfg, split: str = "train") -> Dataset:
    """Load the ``"train"`` or ``"val"`` split from whichever source is configured."""
    if split not in ("train", "val"):
        raise ValueError(f"split must be 'train' or 'val', got {split!r}")

    if data_cfg.hub_dataset:
        hub_split = data_cfg.hub_train_split if split == "train" else data_cfg.hub_val_split
        if not hub_split:
            raise ValueError(
                "No validation split configured for the Hub dataset: set "
                "data.hub_val_split, or leave it unset to split by val_split_ratio."
            )
        return load_hub_dataset(
            data_cfg.hub_dataset,
            split=hub_split,
            config_name=data_cfg.hub_dataset_config,
            revision=data_cfg.hub_revision,
        )

    table = data_cfg.train_table if split == "train" else data_cfg.val_table
    if table:
        return load_dataset_from_table(table)

    path = data_cfg.train_data_path if split == "train" else data_cfg.val_data_path
    if not path:
        raise ValueError(
            f"No data source configured for split {split!r}: set "
            f"{split}_data_path, {split}_table or data.hub_dataset."
        )
    return load_dataset_from_path(path)


def load_dataset_from_path(path: str) -> Dataset:
    """A file, or a directory of files of one format."""
    p = Path(path)

    if p.is_file():
        fmt = _FILE_FORMATS.get(p.suffix.lower())
        if fmt is None:
            raise ValueError(
                f"Cannot load {path}: unsupported extension {p.suffix!r}. "
                f"Supported: {', '.join(sorted(_FILE_FORMATS))}."
            )
        return load_dataset(fmt, data_files=str(p), split="train")

    if p.is_dir():
        for fmt in ("json", "csv", "parquet"):
            files = sorted(
                str(f) for f in p.iterdir()
                if f.is_file() and _FILE_FORMATS.get(f.suffix.lower()) == fmt
            )
            if files:
                return load_dataset(fmt, data_files=files, split="train")
        raise ValueError(
            f"No .jsonl, .json, .csv or .parquet files in {path}. To load a "
            f"Hugging Face Hub dataset, set data.hub_dataset instead."
        )

    raise FileNotFoundError(
        f"{path} does not exist. For a Hugging Face Hub dataset, set "
        f"data.hub_dataset rather than a data path."
    )


def load_hub_dataset(
    name: str,
    *,
    split: str,
    config_name: Optional[str] = None,
    revision: Optional[str] = None,
) -> Dataset:
    """A split of a Hugging Face Hub dataset, with access errors explained."""
    from .hub import explain_hub_errors, hub_token

    with explain_hub_errors(name):
        return load_dataset(
            name,
            config_name,
            split=split,
            revision=revision,
            token=hub_token(),
        )


def load_dataset_from_table(table: str) -> Dataset:
    """Read a Unity Catalog table into a Hugging Face Dataset.

    AI Runtime has no local Spark; the table is read over Spark Connect
    through Databricks Connect.
    """
    try:
        from databricks.connect import DatabricksSession
    except ImportError as exc:
        raise RuntimeError(
            f"Reading '{table}' needs Databricks Connect, which is not "
            f"available here. Use a file path instead when running off Databricks."
        ) from exc

    spark = DatabricksSession.builder.getOrCreate()
    pdf = spark.read.table(table).toPandas()

    if pdf.empty:
        raise ValueError(f"Table '{table}' is empty.")

    return Dataset.from_pandas(pdf, preserve_index=False)
