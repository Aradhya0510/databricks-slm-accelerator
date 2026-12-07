"""Data loading and tokenization for text classification datasets."""

from __future__ import annotations

from typing import List, Optional, Sequence

from datasets import ClassLabel, Dataset
from transformers import PreTrainedTokenizer

from ...config.schema import DataConfig


def load_classification_dataset(data_cfg: DataConfig, split: str = "train") -> Dataset:
    """Load a split with its columns renamed to ``text`` and ``label``.

    Labels are left as they are -- strings, integers or a ``ClassLabel`` --
    because turning strings into ids needs one mapping shared by every split;
    see :func:`resolve_label_names` and :func:`encode_labels`.
    """
    from ...utils.data_sources import load_split

    ds = load_split(data_cfg, split)

    if data_cfg.text_column != "text" and data_cfg.text_column in ds.column_names:
        ds = ds.rename_column(data_cfg.text_column, "text")
    if data_cfg.label_column != "label" and data_cfg.label_column in ds.column_names:
        ds = ds.rename_column(data_cfg.label_column, "label")

    missing = {"text", "label"} - set(ds.column_names)
    if missing:
        raise ValueError(
            f"Classification dataset ({split}) is missing {sorted(missing)}. "
            f"Available: {ds.column_names}. Set data.text_column and "
            f"data.label_column to the dataset's column names."
        )
    return ds


def resolve_label_names(
    train_ds: Dataset, configured: Optional[Sequence[str]] = None,
) -> Optional[List[str]]:
    """The names of label ids ``0..n-1``, decided once from the training split.

    In order of preference: ``model.label_names`` from the config; the names
    of a Hub dataset's ``ClassLabel`` feature; the sorted distinct string
    labels.  Integer labels without names give ``None``.

    Deciding this per split used to give a different mapping whenever the
    validation split lacked a class -- ``{"neg": 0, "pos": 1}`` against
    ``{"pos": 0}`` -- and the validation metrics were silently wrong.
    """
    if configured:
        return list(configured)
    feature = train_ds.features["label"]
    if isinstance(feature, ClassLabel):
        return list(feature.names)
    if getattr(feature, "dtype", None) in ("string", "large_string"):
        return sorted(set(train_ds["label"]))
    return None


def encode_labels(
    ds: Dataset, label_names: Optional[Sequence[str]], num_labels: int, split: str,
) -> Dataset:
    """Integer label ids in ``[0, num_labels)``, using the shared mapping."""
    feature = ds.features["label"]

    if getattr(feature, "dtype", None) in ("string", "large_string"):
        if not label_names:
            raise ValueError(f"String labels in the {split} split but no label names to map them with.")
        label2id = {name: i for i, name in enumerate(label_names)}
        unknown = sorted(set(ds["label"]) - set(label2id))
        if unknown:
            raise ValueError(
                f"The {split} split has labels {unknown} that the training "
                f"labels {list(label_names)} do not. Set model.label_names to "
                f"the full list of classes."
            )
        ds = ds.map(lambda x: {"label": label2id[x["label"]]})
        ds = ds.cast_column("label", ClassLabel(names=list(label_names)))

    ids = set(ds["label"])
    bad = sorted(i for i in ids if not 0 <= int(i) < num_labels)
    if bad:
        raise ValueError(
            f"The {split} split has label ids {bad} outside [0, {num_labels}). "
            f"Set model.num_labels to the number of classes."
        )
    return ds


def tokenize_classification_dataset(
    ds: Dataset,
    tokenizer: PreTrainedTokenizer,
    data_cfg: DataConfig,
) -> Dataset:
    """Tokenize a classification dataset for SequenceClassification models."""

    def tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=data_cfg.max_seq_length,
            padding=False,
        )

    ds = ds.map(tokenize_fn, batched=True, remove_columns=["text"])
    return ds
