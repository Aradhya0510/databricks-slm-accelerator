"""Training data from files, UC tables and the Hugging Face Hub, through one
loader, and one label mapping shared by every classification split."""

from __future__ import annotations

import json

import pytest
from datasets import ClassLabel, Dataset, Features, Value
from pydantic import ValidationError

from src.config.schema import DataConfig
from src.tasks.text_classification.formatting import (
    encode_labels,
    load_classification_dataset,
    resolve_label_names,
)
from src.utils import data_sources


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)


# ---------------------------------------------------------------------------
# Config: exactly one training source
# ---------------------------------------------------------------------------

def test_exactly_one_training_source_is_required(tmp_path):
    with pytest.raises(ValidationError, match="hub_dataset"):
        DataConfig()
    with pytest.raises(ValidationError):
        DataConfig(train_data_path="a.jsonl", hub_dataset="org/ds")
    assert DataConfig(hub_dataset="org/ds").hub_train_split == "train"


def test_validation_source_follows_the_training_source():
    assert not data_sources.has_validation_source(DataConfig(hub_dataset="org/ds"))
    assert data_sources.has_validation_source(DataConfig(hub_dataset="org/ds", hub_val_split="test"))
    assert data_sources.has_validation_source(DataConfig(train_data_path="a", val_table="c.s.t"))
    assert not data_sources.has_validation_source(DataConfig(train_data_path="a"))


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def test_files_load_by_extension(tmp_path):
    path = _jsonl(tmp_path / "train.jsonl", [{"text": "a"}, {"text": "b"}])
    ds = data_sources.load_split(DataConfig(train_data_path=path), "train")
    assert ds["text"] == ["a", "b"]


def test_a_directory_loads_every_file_of_one_format(tmp_path):
    _jsonl(tmp_path / "part-0.jsonl", [{"text": "a"}])
    _jsonl(tmp_path / "part-1.jsonl", [{"text": "b"}])
    ds = data_sources.load_dataset_from_path(str(tmp_path))
    assert sorted(ds["text"]) == ["a", "b"]


def test_a_missing_path_is_not_sent_to_the_hub(tmp_path, monkeypatch):
    # The old fallback, load_dataset(path), turned a typo into a Hub lookup.
    monkeypatch.setattr(data_sources, "load_dataset", lambda *a, **k: pytest.fail("Hub lookup"))
    with pytest.raises(FileNotFoundError, match="hub_dataset"):
        data_sources.load_dataset_from_path(str(tmp_path / "nope.jsonl"))


def test_unsupported_files_and_empty_directories_are_named(tmp_path):
    (tmp_path / "data.txt").write_text("x")
    with pytest.raises(ValueError, match="unsupported extension"):
        data_sources.load_dataset_from_path(str(tmp_path / "data.txt"))
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="No .jsonl"):
        data_sources.load_dataset_from_path(str(empty))


def test_split_names_are_checked():
    with pytest.raises(ValueError, match="split"):
        data_sources.load_split(DataConfig(train_data_path="x"), "test")


def test_a_val_split_with_no_source_says_what_to_set():
    with pytest.raises(ValueError, match="val_data_path"):
        data_sources.load_split(DataConfig(train_data_path="x"), "val")


# ---------------------------------------------------------------------------
# Hub and UC tables (stubbed)
# ---------------------------------------------------------------------------

@pytest.fixture
def fake_hub(monkeypatch):
    calls = []

    def load_dataset(name, config_name=None, *, split, revision, token):
        calls.append(dict(name=name, config=config_name, split=split, revision=revision, token=token))
        return Dataset.from_dict({"text": [f"{split}-row"]})

    monkeypatch.setattr(data_sources, "load_dataset", load_dataset)
    return calls


def test_hub_datasets_use_the_configured_splits_and_token(fake_hub, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    cfg = DataConfig(
        hub_dataset="org/ds", hub_dataset_config="en", hub_train_split="train[:90%]",
        hub_val_split="validation", hub_revision="abc123",
    )
    assert data_sources.load_split(cfg, "train")["text"] == ["train[:90%]-row"]
    assert data_sources.load_split(cfg, "val")["text"] == ["validation-row"]
    assert fake_hub[0] == dict(name="org/ds", config="en", split="train[:90%]", revision="abc123", token="hf_x")


def test_hub_dataset_without_val_split_refuses_val(fake_hub):
    with pytest.raises(ValueError, match="hub_val_split"):
        data_sources.load_split(DataConfig(hub_dataset="org/ds"), "val")


def test_gated_hub_datasets_name_the_fix(monkeypatch):
    def gated(*a, **k):
        raise OSError("Dataset 'org/ds' is a gated repo. You must be authenticated to access it.")

    monkeypatch.setattr(data_sources, "load_dataset", gated)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="hub.token_secret"):
        data_sources.load_split(DataConfig(hub_dataset="org/ds"), "train")


def test_every_task_reads_uc_tables(monkeypatch):
    # Only instruction tuning used to: DPO and classification failed on a
    # config the schema accepted.
    reads = []
    monkeypatch.setattr(
        data_sources, "load_dataset_from_table",
        lambda t: reads.append(t) or Dataset.from_dict({"text": ["x"], "label": ["pos"]}),
    )
    cfg = DataConfig(train_table="main.ml.train")
    ds = load_classification_dataset(cfg, "train")
    assert reads == ["main.ml.train"] and ds.column_names == ["text", "label"]


# ---------------------------------------------------------------------------
# Classification labels: one mapping for all splits
# ---------------------------------------------------------------------------

def test_string_labels_map_the_same_way_in_every_split():
    train = Dataset.from_dict({"text": ["a", "b", "c"], "label": ["pos", "neg", "pos"]})
    val = Dataset.from_dict({"text": ["d"], "label": ["pos"]})  # no "neg"

    names = resolve_label_names(train)
    assert names == ["neg", "pos"]
    # Mapping val on its own used to make "pos" id 0.
    assert encode_labels(val, names, 2, "val")["label"] == [1]
    assert encode_labels(train, names, 2, "train")["label"] == [1, 0, 1]


def test_configured_label_names_set_the_order():
    train = Dataset.from_dict({"text": ["a", "b"], "label": ["neg", "pos"]})
    names = resolve_label_names(train, ["pos", "neg"])
    assert encode_labels(train, names, 2, "train")["label"] == [1, 0]


def test_hub_class_labels_supply_the_names():
    features = Features({"text": Value("string"), "label": ClassLabel(names=["neg", "neu", "pos"])})
    train = Dataset.from_dict({"text": ["a"], "label": [2]}, features=features)
    assert resolve_label_names(train) == ["neg", "neu", "pos"]


def test_a_label_unseen_in_training_is_an_error():
    names = ["neg", "pos"]
    val = Dataset.from_dict({"text": ["x"], "label": ["neutral"]})
    with pytest.raises(ValueError, match="neutral"):
        encode_labels(val, names, 2, "val")


def test_integer_labels_outside_num_labels_are_an_error():
    ds = Dataset.from_dict({"text": ["a", "b"], "label": [0, 3]})
    assert resolve_label_names(ds) is None
    with pytest.raises(ValueError, match="num_labels"):
        encode_labels(ds, None, 2, "train")
