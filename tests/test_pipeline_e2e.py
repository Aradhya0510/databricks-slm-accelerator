"""The pipeline stages end to end, on CPU, for every task type.

Training was the only stage exercised before AI Runtime testing found that
evaluation could not read its own training output and registration had never
run outside a notebook -- all in code no unit test reached.  DPO and text
classification had no coverage at all.  These run src/pipeline.py's stages for
real, on a Llama small enough to train in seconds, built in code so nothing is
downloaded.  A local sqlite store stands in for MLflow and Unity Catalog.
"""

from __future__ import annotations

import json

import pytest
import yaml

pytest.importorskip("accelerate")
pytest.importorskip("trl")
pytest.importorskip("peft")
torch = pytest.importorskip("torch")
mlflow = pytest.importorskip("mlflow")

pytestmark = pytest.mark.slow

_WORDS = (
    "you are a helpful assistant name primary colour blue red green what is two "
    "plus four great awful film movie loved hated it this was good bad answer"
).split()


@pytest.fixture
def tiny_model_dir(tmp_path):
    """A one-layer Llama and a word-level tokenizer with a chat template."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    tok = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator(
        [" ".join(_WORDS)] * 2,
        trainers.WordLevelTrainer(special_tokens=[
            "<unk>", "<s>", "</s>", "<pad>", "<|user|>", "<|assistant|>", "<|system|>",
        ]),
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="<unk>", bos_token="<s>",
        eos_token="</s>", pad_token="<pad>",
    )
    tokenizer.chat_template = (
        "{% for m in messages %}<|{{ m['role'] }}|> {{ m['content'] }} </s> {% endfor %}"
        "{% if add_generation_prompt %}<|assistant|> {% endif %}"
    )

    path = tmp_path / "tiny-llama"
    tokenizer.save_pretrained(path)
    LlamaForCausalLM(LlamaConfig(
        vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        max_position_embeddings=128, pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id,
    )).save_pretrained(path)
    return path


@pytest.fixture
def tracking(tmp_path, monkeypatch):
    db = f"sqlite:///{tmp_path}/mlflow.db"
    mlflow.set_tracking_uri(db)
    mlflow.set_registry_uri(db)
    monkeypatch.delenv("MLFLOW_RUN_ID", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    from src.serving import registration

    monkeypatch.setattr(registration, "_set_uc_registry", lambda: None)


def _write_config(tmp_path, model_dir, task_type, data_path, data_format, **model):
    config = {
        "model": {
            "model_name": str(model_dir), "task_type": task_type, "quantization": "none",
            "use_peft": True, "lora_r": 4, "lora_alpha": 8,
            "lora_target_modules": ["q_proj", "v_proj"], "max_new_tokens": 4, **model,
        },
        "data": {
            "train_data_path": str(data_path), "data_format": data_format,
            "max_seq_length": 64, "batch_size": 4, "num_workers": 0,
            "val_split_ratio": 0.25,
        },
        "training": {
            "max_epochs": 1, "gradient_accumulation_steps": 1,
            "gradient_checkpointing": False, "checkpoint_dir": str(tmp_path / "ckpt"),
            "precision": "fp32", "early_stopping_patience": 0,
        },
        "mlflow": {"experiment_name": f"e2e-{task_type}", "run_name": f"e2e-{task_type}"},
        "output": {"results_dir": str(tmp_path / "results")},
        "serving": {"registered_model_name": f"tiny_{task_type}"},
    }
    path = tmp_path / f"{task_type}.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def _jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return path


def _register_and_load(config_path, run_id):
    from src import pipeline

    registered = pipeline.register(config_path, run_id)
    client = mlflow.MlflowClient()
    version = client.get_model_version(
        registered["registered_model_name"], registered["model_version"],
    )
    assert version.run_id == run_id, "no lineage to the training run"
    served = mlflow.pyfunc.load_model(
        f"models:/{registered['registered_model_name']}/{version.version}"
    )
    return served


def test_instruction_tuning_through_every_stage(tmp_path, tiny_model_dir, tracking):
    from src import pipeline

    data = _jsonl(tmp_path / "sft.jsonl", [
        {"instruction": "name a primary colour", "input": "", "output": "blue"},
        {"instruction": "what is two plus two", "input": "", "output": "four"},
    ] * 8)
    config = _write_config(tmp_path, tiny_model_dir, "instruction_tuning", data, "alpaca")

    trained = pipeline.train(config)
    run = mlflow.MlflowClient().get_run(trained["run_id"])
    assert "eval_loss" in trained["metrics"]
    assert run.data.tags["model_artifact_format"] == "merged"
    assert run.data.params["completion_only_loss"] == "True"

    evaluated = pipeline.evaluate(config, trained["run_id"], eval_type="all")
    assert evaluated["metrics"]["eval_perplexity"] > 0
    # Recorded on the training run, not lost to stdout.
    run = mlflow.MlflowClient().get_run(trained["run_id"])
    assert "eval_perplexity" in run.data.metrics
    assert evaluated["metrics"]["eval_tokens_per_second"] > 0
    assert evaluated["results"]["generation"]["num_samples"] > 0

    served = _register_and_load(config, trained["run_id"])
    reply = served.predict([{"prompt": "name a primary colour"}])[0]
    assert reply["status"] == "success"
    assert isinstance(reply["response"], str)


def test_dpo_trains_and_logs_a_servable_model(tmp_path, tiny_model_dir, tracking):
    from src import pipeline

    data = _jsonl(tmp_path / "prefs.jsonl", [
        {"prompt": "name a primary colour", "chosen": "blue", "rejected": "awful"},
        {"prompt": "what is two plus two", "chosen": "four", "rejected": "green"},
    ] * 8)
    config = _write_config(tmp_path, tiny_model_dir, "dpo", data, "preference")

    trained = pipeline.train(config)
    assert any(k.startswith("eval_") for k in trained["metrics"])

    served = _register_and_load(config, trained["run_id"])
    assert served.predict([{"prompt": "what is two plus two"}])[0]["status"] == "success"


def test_text_classification_serves_label_names(tmp_path, tiny_model_dir, tracking):
    from src import pipeline

    data = _jsonl(tmp_path / "reviews.jsonl", [
        {"text": "loved this film it was great", "label": 1},
        {"text": "hated this movie it was awful", "label": 0},
    ] * 8)
    config = _write_config(
        tmp_path, tiny_model_dir, "text_classification", data, "csv",
        num_labels=2, label_names=["negative", "positive"],
    )

    trained = pipeline.train(config)
    assert "eval_accuracy" in trained["metrics"]

    # The bundle's evaluate stage runs eval_type="all", which used to send a
    # classifier through perplexity and crash.
    evaluated = pipeline.evaluate(config, trained["run_id"], eval_type="all")
    assert "eval_perplexity" not in evaluated["metrics"]
    assert evaluated["results"]["classification"]["num_samples"] == 4  # 25% of 16 rows
    assert 0.0 <= evaluated["metrics"]["eval_f1_macro"] <= 1.0
    # The same held-out rows the Trainer scored, so the same accuracy.
    assert evaluated["metrics"]["eval_accuracy"] == pytest.approx(trained["metrics"]["eval_accuracy"])
    run = mlflow.MlflowClient().get_run(trained["run_id"])
    assert "eval_f1_macro" in run.data.metrics
    with pytest.raises(ValueError, match="needs a language model"):
        pipeline.evaluate(config, trained["run_id"], eval_type="perplexity")

    served = _register_and_load(config, trained["run_id"])
    reply = served.predict([{"text": "this was a great movie"}])[0]
    assert reply["status"] == "success"
    # Without id2label the wrapper can only say "LABEL_1".
    assert reply["label_name"] in {"negative", "positive"}


# ---------------------------------------------------------------------------
# The bundle's stage sequence, through the job scripts and the run manifest
# ---------------------------------------------------------------------------
#
# AI Runtime tasks receive no arguments and pass no task values, so each stage
# below is run as its job script with only what the bundle gives it, and finds
# its input in the manifest the previous stage left in output.results_dir.

import runpy  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def _run_job(monkeypatch, name, *args):
    monkeypatch.setattr(sys, "argv", [f"{name}.py", *args])
    exits = []
    monkeypatch.setattr(sys, "exit", lambda code=0: exits.append(code))
    runpy.run_path(str(REPO / "jobs" / f"{name}.py"), run_name="__main__")
    assert not [c for c in exits if c], f"jobs/{name}.py exited with {exits}"


@pytest.fixture
def bundle_flow(tmp_path, tiny_model_dir, tracking, monkeypatch):
    """An SFT config whose run is named like the bundle's, and a stubbed endpoint."""
    data = _jsonl(tmp_path / "sft.jsonl", [
        {"instruction": "name a primary colour", "input": "", "output": "blue"},
        {"instruction": "what is two plus two", "input": "", "output": "four"},
    ] * 8)
    config = _write_config(tmp_path, tiny_model_dir, "instruction_tuning", data, "alpaca")
    cfg = yaml.safe_load(config.read_text())
    cfg["mlflow"]["run_name"] = "prod-train"
    config.write_text(yaml.safe_dump(cfg))

    deployed = []
    monkeypatch.setattr(
        "src.serving.deployment.deploy_endpoint",
        lambda **kw: deployed.append(kw) or {"endpoint_name": kw["endpoint_name"], "status": "created"},
    )
    monkeypatch.setattr(
        "src.serving.deployment.wait_for_ready",
        lambda name, **kw: {"endpoint_name": name, "state": "READY", **kw},
    )
    monkeypatch.setenv("SLM_CONFIG_PATH", str(config))
    return {"config": config, "results": tmp_path / "results", "deployed": deployed}


def _manifest(flow):
    from src.utils.manifest import read_run_manifest

    return read_run_manifest(str(flow["results"]))


def test_stages_hand_off_through_the_manifest_alone(bundle_flow, monkeypatch):
    # train: AI Runtime's command script passes only the pipeline config.
    _run_job(monkeypatch, "train")
    manifest = _manifest(bundle_flow)
    assert manifest["run_name"] == "prod-train"
    assert manifest["task_type"] == "instruction_tuning"
    run_id = manifest["run_id"]

    # evaluate and package: no run id, found in the manifest.
    _run_job(monkeypatch, "evaluate", "--eval_type", "perplexity")
    assert "eval_perplexity" in mlflow.MlflowClient().get_run(run_id).data.metrics

    _run_job(monkeypatch, "package")
    manifest = _manifest(bundle_flow)
    assert manifest["serving_model_uri"]
    assert "model_version" not in manifest, "packaging must not register"

    # register_and_deploy: exactly the arguments the bundle passes.
    _run_job(
        monkeypatch, "deploy",
        "--model_name", "prod_slm", "--endpoint_name", "prod-endpoint",
        "--expected_run_name", "prod-train",
    )
    manifest = _manifest(bundle_flow)
    version = mlflow.MlflowClient().get_model_version("prod_slm", manifest["model_version"])
    assert version.run_id == run_id, "no lineage to the training run"
    assert bundle_flow["deployed"][-1]["registered_model_name"] == "prod_slm"
    assert bundle_flow["deployed"][-1]["model_version"] == manifest["model_version"]

    served = mlflow.pyfunc.load_model(f"models:/prod_slm/{manifest['model_version']}")
    assert served.predict([{"prompt": "name a primary colour"}])[0]["status"] == "success"


def test_a_retried_deploy_does_not_register_twice(bundle_flow, monkeypatch):
    _run_job(monkeypatch, "train")
    _run_job(monkeypatch, "package")
    args = ("--model_name", "retry_slm", "--endpoint_name", "ep", "--expected_run_name", "prod-train")

    _run_job(monkeypatch, "deploy", *args)
    _run_job(monkeypatch, "deploy", *args)

    versions = mlflow.MlflowClient().search_model_versions("name='retry_slm'")
    assert len(versions) == 1
    assert [d["model_version"] for d in bundle_flow["deployed"]] == ["1", "1"]


def test_deploy_refuses_another_targets_manifest(bundle_flow, monkeypatch):
    from src.utils.manifest import ManifestMismatch

    _run_job(monkeypatch, "train")
    _run_job(monkeypatch, "package")
    with pytest.raises(ManifestMismatch, match="prod-train"):
        _run_job(monkeypatch, "deploy", "--model_name", "x", "--endpoint_name", "ep",
                 "--expected_run_name", "dev-train")
    assert bundle_flow["deployed"] == []


def test_a_gpu_stage_in_another_targets_experiment_refuses_the_manifest(bundle_flow, monkeypatch):
    """GPU stages get no arguments; AI Runtime's run for them names their experiment."""
    from src.utils.manifest import ManifestMismatch

    _run_job(monkeypatch, "train")
    mlflow.set_experiment("dev-experiment")
    with mlflow.start_run() as other_target_stage:
        pass
    monkeypatch.setenv("MLFLOW_RUN_ID", other_target_stage.info.run_id)

    with pytest.raises(ManifestMismatch, match="experiment"):
        _run_job(monkeypatch, "package")


def test_deploy_without_packaging_says_what_is_missing(bundle_flow, monkeypatch):
    _run_job(monkeypatch, "train")
    with pytest.raises(RuntimeError, match="package stage"):
        _run_job(monkeypatch, "deploy", "--model_name", "x", "--endpoint_name", "ep")
