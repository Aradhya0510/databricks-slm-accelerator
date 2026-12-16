"""EvaluationEngine — perplexity, generation quality, and latency benchmarks.

Redesigned for language models:
- Perplexity (quantitative signal for model quality)
- Generation quality (ROUGE scores + sample outputs for human review)
- Latency benchmarks (tokens/sec, time-to-first-token)
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..config.schema import PipelineConfig


class EvaluationEngine:
    """Standalone evaluation for fine-tuned SLMs."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        # An adapter artifact reloads its base model, and a Hub dataset or
        # tokenizer may be gated.
        from ..utils.hub import configure_hub_access

        configure_hub_access(config.hub)

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------
    def _load_model_and_tokenizer(
        self,
        model_path: Optional[str] = None,
        run_id: Optional[str] = None,
        model_uri: Optional[str] = None,
    ):
        """Load model + tokenizer from local path, MLflow run, or model URI.

        Runs and URIs resolve through the same artifact contract registration
        uses.  Training logs the weights as plain artifacts rather than a
        transformers flavor, so ``mlflow.transformers.load_model`` cannot read
        them — it looks for an ``MLmodel`` file that was never written.
        """
        from ..serving.artifacts import (
            is_adapter_dir,
            load_model_from_dir,
            resolve_model_dir,
        )

        if model_uri is not None or run_id is not None:
            resolved_dir, _ = resolve_model_dir(run_id=run_id, model_uri=model_uri)
            model = load_model_from_dir(
                resolved_dir, task_type=self.config.model.task_type,
            )
            tokenizer = AutoTokenizer.from_pretrained(
                resolved_dir,
                trust_remote_code=self.config.model.trust_remote_code,
            )
            return model, tokenizer

        if model_path is not None:
            if is_adapter_dir(model_path) or self.config.model.task_type == "text_classification":
                # A Trainer checkpoint from a PEFT run is an adapter directory,
                # which AutoModelForCausalLM cannot load on its own; and a
                # classifier needs its sequence-classification head.
                model = load_model_from_dir(
                    model_path, task_type=self.config.model.task_type,
                )
            else:
                model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    trust_remote_code=self.config.model.trust_remote_code,
                    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                    device_map="auto",
                )
            tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=self.config.model.trust_remote_code,
            )
            return model, tokenizer

        from ..model.loader import load_model_and_tokenizer
        return load_model_and_tokenizer(self.config.model)

    # ------------------------------------------------------------------
    # Perplexity
    # ------------------------------------------------------------------
    def evaluate_perplexity(
        self,
        model_path: Optional[str] = None,
        run_id: Optional[str] = None,
        model_uri: Optional[str] = None,
        max_samples: int = 500,
    ) -> Dict[str, float]:
        """Compute perplexity on the validation set."""
        model, tokenizer = self._load_model_and_tokenizer(model_path, run_id, model_uri)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if not hasattr(model, "device") or str(model.device) == "cpu":
            model = model.to(device)
        model.eval()

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        ds = self._eval_dataset()

        if len(ds) > max_samples:
            ds = ds.select(range(max_samples))

        total_loss = 0.0
        total_tokens = 0

        for i in range(len(ds)):
            text = ds[i].get("text", ds[i].get(self.config.data.instruction_column, ""))
            if not text:
                continue

            encodings = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=self.config.data.max_seq_length,
            )
            input_ids = encodings.input_ids.to(device)

            if input_ids.shape[1] < 2:
                continue

            with torch.no_grad():
                outputs = model(input_ids=input_ids, labels=input_ids)

            total_loss += outputs.loss.item() * input_ids.shape[1]
            total_tokens += input_ids.shape[1]

        avg_loss = total_loss / max(total_tokens, 1)
        perplexity = torch.exp(torch.tensor(avg_loss)).item()

        result = {
            "perplexity": perplexity,
            "avg_loss": avg_loss,
            "total_tokens": total_tokens,
            "num_samples": len(ds),
        }
        self._save_results(result, "perplexity.json")
        return result

    # ------------------------------------------------------------------
    # Classification
    # ------------------------------------------------------------------
    def evaluate_classification(
        self,
        model_path: Optional[str] = None,
        run_id: Optional[str] = None,
        model_uri: Optional[str] = None,
        max_samples: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Accuracy and macro precision/recall/F1 on the held-out data.

        The held-out data and the label mapping are recreated exactly as
        training made them, so these numbers match what the Trainer reported.
        """
        from ..tasks.text_classification.formatting import encode_labels
        from ..tasks.text_classification.metrics import classification_metrics

        model, tokenizer = self._load_model_and_tokenizer(model_path, run_id, model_uri)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if not hasattr(model, "device") or str(model.device) == "cpu":
            model = model.to(device)
        model.eval()

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        # A sequence classifier finds each row's last token through the pad id.
        if getattr(model.config, "pad_token_id", None) is None:
            model.config.pad_token_id = tokenizer.pad_token_id

        ds, label_names = self._classification_eval_dataset()
        ds = encode_labels(ds, label_names, self.config.model.num_labels, "val")
        if max_samples is not None and len(ds) > max_samples:
            ds = ds.shuffle(seed=self.config.training.seed).select(range(max_samples))

        texts, labels = ds["text"], np.asarray(ds["label"])
        batch_size = self.config.data.batch_size
        logits = []
        for start in range(0, len(texts), batch_size):
            inputs = tokenizer(
                texts[start:start + batch_size],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.config.data.max_seq_length,
            ).to(device)
            with torch.no_grad():
                logits.append(model(**inputs).logits.float().cpu().numpy())
        logits = np.concatenate(logits)

        present = sorted(set(labels.tolist()))
        if len(present) < 2:
            print(
                f"Warning: the evaluation data holds only label {present}, so these "
                "metrics say nothing about the other classes. Check the validation split."
            )

        result: Dict[str, Any] = classification_metrics(logits, labels)
        result.update({
            "num_samples": int(len(labels)),
            "label_counts": {int(c): int((labels == c).sum()) for c in present},
            "label_names": list(label_names) if label_names else None,
        })
        self._save_results(result, "classification.json")
        return result

    def _classification_eval_dataset(self):
        """The held-out split and label names, recreated as training made them.

        See ``TextClassificationTask.prepare_datasets``: the label mapping is
        decided from the training split after the validation split is held out.
        """
        from ..tasks.text_classification.formatting import (
            load_classification_dataset,
            resolve_label_names,
        )
        from ..utils.data_sources import has_validation_source

        data = self.config.data
        train = load_classification_dataset(data, split="train")
        if has_validation_source(data):
            val = load_classification_dataset(data, split="val")
        elif data.val_split_ratio > 0:
            split = train.train_test_split(
                test_size=data.val_split_ratio, seed=self.config.training.seed,
            )
            train, val = split["train"], split["test"]
        else:
            print("Warning: no held-out data configured; evaluating on training data.")
            val = train
        return val, resolve_label_names(train, self.config.model.label_names)

    # ------------------------------------------------------------------
    # Generation quality
    # ------------------------------------------------------------------
    def evaluate_generation(
        self,
        prompts: Optional[List[str]] = None,
        model_path: Optional[str] = None,
        run_id: Optional[str] = None,
        model_uri: Optional[str] = None,
        max_samples: int = 20,
    ) -> Dict[str, Any]:
        """Generate sample outputs and optionally compute ROUGE scores."""
        model, tokenizer = self._load_model_and_tokenizer(model_path, run_id, model_uri)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if not hasattr(model, "device") or str(model.device) == "cpu":
            model = model.to(device)
        model.eval()

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        if prompts is None:
            prompts = self._extract_prompts_from_data(max_samples)

        generations = []
        for prompt in prompts[:max_samples]:
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True,
                               max_length=self.config.data.max_seq_length // 2)
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=self.config.model.max_new_tokens,
                    temperature=self.config.model.temperature,
                    top_p=self.config.model.top_p,
                    do_sample=self.config.model.temperature > 0,
                    pad_token_id=tokenizer.pad_token_id,
                )

            new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
            response = tokenizer.decode(new_tokens, skip_special_tokens=True)
            generations.append({"prompt": prompt, "response": response})

        result: Dict[str, Any] = {
            "num_samples": len(generations),
            "generations": generations,
        }

        # Compute ROUGE if references are available
        rouge_scores = self._compute_rouge(generations)
        if rouge_scores:
            result["rouge"] = rouge_scores

        self._save_results(result, "generation_quality.json")
        return result

    def _eval_dataset(self):
        """The held-out data, from whichever source the config names.

        With a validation source, that source.  Without one, training split
        validation off the training data with ``val_split_ratio`` and the
        config's seed, so the same split is recreated here.  This used to fall
        back to the head of the *training* data, scoring the model on
        examples it had been trained on.
        """
        from ..utils.data_sources import has_validation_source, load_split

        data = self.config.data
        if has_validation_source(data):
            return load_split(data, "val")

        ds = load_split(data, "train")
        if data.val_split_ratio > 0:
            return ds.train_test_split(
                test_size=data.val_split_ratio, seed=self.config.training.seed,
            )["test"]
        print("Warning: no held-out data configured; evaluating on training data.")
        return ds

    def _extract_prompts_from_data(self, max_samples: int) -> List[str]:
        """Pull prompts from the configured dataset for evaluation."""
        try:
            ds = self._eval_dataset()
        except Exception as exc:  # noqa: BLE001 - generation still gets prompts
            print(f"Warning: could not load evaluation data ({exc}); using built-in prompts.")
            return ["Tell me about machine learning.", "Explain quantum computing."]

        prompts = []
        for i in range(min(len(ds), max_samples)):
            row = ds[i]
            prompt = row.get(self.config.data.instruction_column,
                           row.get("prompt", row.get("text", "")))
            if prompt:
                prompts.append(prompt)
        return prompts

    def _compute_rouge(self, generations: List[Dict]) -> Optional[Dict[str, float]]:
        """Attempt ROUGE scoring if the rouge-score package is available."""
        try:
            from rouge_score import rouge_scorer
        except ImportError:
            return None

        scored = [g for g in generations if g.get("reference")]
        if not scored:
            return None

        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        r1, r2, rl = [], [], []
        for g in scored:
            scores = scorer.score(g["reference"], g["response"])
            r1.append(scores["rouge1"].fmeasure)
            r2.append(scores["rouge2"].fmeasure)
            rl.append(scores["rougeL"].fmeasure)

        return {
            "rouge1": sum(r1) / len(r1),
            "rouge2": sum(r2) / len(r2),
            "rougeL": sum(rl) / len(rl),
            "num_scored": len(scored),
        }

    # ------------------------------------------------------------------
    # Benchmark
    # ------------------------------------------------------------------
    def benchmark(
        self,
        model_path: Optional[str] = None,
        run_id: Optional[str] = None,
        model_uri: Optional[str] = None,
        num_warmup: int = 5,
        num_iterations: int = 50,
        prompt: str = "Explain the concept of transfer learning in deep learning.",
    ) -> Dict[str, Any]:
        """Measure generation throughput and latency."""
        model, tokenizer = self._load_model_and_tokenizer(model_path, run_id, model_uri)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if not hasattr(model, "device") or str(model.device) == "cpu":
            model = model.to(device)
        model.eval()

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True,
                           max_length=self.config.data.max_seq_length // 2)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        max_new = self.config.model.max_new_tokens

        # Warmup
        for _ in range(num_warmup):
            with torch.no_grad():
                model.generate(**inputs, max_new_tokens=max_new,
                               pad_token_id=tokenizer.pad_token_id)

        if device.type == "cuda":
            torch.cuda.synchronize()

        latencies = []
        total_tokens_generated = 0

        for _ in range(num_iterations):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            with torch.no_grad():
                output_ids = model.generate(
                    **inputs, max_new_tokens=max_new,
                    pad_token_id=tokenizer.pad_token_id,
                )

            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            new_tokens = output_ids.shape[1] - inputs["input_ids"].shape[1]
            total_tokens_generated += new_tokens
            latencies.append(t1 - t0)

        latencies_sorted = sorted(latencies)
        total_time = sum(latencies)

        result = {
            "tokens_per_second": total_tokens_generated / total_time if total_time > 0 else 0,
            "total_tokens_generated": total_tokens_generated,
            "total_time_s": total_time,
            "latency_per_generation_ms": {
                "mean": (total_time / len(latencies)) * 1000,
                "p50": latencies_sorted[len(latencies) // 2] * 1000,
                "p95": latencies_sorted[int(len(latencies) * 0.95)] * 1000,
                "p99": latencies_sorted[int(len(latencies) * 0.99)] * 1000,
            },
            "num_iterations": num_iterations,
            "device": str(device),
        }

        if device.type == "cuda":
            result["gpu_memory_mb"] = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

        self._save_results(result, "benchmark.json")
        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _save_results(self, data: dict, filename: str) -> None:
        results_dir = self.config.output.results_dir
        os.makedirs(results_dir, exist_ok=True)
        path = os.path.join(results_dir, filename)
        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=str)
        print(f"Results saved to {path}")
