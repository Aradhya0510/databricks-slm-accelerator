# Databricks SLM Accelerator

Fine-tune a **Hugging Face language model** on **Databricks AI Runtime** (serverless GPUs) and come out with a governed Unity Catalog model behind a Model Serving endpoint. One YAML config drives the whole pipeline: train, evaluate, package, register, deploy and monitor. There are no clusters to provision.

You can start from any causal LM on the Hub. Gated models such as Llama, Gemma and Mistral work with a token kept in a Databricks secret. Training data can be a file, a Unity Catalog table or a Hub dataset. The trained model can optionally be pushed back to the Hub.

```yaml
# configs/classification_qwen_hub_config.yaml, abridged: nothing to upload first
model:
  model_name: Qwen/Qwen2.5-0.5B          # any Hub causal LM, or a /Volumes snapshot of one
  task_type: text_classification
  num_labels: 2
data:
  hub_dataset: stanfordnlp/imdb          # or train_data_path / train_table
hub:
  token_secret: hf/token                 # only for gated or private repos
```

## Contents

- [What it covers](#what-it-covers)
- [Quick start](#quick-start)
- [Architecture](#architecture)
- [Working with the Hugging Face Hub](#working-with-the-hugging-face-hub)
- [Tasks and data](#tasks-and-data)
- [Models](#models)
- [Extending](#extending)
- [Running on AI Runtime](#running-on-ai-runtime)
- [Deploying the app](#deploying-the-app)
- [Troubleshooting](#troubleshooting)
- [Project structure](#project-structure)
- [Testing](#testing)

## What it covers

| You bring (Hugging Face) | It runs on (Databricks) | You get |
|---|---|---|
| A Hub model id, or a snapshot of one in a UC Volume | AI Runtime GPUs (A10 → 8×B300), one DDP process per GPU | An MLflow run with metrics, checkpoints and the model |
| A Hub dataset, a JSONL/CSV/Parquet file, or a UC table | Unity Catalog Volumes for data, checkpoints and the run manifest | A registered UC model version with lineage to its run |
| A Hub token, for gated models | A Databricks secret, read once per node | A Model Serving endpoint, plus a monitoring job |
| *(optional)* a Hub repo to publish to | — | The same weights pushed to the Hub, tagged on the run |

| Task | Trainer | Typical use |
|---|---|---|
| `instruction_tuning` | TRL `SFTTrainer` (completion-only loss by default) | Instruction following, chat, domain adaptation |
| `dpo` | TRL `DPOTrainer` | Preference alignment |
| `text_classification` | HF `Trainer` + `AutoModelForSequenceClassification` | Sentiment, intent, routing, moderation |

Each task supports LoRA or QLoRA (4-bit or 8-bit via bitsandbytes) or full fine-tuning.

## Quick start

**Prerequisites:** a workspace with [AI Runtime](https://docs.databricks.com/machine-learning/ai-runtime/) and serverless compute, Model Serving with GPU workloads, Unity Catalog, and Databricks CLI 1.6.0 or newer (for `ai_runtime_task` in bundles).

**Unity Catalog.** The pipeline needs a schema to register the model in and a Volume for checkpoints and the run manifest. The bundle defaults to the `main` catalog or you can create your own:

```sql
CREATE SCHEMA IF NOT EXISTS my_catalog.slm;
CREATE VOLUME IF NOT EXISTS my_catalog.slm.artifacts;
```

The identity that runs the pipeline needs `USE CATALOG` on the catalog, `USE SCHEMA` and `CREATE MODEL` on the schema, `READ VOLUME` and `WRITE VOLUME` on the Volume, and permission to create serving endpoints. Owning the schema covers the Unity Catalog part.

**1. Pick a config.** Start from one in `configs/`:

| Config | Model | Data |
|---|---|---|
| `classification_qwen_hub_config.yaml` | Qwen2.5-0.5B (ungated) | Hub dataset `stanfordnlp/imdb`. Runs with no data upload and no token. |
| `sft_llama3_config.yaml` | Llama 3.2 3B Instruct (gated) | Alpaca JSONL in a Volume |
| `sft_phi3_config.yaml` | Phi-3.5-mini | Alpaca JSONL in a Volume |
| `dpo_phi3_config.yaml` | Phi-3.5-mini | Preference pairs in a Volume |
| `classification_phi3_config.yaml` | Phi-3.5-mini | CSV in a Volume |

Replace the `<catalog>/<schema>/<volume>` placeholders, and set `output.results_dir` to a Volume path, since every stage reads the run manifest from there.

No data yet? The SFT configs can train straight from the Hub. Replace `train_data_path` and `val_data_path` (a config takes exactly one training source) with:

```yaml
data:
  hub_dataset: tatsu-lab/alpaca
  hub_train_split: train[:2000]   # a small slice for a first run; validation is held out from it
```

**2. Choose it in one place.** `jobs/air/pipeline.env` names the config that every stage of the pipeline runs. It ships pointing at `sft_phi3_config.yaml`; change the default to your config:

```bash
SLM_CONFIG_PATH="${SLM_CONFIG_PATH:-configs/sft_phi3_config.yaml}"
```

A bundle run takes some settings from `databricks.yml` rather than from the config:

| Setting | Set by | Default |
|---|---|---|
| Which config runs | `jobs/air/pipeline.env` | `configs/sft_phi3_config.yaml` |
| Data, model, training, Volume paths | the config | — |
| UC model name | `databricks.yml` `catalog`, `schema`, `model_name` (overrides the config's `serving.registered_model_name`) | `main.slm_dev.phi3_sft` |
| Endpoint name | `databricks.yml` `endpoint_name` (overrides the config's `serving.endpoint_name`) | `phi3-sft-endpoint-dev` |
| MLflow experiment | `databricks.yml` `experiment_name` (the config's `mlflow.experiment_name` is not used on AI Runtime) | `slm-accelerator-dev` |
| Training GPU | `databricks.yml` `accelerator_type`, `accelerator_count` | `GPU_1xA10`, 1 |

**3. Check it before spending GPU time.** A dry run validates the workload against the workspace and submits nothing:

```bash
databricks air run -f air/train.yaml --dry-run \
    --override env_variables.SLM_CONFIG_PATH=configs/sft_phi3_config.yaml
databricks bundle validate --target dev
```

**4. Run it**, using whichever of these fits:

```bash
# The whole pipeline as a job: train → evaluate → package → register & deploy.
# Pass the same --var flags to deploy and run.
databricks bundle deploy --target dev \
    --var catalog=my_catalog --var schema=slm \
    --var model_name=phi3_sft --var endpoint_name=phi3-sft-endpoint-dev
databricks bundle run slm_finetuning_pipeline --target dev \
    --var catalog=my_catalog --var schema=slm \
    --var model_name=phi3_sft --var endpoint_name=phi3-sft-endpoint-dev

# Bigger GPUs
databricks bundle deploy --target dev \
    --var accelerator_type=GPU_8xH100 --var accelerator_count=8 \
    --var catalog=my_catalog --var schema=slm

# Just training, from your laptop, with any config
databricks air run -f air/train.yaml --watch \
    --override env_variables.SLM_CONFIG_PATH=configs/dpo_phi3_config.yaml
```

`bundle deploy` creates two jobs: the fine-tuning pipeline and a monitoring job, which starts paused.

To work interactively, open `notebooks/01`–`05`, attach them to AI Runtime with the **AI v6** environment, and run them in order. The Streamlit app in `lakehouse_app/` covers the same lifecycle from a browser; see [Deploying the app](#deploying-the-app).

### Query the endpoint

```bash
databricks serving-endpoints query phi3-sft-endpoint-dev \
    --json '{"dataframe_records": [{"prompt": "Give three tips for staying healthy."}]}'
```

```json
{"predictions": [{"response": "1. Eat a balanced diet: ...", "status": "success"}]}
```

The registered model gets the `champion` alias, and its version links back to the training run in the MLflow experiment.

The endpoint is billed while it's up, even though it scales to zero when idle. Delete it when you're done:

```bash
databricks serving-endpoints delete phi3-sft-endpoint-dev
```

## Architecture

### System overview

```mermaid
flowchart LR
    subgraph IN["Inputs"]
        direction TB
        HFM["Hugging Face model<br/>or its Volume snapshot"]
        HFD["Hub dataset, Volume file<br/>or UC table"]
        SEC["Databricks secret<br/>(Hub token)"]
    end

    subgraph AIR["AI Runtime · serverless GPU"]
        direction LR
        TR["train"] --> EV["evaluate"] --> PK["package"]
    end

    subgraph STATE["Shared state"]
        direction TB
        ML[("MLflow run<br/>metrics · model")]
        VOL[("UC Volume<br/>checkpoints · run manifest")]
    end

    subgraph CPU["Serverless CPU"]
        direction TB
        RD["register_and_deploy"]
        MON["monitor<br/>(scheduled)"]
    end

    REG["Unity Catalog<br/>model version"]
    EP["Model Serving<br/>endpoint"]
    OUT["Hugging Face repo<br/>(optional push)"]

    IN --> TR
    AIR <-.-> STATE
    PK --> RD --> REG --> EP
    EP -. system tables .-> MON
    TR -. push_to_hub .-> OUT
```

The GPU stages run as `ai_runtime_task`s, and everything that does not need a GPU runs on serverless CPU. Every stage logs to the one MLflow run that training created, and the stages hand off through a run manifest in a Volume. Registering a model and waiting up to half an hour for an endpoint never holds a GPU.

### The pipeline and its hand-off

An `ai_runtime_task` takes no arguments and cannot pass task values. Two small files therefore connect the stages. `jobs/air/pipeline.env` chooses the config. A **run manifest** in `output.results_dir` carries each stage's result to the next.

```mermaid
sequenceDiagram
    autonumber
    participant ENV as pipeline.env
    participant T as train (GPU)
    participant E as evaluate (GPU)
    participant P as package (GPU)
    participant R as register_and_deploy (CPU)
    participant M as run_manifest.json
    participant F as MLflow · UC · Serving

    ENV->>T: SLM_CONFIG_PATH
    T->>F: log metrics + model in the AI Runtime run
    T->>M: run_id, run_name, experiment_id, model_uri
    M->>E: which run to evaluate
    E->>F: eval metrics into the same run
    M->>P: model_uri
    P->>F: log serving PyFunc (smoke-tested on GPU)
    P->>M: serving_model_uri
    M->>R: serving_model_uri, run_name
    R->>R: refuse a manifest from another target's run
    R->>F: register UC version, deploy, wait until READY
    R->>M: registered_model_name, model_version
```

Packaging and registration are separate stages because only packaging needs a GPU: it loads the model (a merged QLoRA model stays 4-bit, which needs CUDA), wraps it as a PyFunc and checks that it answers. Registration only calls the registry, and it needs the target's Unity Catalog name, which only a serverless task can be given. A retried `register_and_deploy` reuses the version it already created.

The `dev`, `staging` and `prod` targets each have their own experiment, UC model and endpoint. The stages refuse a manifest written by another target's run: deploy checks the run name, and the GPU stages check the experiment.

### Inside the training stage

```mermaid
flowchart TB
    CFG["YAML config"] --> PC["PipelineConfig<br/>(Pydantic v2, validated)"] --> ENG["TrainingEngine"]
    ENG --> HUB["configure_hub_access<br/>secret → HF_TOKEN"]
    ENG --> TASKS

    subgraph TASKS["TaskRegistry picks one task"]
        direction LR
        SFT["instruction_tuning<br/>TRL SFTTrainer"] ~~~ DPO["dpo<br/>TRL DPOTrainer"] ~~~ CLS["text_classification<br/>HF Trainer"]
    end

    subgraph SHARED["Shared by every task"]
        direction LR
        DS["utils/data_sources.py<br/>file · UC table · Hub dataset"] ~~~ LD["model/loader.py<br/>quantization · dtype · device map"]
        LD --> FAM["model/adapters.py<br/>family from config.json model_type"] --> PEFT["model/peft_utils.py<br/>LoRA targets · all-linear fallback"]
    end

    TASKS --> SHARED --> TRN["trainer.train()<br/>DDP · resume from Volume checkpoint"]
    TRN --> ART["serving/artifacts.py<br/>merged weights or adapter"]
    ART --> MLF[("MLflow run")]
    ART --> MAN["run manifest"]
    ART -. optional .-> PUSH["push to the Hub"]
```

### Multi-GPU

Real DDP needs one process per GPU: a single process that sees several GPUs gets `nn.DataParallel` instead, which is slower and treats the batch size as the total. AI Runtime runs `jobs/train.py` once per node, so the script relaunches itself:

```mermaid
flowchart LR
    A["AI Runtime starts<br/>jobs/train.py on each node"] --> B{"LOCAL_RANK set?"}
    B -- "yes: already a worker" --> W["train on this GPU"]
    B -- no --> C["read Hub token once<br/>(workers inherit it)"]
    C --> D{"GPUs × nodes > 1?"}
    D -- no --> S["train in this process"]
    D -- yes --> T["relaunch under torchrun<br/>standalone, or c10d on<br/>MASTER_ADDR:MASTER_PORT"]
    T --> W
    W --> R0["rank 0 logs into the run<br/>AI Runtime created"]
```

Workers are recognised by `LOCAL_RANK`, because AI Runtime sets `WORLD_SIZE` per node before any launcher runs. In a notebook, `TrainingEngine.train()` fans out with `serverless_gpu`'s `@distributed` instead. `--num_gpus 1` forces a single process.

## Working with the Hugging Face Hub

### Gated and private models

Accept the model's licence on its Hub page, then store a read token as a Databricks secret and grant the job's identity read access:

```bash
databricks secrets create-scope hf
databricks secrets put-secret hf token              # paste the token
databricks secrets put-acl hf <job-principal> READ  # if the job runs as someone else
```

```yaml
hub:
  token_secret: hf/token
```

The secret is read once per node through the Databricks SDK and exported as `HF_TOKEN`, so `transformers`, `datasets` and `huggingface_hub` all use it, and torchrun workers inherit it. A token already set in the environment wins, which keeps local runs working. A gated or missing repo fails with a message that names the fix (set the secret, or accept the licence), not an `OSError` from deep inside `from_pretrained`.

### Hub datasets

```yaml
data:
  hub_dataset: tatsu-lab/alpaca      # org/name
  hub_dataset_config: null           # the dataset's config name, if it has several
  hub_revision: null                 # pin a commit or tag
  hub_train_split: train             # any split expression, e.g. train[:90%]
  hub_val_split: null                # unset: split off val_split_ratio of train
  data_format: alpaca                # column mapping as for files
```

The schema requires exactly one training source: `train_data_path`, `train_table` or `hub_dataset`. Every task reads all three through `src/utils/data_sources.py`. Text classification derives its label mapping once from the training split: the config's `label_names`, else a Hub `ClassLabel`'s names, else the sorted string labels. That one mapping is applied to every split, and the names are written into the model config, so the endpoint returns `"positive"` rather than `LABEL_1`.

### Snapshot a model into a Volume

For production retrains, copy the model into a Volume once and point the config at that copy:

```bash
python jobs/download_model.py \
    --repo_id meta-llama/Llama-3.2-3B-Instruct \
    --target_dir /Volumes/main/slm/models/llama-3.2-3b-instruct \
    --revision <commit> --token_secret hf/token
```

```yaml
model:
  model_name: /Volumes/main/slm/models/llama-3.2-3b-instruct
```

Training then makes no download per run or per node and needs no token, and an upstream push cannot change the weights underneath a retrain. The model family is read from the snapshot's `config.json`, so a path that doesn't mention "llama" still gets Llama's LoRA targets.

### Publish the result

```yaml
hub:
  token_secret: hf/token            # a token with write access
  push_to_hub: my-org/llama3-support
  push_private: true                # the default
```

After training, the logged artifact (merged weights or adapter, whichever `mlflow.artifact_format` chose) is uploaded and the MLflow run is tagged `hub_repo`. Unity Catalog remains the system of record. The Hub copy is for sharing.

## Tasks and data

| Source | Config | Notes |
|---|---|---|
| File or directory | `data.train_data_path` (+ `val_data_path`) | `.jsonl`, `.json`, `.csv`, `.parquet`. A directory must hold one format. |
| Unity Catalog table | `data.train_table` (+ `val_table`) | `catalog.schema.table`, read over Spark Connect (AI Runtime has no local Spark). Keeps lineage. |
| Hugging Face Hub | `data.hub_dataset` (+ splits) | Gated datasets use `hub.token_secret`. |

Without a validation source, `val_split_ratio` of the training data is held out, using the training seed. Evaluation re-creates the same split.

| Format | `data_format` | Record |
|---|---|---|
| Alpaca | `alpaca` | `{"instruction": ..., "input": ..., "output": ...}` |
| ShareGPT | `sharegpt` | `{"conversations": [{"from": "human", "value": ...}, {"from": "gpt", "value": ...}]}` |
| Preference pairs | `preference` | `{"prompt": ..., "chosen": ..., "rejected": ...}` |
| Classification | `csv` | `text,label`, with string or integer labels |

Column names are configurable (`instruction_column`, `text_column`, `label_column`, `prompt_column`, ...), so most Hub datasets work without preprocessing.

**Completion-only loss.** By default instruction tuning masks the prompt (`training.completion_only_loss`), so the loss covers only the response. Set it to `false` to train on the whole sequence.

**Model artifacts.** `mlflow.artifact_format: merged` (the default) folds the adapter into the base weights, so serving is a plain `from_pretrained`. `adapter` saves only the adapter and records the base model id beside it. That is much smaller, but the base model must stay reachable at serving time.

## Models

Any Hugging Face causal LM should work. The model family is detected from the checkpoint's `config.json` `model_type`, falling back to the name. It sets LoRA target modules, padding side and pad-token handling:

| Family | `model_type` | LoRA targets |
|---|---|---|
| Llama 3.x | `llama` | `q,k,v,o,gate,up,down_proj` |
| Mistral / Mixtral | `mistral`, `mixtral` | same |
| Gemma 2 / 3 | `gemma`, `gemma2`, `gemma3` | same |
| Qwen 2.5 / 3 / 3.5 | `qwen2`, `qwen3`, `qwen3_5`, MoE variants | same (Qwen3.5's linear-attention layers are not targeted) |
| Phi-3 / Phi-3.5 / Phi-4 | `phi3` | `qkv_proj, o_proj, gate_up_proj, down_proj` |
| Phi-2 | `phi` | `q,k,v_proj, dense, fc1, fc2` |
| **Anything else** | — | PEFT's `all-linear` |

Each family's targets are tested against transformers' own module names. If a family guess names no module in the loaded model, LoRA falls back to `all-linear`. Modules you set in `model.lora_target_modules` are always used exactly as given.

### Tested combinations

The GPU regression suite runs these on a single A10, from small synthetic datasets in each format:

| Task | Model | Data format |
|---|---|---|
| text_classification | Phi-3.5-mini-instruct | CSV |
| instruction_tuning | Phi-3.5-mini-instruct | Alpaca |
| instruction_tuning | Phi-3.5-mini-instruct | ShareGPT |
| dpo | Phi-3.5-mini-instruct | Preference |
| instruction_tuning | Phi-4-mini-instruct | Alpaca |
| text_classification | Phi-4-mini-instruct | CSV |
| instruction_tuning | Qwen3.5-4B | Alpaca |
| text_classification | Qwen3.5-4B | CSV |

The other families in the table above are expected to work through the same code paths, but they are not in the GPU suite.

## Extending

**A new task.** Create `src/tasks/<name>/__init__.py`, subclass `BaseTask` (implement `load_model_and_tokenizer`, `prepare_datasets` and `create_trainer`, and override `compute_metrics` if the task has its own metrics) and decorate it with `@TaskRegistry.register("<name>")`. Then add the module to `_TASK_MODULES` in `src/engine/engine.py`. Load data with `src.utils.data_sources.load_split` so the task gets files, tables and Hub datasets for free.

**A new model family.** Usually unnecessary, because unknown architectures train with `all-linear` LoRA. To choose the targets or fix padding behaviour, add a `ModelFamilyConfig` to `_FAMILY_CONFIGS` in `src/model/adapters.py` and map its `model_type` in `_MODEL_TYPE_FAMILIES`.

**A one-off model.** Set `model.lora_target_modules` in the config; nothing else is needed.

## Running on AI Runtime

Jobs and notebooks start from the **AI v6** environment (`databricks_ai_v6`), which provides torch, transformers and accelerate. `requirements_runtime.txt` adds trl, peft, bitsandbytes, datasets, sentencepiece and rouge-score on top, as version floors so the environment keeps its CUDA-matched torch, plus a `pyarrow` ceiling. A test keeps that list identical in the bundle and in `air/`.

| `accelerator_type` | GPUs | Training |
|---|---|---|
| `GPU_1xA10` (default) | 1 × A10, 24 GB | One process. Fits the shipped 4-bit QLoRA configs. |
| `GPU_1xH100` | 1 × H100, 80 GB | One process. |
| `GPU_8xH100` | 8 × H100, 80 GB each | One DDP process per GPU. |
| `GPU_8xB300` | 8 × B300, 288 GB each | One DDP process per GPU. Public Preview. |

**Scaling up.** Request more GPUs when you launch; the training config doesn't change. The count is the total across nodes, so asking for more than one node's GPUs runs multi-node, with one process per GPU:

```bash
# databricks air run: 2 nodes × 1 A10
databricks air run -f air/train.yaml \
    --override compute.accelerator_type=GPU_1xA10 --override compute.num_accelerators=2

# Bundle
databricks bundle deploy --target dev --var accelerator_type=GPU_1xA10 --var accelerator_count=2
```

Add `--dry-run` to check that the accelerator type supports multi-node in your workspace. `data.batch_size` is per GPU, so the global batch grows with the GPU count; adjust `training.learning_rate` or `data.batch_size` to keep results comparable. Across A10 nodes the gain depends on the model; heavier steps scale better. `databricks air logs <run-id> --node N` shows one node's logs.

An AI Runtime task runs for at most two days. For longer fine-tunes, set `training.volume_checkpoint_dir` and `training.resume_from_checkpoint: latest`. Checkpoints are copied atomically into the Volume, and a retried task resumes from the newest complete one. Set `training.checkpoint_every_n_steps` to save every N steps instead of every epoch (evaluation follows the same schedule). A multi-node run can't replace a failed node, so a lost node fails the task; the bundle's train task and `air/train.yaml` retry it, and the retry resumes from the Volume. Each attempt logs to its own MLflow run, so a retried job leaves a FAILED run in the experiment next to the one that finished.

## Deploying the app

The Streamlit app in `lakehouse_app/` is not part of the bundle. Deploy it as a Databricks App:

```bash
databricks apps create slm-accelerator-app

databricks sync ./lakehouse_app /Workspace/Users/<you>/apps/slm-accelerator-app

databricks apps deploy slm-accelerator-app \
    --source-code-path /Workspace/Users/<you>/apps/slm-accelerator-app

databricks apps get slm-accelerator-app -o json | jq -r .url
```

The app calls Databricks as its own service principal, not as the signed-in user. Grant that principal access to what the app manages: the pipeline job, the catalog, schema and Volume, the registered models and the serving endpoints. Find it with `databricks apps get slm-accelerator-app -o json | jq -r .service_principal_client_id`.

The app's compute is billed while it runs. Stop it with `databricks apps stop slm-accelerator-app`.

## Troubleshooting

| Symptom | What to do |
|---|---|
| A GPU stage fails with only "An error occurred during execution of task AI Runtime Task" | The real error is in the AI Runtime logs. Find the run with `databricks air list --all-status`, then run `databricks air logs <run-id>`. |
| `register_and_deploy` fails on a catalog or schema that doesn't exist | The model name comes from the bundle variables, not the config. Pass `--var catalog=... --var schema=...` to `bundle deploy` and `bundle run`. |
| Logs warn "You are sending unauthenticated requests to the HF Hub" | Serverless egress IPs are shared, so anonymous downloads can be throttled. Set `hub.token_secret` even for ungated models. |

## Project structure

```
├── src/
│   ├── config/schema.py           # Pydantic v2 config (model, data, hub, training, mlflow, serving, ...)
│   ├── registry.py                # TaskRegistry
│   ├── engine/                    # TrainingEngine, torchrun relaunch, Volume checkpoints
│   ├── model/                     # loader (quantization), peft_utils (LoRA), adapters (families)
│   ├── tasks/                     # instruction_tuning, dpo, text_classification
│   ├── evaluation/engine.py       # Perplexity and generation quality (ROUGE); accuracy/F1 for classifiers
│   ├── serving/                   # Artifacts, PyFunc wrappers, UC registration, deployment
│   ├── monitoring/                # Endpoint health from system tables
│   ├── utils/
│   │   ├── hub.py                 # Hub token from a secret, error hints, snapshot, push
│   │   ├── data_sources.py        # Files, UC tables and Hub datasets for every task
│   │   ├── manifest.py            # The run manifest the stages hand on through
│   │   └── pipeline_env.py        # Reads jobs/air/pipeline.env
│   └── pipeline.py                # One function per job stage
├── jobs/                          # train, evaluate, package, deploy, monitor, download_model
│   └── air/                       # AI Runtime command scripts + pipeline.env
├── air/                           # `databricks air run` workloads
├── configs/                       # Example configs
├── notebooks/                     # 01 data → 05 monitoring
├── lakehouse_app/                 # Streamlit app (Databricks App)
├── databricks.yml                 # Bundle: pipeline + monitoring jobs, dev/staging/prod
├── requirements_runtime.txt       # Added on top of databricks_ai_v6
└── requirements.txt               # The pinned set CI and local development install
```

## Testing

```bash
# The CPU build of torch is enough; the suite needs no GPU.
pip install "torch==$(grep -oP '^torch==\K.*' requirements.txt)" \
    --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt -e ".[dev]"
HF_HUB_OFFLINE=1 pytest
```

The suite is offline and CPU-only by design. Models are built from configs in code, Hub datasets are built in memory, and the Databricks SDK and Hub clients are stubbed. It covers the end-to-end pipeline (train → evaluate → package → register → deploy, against a local MLflow store with Model Serving stubbed), the manifest guards, the bundle definition and the Hub integration.

## License

Apache License 2.0. See [LICENSE](LICENSE).
