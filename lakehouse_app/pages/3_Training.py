"""Training — Launch jobs and monitor training progress."""

import io
from datetime import datetime

import pandas as pd
import streamlit as st
import yaml

from components.theme import (
    inject_theme,
    page_header,
    section_title,
    metric_card,
    status_badge,
    progress_bar,
)
from utils.state_manager import StateManager
from utils.databricks_client import DatabricksJobClient

inject_theme()
StateManager.initialize()

page_header("Training", "Launch fine-tuning jobs and monitor training progress")

# ── Three metric cards at top ──────────────────────────────────────────────────
training_history = StateManager.get("training_history", [])
active_run = StateManager.get_active_training_run()

c1, c2, c3 = st.columns(3)
with c1:
    metric_card("Total Runs", str(len(training_history)))
with c2:
    badge = status_badge("RUNNING") if active_run else status_badge("QUEUED")
    st.markdown(
        f'<div class="ds-metric">'
        f'<div class="ds-metric-label">CURRENT STATUS</div>'
        f'<div style="margin-top:6px;">{badge}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )
with c3:
    last_model = training_history[0].get("model", "—").split("/")[-1] if training_history else "—"
    metric_card("Last Model", last_model)


@st.cache_resource
def _get_client():
    return DatabricksJobClient()


tab_launch, tab_monitor, tab_history = st.tabs(["Launch Job", "Monitor", "History"])

with tab_launch:
    config = StateManager.get_current_config()
    if not config:
        st.warning("No configuration loaded. Go to **Config Setup** first.")
        st.stop()

    section_title("Job Configuration")
    model_name = config.get("model", {}).get("model_name", "N/A")
    task = config.get("model", {}).get("task_type", "N/A")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**Model:** `{model_name}`")
        st.markdown(f"**Task:** {task.replace('_', ' ').title()}")
    with c2:
        quant = config.get("model", {}).get("quantization", "none")
        lora_r = config.get("model", {}).get("lora_r", "N/A")
        st.markdown(f"**Quantization:** {quant}")
        st.markdown(f"**LoRA Rank:** {lora_r}")

    section_title("Launch")
    mode = st.radio(
        "What to run",
        ["Train this config on AI Runtime", "Run a deployed pipeline"],
        horizontal=True,
        help=(
            "Training a config creates a one-off AI Runtime job for the config "
            "above. A deployed pipeline runs train → evaluate → package → "
            "register & deploy for one bundle target, on the config chosen in "
            "the bundle's jobs/air/pipeline.env."
        ),
    )

    def _record_launch(run_id, job_id, job_name):
        StateManager.set_active_training_run(run_id)
        StateManager.add_training_run(
            {
                "run_id": run_id,
                "job_id": job_id,
                "job_name": job_name,
                "model": model_name,
                "task": task,
                "status": "RUNNING",
                "timestamp": datetime.now().isoformat(),
            }
        )

    if mode == "Run a deployed pipeline":
        st.caption(
            "AI Runtime tasks cannot take job parameters, so a pipeline run trains "
            "the config its bundle was deployed with. To train the config above, "
            "choose **Train this config on AI Runtime**."
        )
        try:
            pipeline_jobs = _get_client().list_pipeline_jobs()
        except Exception as e:
            pipeline_jobs = []
            st.error(f"Could not list pipeline jobs: {e}")

        if not pipeline_jobs:
            st.warning(
                "No deployed pipeline job found. Deploy the bundle first: "
                "`databricks bundle deploy --target dev`."
            )
            st.stop()

        job_labels = {f"{j['name']} ({j['job_id']})": j for j in pipeline_jobs}
        selected_job = job_labels[st.selectbox("Pipeline job", options=list(job_labels))]

        if st.button("Run Pipeline", type="primary", use_container_width=True):
            with st.status("Starting pipeline run...", expanded=True) as status:
                try:
                    run_id = _get_client().run_pipeline(selected_job["job_id"])
                    _record_launch(run_id, selected_job["job_id"], selected_job["name"])
                    status.update(label="Pipeline started", state="complete")
                    st.success(f"Run ID: `{run_id}`")
                except Exception as e:
                    status.update(label="Launch failed", state="error")
                    st.error(f"Launch failed: {e}")

    else:
        c1, c2 = st.columns(2)
        with c1:
            job_name = st.text_input(
                "Job Name",
                value=f"slm_{task}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            )
        with c2:
            project_path = st.text_input(
                "Project Path",
                value="/Workspace/Users/<username>/databricks-slm-accelerator",
                help="Workspace path containing jobs/, src/ and requirements_runtime.txt",
            )

        # The node reads the config from a UC Volume; by default it goes in
        # the results Volume, which the run manifest already requires.
        results_dir = config.get("output", {}).get("results_dir", "")
        default_cfg_dir = f"{results_dir.rstrip('/')}/configs" if results_dir.startswith("/Volumes/") else ""
        config_dir = st.text_input(
            "Config Volume folder",
            value=default_cfg_dir,
            help="A /Volumes folder the training node can read the config from.",
        )

        # Accelerator -> GPUs per node. Only the 8-GPU nodes scale out to several nodes.
        accelerators = {"GPU_1xA10": 1, "GPU_1xH100": 1, "GPU_8xH100": 8, "GPU_8xB300": 8}
        c1, c2 = st.columns(2)
        with c1:
            accelerator_type = st.selectbox(
                "Accelerator", list(accelerators),
                help="Serverless GPUs. 8xH100 / 8xB300 train one process per GPU.",
            )
        with c2:
            num_nodes = st.number_input(
                "Nodes", 1, 8, 1,
                disabled=accelerators[accelerator_type] == 1,
                help="Multi-node training is available on the 8-GPU accelerators.",
            )
        if accelerators[accelerator_type] == 1:
            num_nodes = 1
        accelerator_count = accelerators[accelerator_type] * int(num_nodes)

        if st.button("Launch Training Job", type="primary", use_container_width=True):
            if "<username>" in project_path:
                st.error("Update the project path with your actual username.")
            elif not config_dir.startswith("/Volumes/"):
                st.error("Set a /Volumes folder for the config: the training node reads it from there.")
            else:
                with st.status("Creating job and uploading config...", expanded=True) as status:
                    try:
                        client = _get_client()
                        remote_cfg = f"{config_dir.rstrip('/')}/{job_name}.yaml"
                        cfg_bytes = yaml.safe_dump(config, sort_keys=False).encode()
                        client.workspace_client.files.upload(remote_cfg, io.BytesIO(cfg_bytes), overwrite=True)

                        job_id = client.create_training_job(
                            job_name=job_name,
                            config_path=remote_cfg,
                            project_path=project_path,
                            experiment_name=config.get("mlflow", {}).get(
                                "experiment_name", "slm-accelerator",
                            ),
                            accelerator_type=accelerator_type,
                            accelerator_count=accelerator_count,
                        )
                        run_id = client.run_job(job_id)
                        _record_launch(run_id, job_id, job_name)
                        status.update(label="Job launched", state="complete")
                        st.success(f"Run ID: `{run_id}` — config at `{remote_cfg}`")
                    except Exception as e:
                        status.update(label="Launch failed", state="error")
                        st.error(f"Launch failed: {e}")


with tab_monitor:
    section_title("Active Run")
    active_run = StateManager.get_active_training_run()
    if not active_run:
        st.info("No active training run. Launch a job first.")
    else:
        st.markdown(f"**Run ID:** `{active_run}`")
        if st.button("Refresh Status"):
            try:
                client = _get_client()
                job_status = client.get_job_status(active_run)
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.markdown(
                        f"**State:** {status_badge(job_status['life_cycle_state'])}",
                        unsafe_allow_html=True,
                    )
                with c2:
                    st.markdown(f"**Result:** {job_status['result_state']}")
                with c3:
                    if job_status.get("duration_seconds"):
                        st.markdown(
                            f"**Duration:** {job_status['duration_seconds']:.0f}s"
                        )
                if job_status.get("run_page_url"):
                    st.markdown(
                        f"[View in Databricks]({job_status['run_page_url']})"
                    )
                if job_status["life_cycle_state"] in (
                    "TERMINATED",
                    "SKIPPED",
                    "INTERNAL_ERROR",
                ):
                    StateManager.set_active_training_run(None)
            except Exception as e:
                st.error(str(e))

        if st.button("Cancel Run", type="secondary"):
            try:
                client = _get_client()
                if client.cancel_job(active_run):
                    StateManager.set_active_training_run(None)
                    st.success("Run cancelled.")
            except Exception as e:
                st.error(str(e))

    section_title("MLflow Metrics")
    config = StateManager.get_current_config()
    experiment_name = ""
    if config:
        experiment_name = config.get("mlflow", {}).get("experiment_name", "")
    experiment_name = st.text_input("Experiment Name", value=experiment_name)

    metric_key = st.selectbox(
        "Metric", options=["train_loss", "eval_loss", "learning_rate"]
    )
    run_id_for_metrics = st.text_input("MLflow Run ID", value="")

    if st.button("Load Metrics") and run_id_for_metrics:
        try:
            client = _get_client()
            history = client.get_run_metrics_history(run_id_for_metrics, metric_key)
            if history:
                df = pd.DataFrame(history)
                import plotly.express as px

                fig = px.line(df, x="step", y="value", title=f"{metric_key} over steps")
                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(family="Figtree, sans-serif", color="#8A91A8"),
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No metric history found.")
        except Exception as e:
            st.error(str(e))

with tab_history:
    section_title("Training History")
    history = StateManager.get("training_history", [])
    if history:
        for run in history:
            with st.expander(
                f"{run.get('job_name', 'Run')} — {run.get('timestamp', '')}"
            ):
                c1, c2, c3 = st.columns(3)
                c1.markdown(f"**Run ID:** `{run.get('run_id', 'N/A')}`")
                c2.markdown(f"**Model:** {run.get('model', 'N/A')}")
                c3.markdown(f"**Task:** {run.get('task', 'N/A')}")
    else:
        st.info("No training history yet.")
