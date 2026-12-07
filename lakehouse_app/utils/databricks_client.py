"""Databricks Client for Jobs API, MLflow, and Model Serving."""

import io
import os
import shlex
import tarfile
from datetime import datetime
from typing import Any, Dict, List, Optional

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.workspace import ImportFormat
import mlflow
from mlflow.tracking import MlflowClient

# The job the bundle deploys; its name is prefixed with the target, e.g. "[dev]".
PIPELINE_JOB_NAME = "SLM fine-tuning pipeline"


class DatabricksJobClient:
    """Client for Databricks Jobs API, MLflow, and Serving."""

    def __init__(self):
        self.workspace_client = WorkspaceClient()
        self.mlflow_client = MlflowClient()

    def list_pipeline_jobs(self) -> List[Dict[str, Any]]:
        """The fine-tuning pipeline jobs deployed by the bundle, one per target.

        Matched by substring: the API's ``name`` filter is exact, and bundle
        targets prefix the name (development mode adds the user as well).
        """
        return [
            {"job_id": str(job.job_id), "name": job.settings.name}
            for job in self.workspace_client.jobs.list()
            if job.settings and PIPELINE_JOB_NAME in (job.settings.name or "")
        ]

    def run_pipeline(self, job_id: str) -> str:
        """Start a run of a deployed pipeline job.

        It runs the config chosen in the bundle's jobs/air/pipeline.env: the
        GPU stages are ai_runtime_tasks, which job parameters cannot reach.
        To train a different config, use :meth:`create_training_job`.
        """
        run = self.workspace_client.jobs.run_now(job_id=int(job_id))
        return str(run.run_id)

    def create_training_job(
        self,
        job_name: str,
        config_path: str,
        project_path: str,
        experiment_name: str,
        accelerator_type: str = "GPU_1xA10",
        accelerator_count: int = 1,
    ) -> str:
        """Create a one-off AI Runtime job that trains *config_path*.

        An ai_runtime_task runs a script and cannot pass it arguments, so the
        config is baked into a per-job command script next to the project --
        which is how a config built in this app gets trained without editing
        pipeline.env.  Training writes the run manifest, so the bundle's later
        stages, or jobs/package.py and jobs/deploy.py, pick it up from there.

        Args:
            job_name: Name for the job.
            config_path: The config to train, on a UC Volume so the node can read it.
            project_path: Workspace path to the project root.
            experiment_name: The config's mlflow.experiment_name; AI Runtime
                creates the run itself, so it is placed in this experiment.
            accelerator_type: GPU_1xA10, GPU_1xH100, GPU_8xH100 or GPU_8xB300.
            accelerator_count: Total GPUs; a multiple of the per-node count.

        Returns:
            The job id.
        """
        jobs_dir = f"{project_path}/.air_jobs"
        command_path = f"{jobs_dir}/{job_name}.sh"
        script = (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            'cd "$CODE_SOURCE_PATH"\n'
            f"exec python jobs/train.py --config_path {shlex.quote(config_path)}\n"
        )
        ws = self.workspace_client.workspace
        ws.mkdirs(jobs_dir)
        ws.upload(command_path, io.BytesIO(script.encode()), format=ImportFormat.AUTO, overwrite=True)
        code_path = self._package_project(project_path, f"{jobs_dir}/{job_name}.tgz")

        ai_runtime_task: Dict[str, Any] = {
            "code_source_path": code_path,
            "deployments": [{
                "name": "train",
                "command_path": command_path,
                "compute": {
                    "accelerator_type": accelerator_type,
                    "accelerator_count": accelerator_count,
                },
            }],
        }
        ai_runtime_task.update(self._ai_runtime_experiment(experiment_name))

        body: Dict[str, Any] = {
            "name": job_name,
            "max_concurrent_runs": 1,
            "tasks": [{
                "task_key": "train",
                "description": "Fine-tune an SLM on AI Runtime",
                "environment_key": "gpu",
                "ai_runtime_task": ai_runtime_task,
            }],
            "environments": [{
                "environment_key": "gpu",
                "spec": {
                    "base_environment": "databricks_ai_v6",
                    "dependencies": [f"-r {project_path}/requirements_runtime.txt"],
                },
            }],
        }
        # Raw REST rather than SDK dataclasses: the SDK preinstalled in the Apps
        # runtime can predate ai_runtime_task.
        created = self.workspace_client.api_client.do("POST", "/api/2.2/jobs/create", body=body)
        return str(created["job_id"])

    def run_job(self, job_id: str) -> str:
        run = self.workspace_client.jobs.run_now(job_id=int(job_id))
        return str(run.run_id)

    # What a training node needs from the project folder.
    _CODE_ENTRIES = ("src", "jobs", "configs", "requirements_runtime.txt")

    def _package_project(self, project_path: str, tarball_path: str) -> str:
        """Tar the project's code into *tarball_path* and return that path.

        ai_runtime_task's code_source_path must be a tarball -- a folder fails
        with "Tarball not found".  Everything goes under one top-level
        directory because AI Runtime sets $CODE_SOURCE_PATH to the archive's
        first top-level entry, which then is the project root.
        """
        ws = self.workspace_client.workspace
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            for entry in self._CODE_ENTRIES:
                root = f"{project_path}/{entry}"
                try:
                    info = ws.get_status(root)
                except Exception:
                    continue
                objects = [info] if info.object_type.value == "FILE" else ws.list(root, recursive=True)
                for obj in objects:
                    if obj.object_type.value != "FILE" or "__pycache__" in obj.path:
                        continue
                    data = ws.download(obj.path).read()
                    member = tarfile.TarInfo("project" + obj.path[len(project_path):])
                    member.size = len(data)
                    tar.addfile(member, io.BytesIO(data))
        buf.seek(0)
        ws.upload(tarball_path, buf, format=ImportFormat.AUTO, overwrite=True)
        return tarball_path

    @staticmethod
    def _ai_runtime_experiment(experiment_name: str) -> Dict[str, str]:
        """Map an MLflow experiment path onto ai_runtime_task's name + directory.

        ``/Users/me@x.com/slm`` becomes experiment ``slm`` under
        ``/Workspace/Users/me@x.com``, which is the same experiment.
        """
        experiment_name = experiment_name.rstrip("/")
        if not experiment_name.startswith("/"):
            return {"experiment": experiment_name}
        directory, name = experiment_name.rsplit("/", 1)
        if not directory.startswith("/Workspace"):
            directory = f"/Workspace{directory}"
        return {"experiment": name, "mlflow_experiment_directory": directory}

    def get_job_status(self, run_id: str) -> Dict[str, Any]:
        run = self.workspace_client.jobs.get_run(run_id=int(run_id))
        state = run.state
        start_time = datetime.fromtimestamp(run.start_time / 1000) if run.start_time else None
        end_time = datetime.fromtimestamp(run.end_time / 1000) if run.end_time else None
        duration = (end_time - start_time).total_seconds() if start_time and end_time else None

        return {
            "run_id": run_id,
            "life_cycle_state": str(state.life_cycle_state) if state else "UNKNOWN",
            "result_state": str(state.result_state) if state and state.result_state else "UNKNOWN",
            "state_message": state.state_message if state else "",
            "start_time": start_time,
            "end_time": end_time,
            "duration_seconds": duration,
            "run_page_url": run.run_page_url,
        }

    def cancel_job(self, run_id: str) -> bool:
        try:
            self.workspace_client.jobs.cancel_run(run_id=int(run_id))
            return True
        except Exception:
            return False

    def get_mlflow_runs(self, experiment_name: str, max_results: int = 100) -> List[Dict[str, Any]]:
        try:
            experiment = mlflow.get_experiment_by_name(experiment_name)
            if not experiment:
                return []
            runs = self.mlflow_client.search_runs(
                experiment_ids=[experiment.experiment_id],
                max_results=max_results,
                order_by=["start_time DESC"],
            )
            return [
                {
                    "run_id": run.info.run_id,
                    "run_name": run.data.tags.get("mlflow.runName", "unnamed"),
                    "status": run.info.status,
                    "start_time": datetime.fromtimestamp(run.info.start_time / 1000) if run.info.start_time else None,
                    "end_time": datetime.fromtimestamp(run.info.end_time / 1000) if run.info.end_time else None,
                    "metrics": run.data.metrics,
                    "params": run.data.params,
                    "tags": run.data.tags,
                }
                for run in runs
            ]
        except Exception:
            return []

    def get_run_metrics_history(self, run_id: str, metric_key: str) -> List[Dict[str, Any]]:
        try:
            history = self.mlflow_client.get_metric_history(run_id, metric_key)
            return [
                {"step": m.step, "value": m.value, "timestamp": datetime.fromtimestamp(m.timestamp / 1000)}
                for m in history
            ]
        except Exception:
            return []

    def get_registered_models(self, max_results: int = 100) -> List[Dict[str, Any]]:
        try:
            models = self.mlflow_client.search_registered_models(max_results=max_results)
            return [
                {
                    "name": model.name,
                    "creation_timestamp": datetime.fromtimestamp(model.creation_timestamp / 1000) if model.creation_timestamp else None,
                    "latest_versions": [
                        {"version": v.version, "aliases": getattr(v, "aliases", []) or [], "run_id": v.run_id}
                        for v in (model.latest_versions or [])
                    ],
                }
                for model in models
            ]
        except Exception:
            return []

    def create_model_serving_endpoint(
        self, endpoint_name: str, model_name: str, model_version: str,
        workload_size: str = "Small", workload_type: str = "GPU_SMALL",
        scale_to_zero: bool = True,
    ) -> Dict[str, Any]:
        from databricks.sdk.service.serving import (
            EndpointCoreConfigInput, ServedEntityInput, ServingModelWorkloadType,
        )

        try:
            served_entity = ServedEntityInput(
                entity_name=model_name, entity_version=model_version,
                workload_size=workload_size,
                workload_type=ServingModelWorkloadType(workload_type),
                scale_to_zero_enabled=scale_to_zero,
            )
            try:
                self.workspace_client.serving_endpoints.get(endpoint_name)
                self.workspace_client.serving_endpoints.update_config(
                    name=endpoint_name, served_entities=[served_entity],
                )
                status = "updated"
            except Exception:
                config = EndpointCoreConfigInput(name=endpoint_name, served_entities=[served_entity])
                self.workspace_client.serving_endpoints.create(name=endpoint_name, config=config)
                status = "created"
            return {"endpoint_name": endpoint_name, "status": status, "model_name": model_name}
        except Exception as e:
            return {"endpoint_name": endpoint_name, "status": "error", "error": str(e)}

    def get_endpoint_status(self, endpoint_name: str) -> Dict[str, Any]:
        try:
            endpoint = self.workspace_client.serving_endpoints.get(endpoint_name)
            state = endpoint.state
            served_models = []
            if endpoint.config and endpoint.config.served_entities:
                for entity in endpoint.config.served_entities:
                    served_models.append({
                        "entity_name": entity.entity_name,
                        "entity_version": entity.entity_version,
                        "workload_size": getattr(entity, "workload_size", "N/A"),
                        "workload_type": getattr(entity, "workload_type", "N/A"),
                    })
            return {
                "endpoint_name": endpoint_name,
                "ready": str(state.ready).split(".")[-1] if state else "UNKNOWN",
                "served_models": served_models,
            }
        except Exception as e:
            return {"endpoint_name": endpoint_name, "ready": "NOT_FOUND", "error": str(e)}

    def query_endpoint(self, endpoint_name: str, prompt: str) -> Dict[str, Any]:
        try:
            resp = self.workspace_client.serving_endpoints.query(
                name=endpoint_name,
                dataframe_records=[{"prompt": prompt}],
            )
            return {"predictions": resp.predictions if hasattr(resp, "predictions") else resp.as_dict()}
        except Exception as e:
            return {"error": str(e)}
