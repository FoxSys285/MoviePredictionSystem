"""Start experiment workers and read progress, incremental logs, and results."""

import json
import re
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator, model_validator

from movie_rating.api.accounts import check_origin
from movie_rating.experiments.jobs import ExperimentJobs, read_events


class StartExperiment(BaseModel):
    variant: Literal["baseline", "improved"]
    algorithms: list[Literal["linear", "xgboost", "svd", "ncf"]] = Field(min_length=1, max_length=4)
    max_users: int = Field(1000, ge=10, le=5000)
    sample_size: Literal["250k", "all"] | None = None
    seed: int = Field(42, ge=0, le=2**32 - 1)
    refit_85: bool = False
    split_strategy: Literal["per_user_temporal", "global_temporal"] = "per_user_temporal"

    @field_validator("algorithms")
    @classmethod
    def unique_algorithms(cls, values):
        if len(values) != len(set(values)):
            raise ValueError("Mỗi thuật toán chỉ được chọn một lần.")
        return values

    @model_validator(mode="after")
    def validate_svd_split(self):
        if (self.variant == "improved" and "svd" in self.algorithms
                and self.split_strategy != "per_user_temporal"):
            raise ValueError(
                "Improved SVD uses the per_user_temporal 70/15/15 split strategy.")
        return self


def experiment_router(settings):
    router = APIRouter(prefix="/api/v1/experiments", tags=["Experiments"])
    root = settings.artifacts_dir / "experiments"
    jobs = ExperimentJobs(settings)

    def folder_for(run_id):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", run_id):
            raise HTTPException(422, "Mã thực nghiệm không hợp lệ.")
        folder = root / run_id
        if not (folder / "job.json").is_file():
            raise HTTPException(404, "Không tìm thấy lượt thực nghiệm.")
        return folder

    @router.get("/runs")
    def list_runs():
        return jobs.list_jobs()

    @router.get("/comparison")
    def comparison_history(
        sample_size: Literal["250k", "25m", "all"] = Query("250k"),
        split_strategy: Literal["per_user_temporal", "global_temporal"] = Query(
            "per_user_temporal"),
    ):
        options = {name: [] for name in ("linear", "xgboost", "svd", "ncf")}
        baselines = None
        comparison_scope = None
        selected_group = None
        included_runs = set()
        all_jobs = jobs.list_jobs(limit=None)
        algorithm_baselines_by_group = {}

        for job in all_jobs:
            if job.get("status") != "completed":
                continue
            folder = root / job["id"]
            result_path = folder / "result.json"
            if not result_path.is_file():
                continue
            try:
                result = json.loads(result_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                continue
            scope = result.get("scope") or job.get("scope") or {}
            requested_size = job.get("sample_size") or scope.get("sample_size")
            is_250k = requested_size == "250k" or scope.get("requested_ratings") == 250_000
            is_25m = requested_size == "all" or (
                requested_size is None
                and scope.get("mode") == "all_users"
                and scope.get("included_ratings") is not None
                and scope.get("source_ratings") is not None
                and scope.get("included_ratings") == scope.get("source_ratings")
            )
            if sample_size == "250k" and not is_250k:
                continue
            if sample_size == "25m" and not is_25m:
                continue
            baseline = (result.get("variants") or {}).get("baseline") or {}
            if not baseline:
                continue
            baseline_protocol = baseline.get("protocol") or {}
            actual_strategy = scope.get("split_strategy") or baseline_protocol.get(
                "split_strategy", "per_user_temporal")
            if actual_strategy != split_strategy:
                continue
            refit_85 = bool(job.get("refit_85", baseline_protocol.get(
                "refit_train_validation", False)))
            sample_fingerprint = scope.get("sample_sha256") or job["id"]
            test_fingerprint = scope.get("test_sha256") or job["id"]
            group = (actual_strategy, sample_fingerprint, test_fingerprint, refit_85)
            validation = baseline.get("validation") or {}
            test = baseline.get("test") or {}
            models = algorithm_baselines_by_group.setdefault(group, {})
            for algorithm in options:
                if validation.get(algorithm) and test.get(algorithm):
                    models[algorithm] = {
                        "validation": validation[algorithm],
                        "test": test[algorithm],
                        "included_ratings": scope.get("included_ratings"),
                    }

        for job in all_jobs:
            if job.get("status") != "completed":
                continue
            folder = root / job["id"]
            result_path = folder / "result.json"
            if not result_path.is_file():
                continue
            try:
                result = json.loads(result_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                continue

            scope = result.get("scope") or job.get("scope") or {}
            requested_size = job.get("sample_size") or scope.get("sample_size")
            is_250k = requested_size == "250k" or scope.get("requested_ratings") == 250_000
            is_25m = requested_size == "all" or (
                requested_size is None
                and scope.get("mode") == "all_users"
                and scope.get("included_ratings") is not None
                and scope.get("source_ratings") is not None
                and scope.get("included_ratings") == scope.get("source_ratings")
            )
            if sample_size == "250k" and not is_250k:
                continue
            if sample_size == "25m" and not is_25m:
                continue

            improved = (result.get("variants") or {}).get("improved") or {}
            if not improved:
                continue
            actual_strategy = scope.get("split_strategy") or (improved.get("protocol") or {}).get(
                "split_strategy", "per_user_temporal")
            if actual_strategy != split_strategy:
                continue
            has_options = any(
                isinstance(option, dict) and option.get("validation") and option.get("test")
                for algorithm in options
                for option in (improved.get("improvement_options") or {}).get(algorithm, [])
            ) or any(
                (improved.get("validation") or {}).get(algorithm)
                and (improved.get("test") or {}).get(algorithm)
                for algorithm in ("xgboost", "ncf")
            )
            if not has_options:
                continue
            refit_85 = bool(job.get("refit_85", (improved.get("protocol") or {}).get(
                "refit_train_validation", False)))
            sample_fingerprint = scope.get("sample_sha256") or job["id"]
            test_fingerprint = scope.get("test_sha256") or job["id"]
            group = (actual_strategy, sample_fingerprint, test_fingerprint, refit_85)
            if selected_group is None:
                selected_group = group
                comparison_scope = {
                    "split_strategy": actual_strategy,
                    "refit_85": refit_85,
                    "test_sha256": scope.get("test_sha256"),
                    "test_ratings": scope.get("test_ratings"),
                    "included_ratings": scope.get("included_ratings"),
                }
            if group != selected_group:
                continue
            if baselines is None:
                validation = improved.get("validation") or {}
                test = improved.get("test") or {}
                baselines = {
                    name: {"validation": validation.get(name), "test": test.get(name),
                           "included_ratings": scope.get("included_ratings")}
                    for name in ("global_mean", "bias_baseline")
                    if validation.get(name) and test.get(name)
                }

            run_has_options = False
            for algorithm in options:
                method_options = (improved.get("improvement_options") or {}).get(algorithm, [])
                for option in method_options:
                    if (not isinstance(option, dict) or not option.get("validation")
                            or not option.get("test")):
                        continue
                    item = {
                        "id": f"{job['id']}:{option.get('id', algorithm)}",
                        "name": option.get("name", algorithm),
                        "validation": option["validation"],
                        "test": option["test"],
                        "run_id": job["id"],
                        "run_name": job.get("name", job["id"]),
                        "run_sample_size": "250k" if is_250k else "25m" if is_25m else "legacy",
                        "included_ratings": scope.get("included_ratings"),
                        "split_strategy": actual_strategy,
                    }
                    for key in ("alpha", "curve", "factor_curve", "depth_curve",
                                "validation_alpha_curve", "validation_selection",
                                "alpha_selection", "search_seconds", "validation_seconds",
                                "refit_seconds"):
                        if key in option:
                            item[key] = option[key]
                    options[algorithm].append(item)
                    run_has_options = True
                if not method_options and algorithm in {"xgboost", "ncf"}:
                    validation = (improved.get("validation") or {}).get(algorithm)
                    test = (improved.get("test") or {}).get(algorithm)
                    if validation and test:
                        options[algorithm].append({
                            "id": f"{job['id']}:{algorithm}",
                            "name": algorithm.upper() if algorithm == "ncf" else "XGBoost",
                            "validation": validation,
                            "test": test,
                            "run_id": job["id"],
                            "run_name": job.get("name", job["id"]),
                            "run_sample_size": "250k" if is_250k else "25m" if is_25m else "legacy",
                            "included_ratings": scope.get("included_ratings"),
                            "split_strategy": actual_strategy,
                        })
                        run_has_options = True
            if run_has_options:
                included_runs.add(job["id"])

        return {"run_count": len(included_runs), "options": options,
                "baselines": baselines or {},
                "algorithm_baselines": algorithm_baselines_by_group.get(selected_group, {}),
                "comparison_scope": comparison_scope}

    @router.post("/runs", status_code=202)
    def start_run(body: StartExperiment, request: Request):
        check_origin(request)
        try:
            return jobs.start(**body.model_dump())
        except FileNotFoundError as error:
            raise HTTPException(503, str(error)) from error
        except RuntimeError as error:
            raise HTTPException(409, str(error)) from error
        except OSError as error:
            raise HTTPException(503, "Không khởi động được tiến trình thực nghiệm.") from error

    @router.get("/runs/{run_id}")
    def get_run(run_id: str):
        folder = folder_for(run_id)
        job = jobs.read_job(run_id)
        result = folder / "result.json"
        return {"job": job, "result": json.loads(result.read_text(encoding="utf-8"))
                if job["status"] == "completed" and result.is_file() else None}

    @router.get("/runs/{run_id}/result")
    def download_result(run_id: str):
        folder = folder_for(run_id)
        job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
        if job["status"] != "completed" or not (folder / "result.json").is_file():
            raise HTTPException(409, "Lượt thực nghiệm chưa hoàn tất.")
        return FileResponse(folder / "result.json", media_type="application/json",
                            filename=f"experiment-{run_id}.json")

    @router.get("/runs/{run_id}/logs")
    def logs(run_id: str, cursor: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=200)):
        return read_events(folder_for(run_id), cursor=cursor, limit=limit)

    @router.get("/runs/{run_id}/logs/download")
    def download_logs(run_id: str):
        path = folder_for(run_id) / "events.jsonl"
        if not path.is_file():
            raise HTTPException(404, "Lượt thực nghiệm chưa có log.")
        return FileResponse(path, media_type="application/x-ndjson",
                            filename=f"experiment-{run_id}.jsonl")

    return router
