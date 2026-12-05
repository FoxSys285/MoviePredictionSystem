"""Start experiment workers and read progress, incremental logs, and results."""

import json
import re
from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from movie_rating.api.accounts import check_origin
from movie_rating.experiments import SPLIT_STRATEGY, SVD_RESULT_METHOD_NAMES
from movie_rating.experiments.jobs import ExperimentJobs, read_events


class StartExperiment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    variant: Literal["baseline", "improved"]
    algorithms: list[Literal["linear", "xgboost", "svd", "ncf"]] = Field(min_length=1, max_length=4)
    max_users: int = Field(1000, ge=10, le=5000)
    sample_size: Literal["250k", "all"] | None = None
    seed: int = Field(42, ge=0, le=2**32 - 1)
    refit_85: bool = False
    device: Literal["auto", "cpu", "cuda"] = "auto"
    improvement_method: Literal["svd_aupd", "svd_genre_tags"] | None = None

    @field_validator("algorithms")
    @classmethod
    def unique_algorithms(cls, values):
        if len(values) != len(set(values)):
            raise ValueError("Mỗi thuật toán chỉ được chọn một lần.")
        return values

    @field_validator("algorithms")
    @classmethod
    def improved_supports_svd_only(cls, values, info):
        if info.data.get("variant") == "improved" and set(values) != {"svd"}:
            raise ValueError("Lượt cải tiến chỉ hỗ trợ thuật toán SVD.")
        return values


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
    def comparison_history(sample_size: Literal["250k", "25m", "all"] = Query("250k")):
        options = []
        baselines = {}
        algorithm_baselines_by_group = {}
        comparison_scope = None
        selected_group = None
        run_count = 0

        def group_for(variant, scope, job):
            protocol = variant.get("protocol") or {}
            strategy = (scope.get("split_strategy") or job.get("split_strategy")
                        or protocol.get("split_strategy", SPLIT_STRATEGY))
            if strategy != SPLIT_STRATEGY:
                return None
            return (
                scope.get("sample_sha256") or job["id"],
                scope.get("test_sha256") or job["id"],
                bool(job.get("refit_85", protocol.get("refit_train_validation", False))),
                (variant.get("devices") or {}).get("svd", job.get("device", "auto")),
            )

        def saved_scores(variant, model, scope):
            validation = (variant.get("validation") or {}).get(model)
            test = (variant.get("test") or {}).get(model)
            if validation and test:
                scores = {
                    "validation": validation, "test": test,
                    "included_ratings": scope.get("included_ratings"),
                }
                train_rmse = (variant.get("train_rmse") or {}).get(model)
                if train_rmse is not None:
                    scores["train_rmse"] = train_rmse
                curve = (variant.get("learning_curves") or {}).get(model)
                if curve:
                    scores["learning_curve"] = curve
                best_iteration = (variant.get("best_iterations") or {}).get(model)
                if best_iteration is not None:
                    scores["best_iterations"] = best_iteration
                cv = (variant.get("cv") or {}).get(model)
                if cv:
                    scores["cv"] = cv
                return scores
            return None

        for job in jobs.list_jobs(limit=None):
            if job.get("status") != "completed":
                continue
            result_path = root / job["id"] / "result.json"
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
                and scope.get("included_ratings") == scope.get("source_ratings")
            )
            run_sample_size = "250k" if is_250k else "25m" if is_25m else "legacy"
            if sample_size != "all" and sample_size != run_sample_size:
                continue

            variants = result.get("variants") or {}
            baseline = variants.get("baseline") or {}
            baseline_scores = saved_scores(baseline, "svd", scope)
            if baseline_scores and (group := group_for(baseline, scope, job)) is not None:
                algorithm_baselines_by_group[group] = {"svd": baseline_scores}

            improved = variants.get("improved") or {}
            group = group_for(improved, scope, job)
            if group is None or (selected_group is not None and group != selected_group):
                continue
            method_options = (improved.get("improvement_options") or {}).get("svd") or []
            supported_options = [
                option for option in method_options
                if isinstance(option, dict)
                and isinstance(option.get("id"), str)
                and option["id"] in SVD_RESULT_METHOD_NAMES
                and option.get("validation") and option.get("test")
            ]
            if not supported_options:
                continue

            if selected_group is None:
                selected_group = group
                comparison_scope = {
                    "split_strategy": SPLIT_STRATEGY, "refit_85": group[2],
                    "device": group[3],
                    "test_sha256": scope.get("test_sha256"),
                    "test_ratings": scope.get("test_ratings"),
                    "included_ratings": scope.get("included_ratings"),
                }
                for model in ("global_mean", "bias_baseline"):
                    if scores := saved_scores(improved, model, scope):
                        baselines[model] = scores

            run_count += 1
            for option in supported_options:
                item = {
                    "id": f"{job['id']}:{option['id']}",
                    "name": SVD_RESULT_METHOD_NAMES[option["id"]],
                    "validation": option["validation"], "test": option["test"],
                    "run_id": job["id"], "run_name": job.get("name", job["id"]),
                    "run_sample_size": run_sample_size,
                    "included_ratings": scope.get("included_ratings"),
                    "split_strategy": SPLIT_STRATEGY,
                }
                if option.get("train_rmse") is not None:
                    item["train_rmse"] = option["train_rmse"]
                for key in ("alpha", "factor_curve", "validation_alpha_curve",
                            "validation_selection", "alpha_selection", "search_seconds",
                            "validation_seconds", "refit_seconds", "learning_curve",
                            "best_iterations", "drift", "tag_features", "cv"):
                    if key in option:
                        item[key] = option[key]
                options.append(item)

        return {"run_count": run_count, "options": {"svd": options}, "baselines": baselines,
                "algorithm_baselines": algorithm_baselines_by_group.get(selected_group, {}),
                "comparison_scope": comparison_scope}

    @router.post("/runs", status_code=202)
    def start_run(body: StartExperiment, request: Request):
        check_origin(request)
        try:
            return jobs.start(**body.model_dump())
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        except FileNotFoundError as error:
            raise HTTPException(503, str(error)) from error
        except RuntimeError as error:
            raise HTTPException(409, str(error)) from error
        except OSError as error:
            raise HTTPException(503, "Không khởi động được tiến trình thực nghiệm.") from error

    @router.post("/runs/independent-test", status_code=202)
    def start_run_with_independent_test(
        request: Request,
        algorithms: list[Literal["linear", "xgboost", "svd", "ncf"]] = Form(...),
        max_users: int = Form(1000, ge=10, le=5000),
        sample_size: Literal["250k", "all"] | None = Form(None),
        seed: int = Form(42, ge=0, le=2**32 - 1),
        refit_85: bool = Form(False),
        device: Literal["auto", "cpu", "cuda"] = Form("auto"),
        test_file: UploadFile = File(...),
    ):
        check_origin(request)
        if not algorithms or len(algorithms) > 4 or len(algorithms) != len(set(algorithms)):
            raise HTTPException(422, "Chọn từ một đến bốn thuật toán, không chọn trùng.")
        filename = test_file.filename or ""
        if not filename.lower().endswith(".csv"):
            raise HTTPException(422, "Tải lên file CSV cho Test độc lập.")
        try:
            return jobs.start(
                variant="baseline", algorithms=algorithms, max_users=max_users,
                sample_size=sample_size, seed=seed, refit_85=refit_85,
                device=device,
                external_test_file=test_file.file, external_test_filename=filename,
            )
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        except FileNotFoundError as error:
            raise HTTPException(503, str(error)) from error
        except RuntimeError as error:
            raise HTTPException(409, str(error)) from error
        except OSError as error:
            raise HTTPException(503, "Không thể lưu CSV Test độc lập.") from error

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
