"""CPU/CUDA selection must survive API, worker launch, CV, and refit."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from movie_rating.api.experiments import experiment_router
from movie_rating.experiments import run
from movie_rating.experiments.devices import check_device_available, device_parameter_grids
from movie_rating.experiments.jobs import ExperimentJobs, write_json


class ExperimentDeviceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.settings = SimpleNamespace(dataset_dir=root / "dataset", artifacts_dir=root / "artifacts")
        self.settings.dataset_dir.mkdir()
        ratings = pd.DataFrame([
            {"userId": u, "movieId": i, "rating": 0.5 + (i + u) % 10 * 0.5,
             "timestamp": i * 86400 * 10 + u}
            for u in range(1, 4) for i in range(1, 21)
        ])
        ratings.to_csv(self.settings.dataset_dir / "ratings.csv", index=False)
        pd.DataFrame({"movieId": range(1, 21), "genres": ["Action|Drama"] * 20}).to_csv(
            self.settings.dataset_dir / "movies.csv", index=False)

    def test_fixed_device_is_applied_without_changing_candidate_count_or_linear(self):
        original = {"svd": {"factors": [16, 32]}, "linear": {"fit_intercept": [True]},
                    "xgboost": {"max_depth": [4]}, "ncf": {"epochs": [2]}}
        for device in ("auto", "cpu", "cuda"):
            configured = device_parameter_grids(original, device)
            for algorithm in ("svd", "ncf", "xgboost"):
                self.assertEqual(configured[algorithm]["device"], [device])
            self.assertNotIn("device", configured["linear"])
        self.assertNotIn("device", original["svd"])
        with self.assertRaises(ValueError):
            device_parameter_grids(original, "gpu")

    def test_forced_cuda_fails_clearly_and_cpu_never_probes_cuda(self):
        with patch("torch.cuda.is_available", return_value=False) as available:
            check_device_available("cpu", ["svd"])
            check_device_available("auto", ["svd"])
            check_device_available("cuda", ["linear"])
            available.assert_not_called()
            with self.assertRaisesRegex(ValueError, "CUDA"):
                check_device_available("cuda", ["svd"])
        with patch("torch.cuda.is_available", return_value=True), (
            patch("xgboost.build_info", return_value={"USE_CUDA": False})
        ), self.assertRaisesRegex(ValueError, "XGBoost"):
            check_device_available("cuda", ["xgboost"])

    def test_api_forwards_json_and_uploaded_csv_device_and_rejects_invalid_values(self):
        app = FastAPI()
        app.include_router(experiment_router(self.settings))
        with patch.object(ExperimentJobs, "start", return_value={"id": "mock"}) as start:
            client = TestClient(app)
            response = client.post("/api/v1/experiments/runs", json={
                "variant": "improved", "algorithms": ["svd"], "device": "cpu"})
            self.assertEqual(response.status_code, 202)
            self.assertEqual(start.call_args.kwargs["device"], "cpu")
            response = client.post("/api/v1/experiments/runs/independent-test",
                data={"algorithms": "svd", "device": "cuda"},
                files={"test_file": ("test.csv", b"userId,movieId,rating\n1,1,4\n", "text/csv")})
            self.assertEqual(response.status_code, 202)
            self.assertEqual(start.call_args.kwargs["device"], "cuda")
            response = client.post("/api/v1/experiments/runs", json={
                "variant": "improved", "algorithms": ["svd"], "device": "invalid"})
            self.assertEqual(response.status_code, 422)

    def test_job_persists_device_and_does_not_reuse_a_different_backend(self):
        jobs = ExperimentJobs(self.settings)
        process = SimpleNamespace(pid=os.getpid(), poll=lambda: None)
        with patch("movie_rating.experiments.jobs.subprocess.Popen", return_value=process) as launch:
            cpu = jobs.start(variant="improved", algorithms=["svd"], sample_size="250k", device="cpu")
            command = launch.call_args.args[0]
            self.assertEqual(command[command.index("--device") + 1], "cpu")
            self.assertTrue(cpu["name"].endswith("_CPU"))
            self.assertEqual(jobs.start(variant="improved", algorithms=["svd"],
                                       sample_size="250k", device="cpu")["id"], cpu["id"])
            with self.assertRaises(RuntimeError):
                jobs.start(variant="improved", algorithms=["svd"], sample_size="250k", device="cuda")
            cpu["status"] = "completed"
            write_json(jobs.root / cpu["id"] / "job.json", cpu)
            cuda = jobs.start(variant="improved", algorithms=["svd"], sample_size="250k", device="cuda")
            command = launch.call_args.args[0]
            self.assertEqual(command[command.index("--device") + 1], "cuda")
            self.assertEqual(cuda["device"], "cuda")
            self.assertNotEqual(cpu["id"], cuda["id"])

    def _run_worker(self, device):
        grid = {"svd": {"method": ["svd_aupd"], "factors": [2], "epochs": [2]}}
        arguments = ["experiment", "--variant", "improved", "--sample-size", "250k",
                     "--run-id", f"test-{device}", "--device", device, "--refit-85"]
        with patch("sys.argv", arguments), patch.object(run, "load_settings", return_value=self.settings), (
            patch("movie_rating.experiments.config.default_parameter_grids", return_value=grid)
        ), redirect_stdout(io.StringIO()):
            run.main()
        folder = self.settings.artifacts_dir / "experiments" / f"test-{device}"
        job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
        config = json.loads((folder / "configuration.json").read_text(encoding="utf-8"))
        result = json.loads((folder / "result.json").read_text(encoding="utf-8"))["variants"]["improved"]
        self.assertEqual(job["status"], "completed")
        self.assertEqual(job["device"], device)
        self.assertEqual(config["grids"]["improved"]["svd"]["device"], [device])
        self.assertEqual(result["final_parameters"]["svd"]["device"], device)
        self.assertEqual(result["devices"]["svd"], device)

    def test_cpu_worker_applies_device_through_search_validation_and_refit(self):
        self._run_worker("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_worker_applies_device_through_search_validation_and_refit(self):
        self._run_worker("cuda")

    def test_comparison_keeps_cpu_and_cuda_results_in_separate_groups(self):
        jobs = []
        metrics = {"rmse": 0.8, "mae": 0.6}
        scope = {"sample_size": "250k", "sample_sha256": "same-sample", "test_sha256": "same-test"}
        for name, variant, device in (("gpu-improved", "improved", "cuda"),
                                       ("cpu-improved", "improved", "cpu"),
                                       ("cpu-baseline", "baseline", "cpu"),
                                       ("gpu-baseline", "baseline", "cuda")):
            job = {"id": name, "status": "completed", "sample_size": "250k", "device": "auto"}
            jobs.append(job)
            folder = self.settings.artifacts_dir / "experiments" / name
            folder.mkdir(parents=True)
            write_json(folder / "job.json", job)
            scores = {"devices": {"svd": device}, "validation": {"svd": metrics}, "test": {"svd": metrics}}
            if variant == "improved":
                scores["improvement_options"] = {"svd": [{"id": "svd_aupd", "validation": metrics, "test": metrics}]}
            write_json(folder / "result.json", {"scope": scope, "variants": {variant: scores}})
        app = FastAPI()
        app.include_router(experiment_router(self.settings))
        with patch.object(ExperimentJobs, "list_jobs", return_value=jobs):
            result = TestClient(app).get("/api/v1/experiments/comparison").json()
        self.assertEqual(result["comparison_scope"]["device"], "cuda")
        self.assertEqual(len(result["options"]["svd"]), 1)
        self.assertTrue(result["options"]["svd"][0]["id"].startswith("gpu-improved:"))
        self.assertIn("svd", result["algorithm_baselines"])


if __name__ == "__main__":
    unittest.main()
