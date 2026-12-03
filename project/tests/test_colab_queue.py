"""Verify 25M queue ordering, recovery, and Drive-before-shutdown behavior."""

import io
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from movie_rating.experiments import colab_queue as queue


class ColabQueueTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.artifacts = self.root / "artifacts"
        self.calls = []
        self.scope = {"sample_size": "all", "mode": "all_users",
                      "source_ratings": 25_000_095, "sampled_ratings": 25_000_095,
                      "included_ratings": 24_999_000, "test_ratings": 3_700_000,
                      "sample_sha256": "sample", "test_sha256": "test",
                      "split_strategy": "per_user_temporal"}

    def fake_run(self, dataset, artifacts, algorithms, **kwargs):
        self.calls.append((kwargs["variant"], algorithms[0], kwargs))
        rid = kwargs["run_id"]
        folder = artifacts / "experiments" / rid
        (folder / "data").mkdir(parents=True)
        for name in ("train", "validation", "test", "movies"):
            (folder / "data" / f"{name}.parquet").write_bytes(b"fixture")
        queue.persist(folder / "provenance.json", self.scope)
        queue.persist(folder / "job.json", {"id": rid, "status": "completed"})
        metric = {"rmse": 0.9, "mae": 0.7}
        score = {"validation": {algorithms[0]: metric}, "test": {algorithms[0]: metric},
                 "best_parameters": {algorithms[0]: {"seed": kwargs["seed"]}}}
        if kwargs.get("improvement_method"):
            score["improvement_options"] = {algorithms[0]: [{"id": kwargs["improvement_method"]}]}
        queue.persist(folder / "result.json", {"id": rid, "scope": self.scope,
                      "variants": {kwargs["variant"]: score}})
        return rid

    def run_queue(self, fake=None):
        with patch.object(queue, "run_colab", side_effect=fake or self.fake_run), (
            redirect_stdout(io.StringIO())
        ), redirect_stderr(io.StringIO()):
            return queue.run_queue(self.root / "dataset", self.artifacts, "full-25m", seed=42)

    def test_baselines_precede_all_improvements_and_reuse_exact_splits(self):
        state = self.run_queue()
        self.assertEqual([(v, a, k.get("improvement_method")) for v, a, k in self.calls],
                         list(queue.PLAN))
        self.assertEqual(state["status"], "completed")
        canonical = state["stages"][0]["run_id"]
        for index, (_, _, kwargs) in enumerate(self.calls):
            self.assertEqual(kwargs["sample_size"], "all")
            self.assertTrue(kwargs["refit_85"])
            self.assertEqual(kwargs["prepared_from"], None if index == 0 else canonical)
        self.assertTrue(all(Path(s["bundle"]).is_file() for s in state["stages"]))
        folder = self.artifacts / "colab-queues/full-25m"
        baseline = queue.read_json(folder / "baseline-results.json")
        self.assertEqual(baseline["status"], "completed")
        self.assertEqual([s["algorithm"] for s in baseline["stages"]], list(queue.ALGORITHM_IDS))
        import csv
        with (folder / "metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 12)
        self.assertEqual({row["split"] for row in rows}, {"validation", "test"})
        self.assertFalse(state["auto_shutdown"])

    def test_resume_never_retrains_completed_stages(self):
        first = self.run_queue()
        self.calls.clear()
        resumed = self.run_queue()
        self.assertEqual(self.calls, [])
        self.assertEqual([s["run_id"] for s in first["stages"]],
                         [s["run_id"] for s in resumed["stages"]])

    def interrupted_after_three(self):
        def interrupt(dataset, artifacts, algorithms, **kwargs):
            if kwargs["variant"] == "baseline" and algorithms == ["ncf"]:
                raise KeyboardInterrupt("fixture runtime loss")
            return self.fake_run(dataset, artifacts, algorithms, **kwargs)

        with self.assertRaises(KeyboardInterrupt):
            self.run_queue(interrupt)
        self.calls.clear()

    def test_resume_only_runs_exactly_three_remaining_stages(self):
        self.interrupted_after_three()
        with patch.object(queue, "run_colab", side_effect=self.fake_run), (
            redirect_stdout(io.StringIO())
        ):
            state = queue.run_queue(self.root / "dataset", self.artifacts, "full-25m",
                                    resume_only=True)
        self.assertEqual([(v, a, k.get("improvement_method")) for v, a, k in self.calls],
                         list(queue.PLAN)[3:])
        self.assertEqual(state["status"], "completed")

    def test_resume_only_refuses_missing_queue_without_starting_anything(self):
        with patch.object(queue, "run_colab") as run:
            with self.assertRaises(FileNotFoundError):
                queue.run_queue(self.root / "dataset", self.artifacts, "full-25m",
                                resume_only=True)
        run.assert_not_called()
        self.assertFalse(self.artifacts.exists())

    def test_resume_only_validates_all_saved_results_before_training(self):
        self.interrupted_after_three()
        path = self.artifacts / "colab-queues/full-25m/queue.json"
        original = path.read_bytes()
        state = queue.read_json(path)
        result = self.artifacts / "experiments" / state["stages"][2]["run_id"] / "result.json"
        content = queue.read_json(result)
        content["scope"]["test_sha256"] = "different-test"
        queue.persist(result, content)
        with patch.object(queue, "run_colab") as run:
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                queue.run_queue(self.root / "dataset", self.artifacts, "full-25m",
                                resume_only=True)
        run.assert_not_called()
        self.assertEqual(path.read_bytes(), original)

    def test_resume_only_refuses_incomplete_baseline_and_missing_splits(self):
        self.interrupted_after_three()
        path = self.artifacts / "colab-queues/full-25m/queue.json"
        state = queue.read_json(path)
        state["stages"][1]["status"] = "pending"
        queue.persist(path, state)
        with self.assertRaisesRegex(ValueError, "first three"):
            queue.validate_resume(self.artifacts, "full-25m")
        state["stages"][1]["status"] = "completed"
        queue.persist(path, state)
        (self.artifacts / "experiments" / state["prepared_from"] / "data/test.parquet").unlink()
        with self.assertRaisesRegex(ValueError, "splits are missing"):
            queue.validate_resume(self.artifacts, "full-25m")

    def test_model_failure_preserves_completed_results_and_continues(self):
        def fail_xgboost(dataset, artifacts, algorithms, **kwargs):
            if kwargs["variant"] == "baseline" and algorithms == ["xgboost"]:
                self.calls.append((kwargs["variant"], algorithms[0], kwargs))
                folder = artifacts / "experiments" / kwargs["run_id"]
                folder.mkdir(parents=True)
                queue.persist(folder / "job.json", {"id": kwargs["run_id"], "status": "failed"})
                (folder / "stderr.log").write_text("Out of memory")
                raise RuntimeError("fixture model failure")
            return self.fake_run(dataset, artifacts, algorithms, **kwargs)

        state = self.run_queue(fail_xgboost)
        self.assertEqual(len(self.calls), 6)
        self.assertEqual(state["status"], "completed_with_errors")
        self.assertEqual(state["stages"][0]["status"], "completed")
        self.assertEqual(state["stages"][1]["status"], "failed")
        self.assertTrue(Path(state["stages"][1]["bundle"]).is_file())
        self.calls.clear()
        recovered = self.run_queue()
        self.assertEqual([(v, a) for v, a, _ in self.calls], [("baseline", "xgboost")])
        self.assertEqual(recovered["status"], "completed")

    def test_refuses_250k_as_full_dataset(self):
        self.scope.update(sample_size="250k", sampled_ratings=250_000)
        with self.assertRaisesRegex(RuntimeError, "full-data"):
            self.run_queue()
        state = queue.read_json(self.artifacts / "colab-queues/full-25m/queue.json")
        self.assertEqual(state["status"], "failed")

    def test_baseline_summary_is_persisted_before_first_improved_run(self):
        def check_summary(dataset, artifacts, algorithms, **kwargs):
            if kwargs["variant"] == "improved":
                report = queue.read_json(
                    artifacts / "colab-queues/full-25m/baseline-results.json")
                self.assertEqual(report["status"], "completed")
                self.assertTrue(all(Path(s["bundle"]).is_file() for s in report["stages"]))
            return self.fake_run(dataset, artifacts, algorithms, **kwargs)
        self.run_queue(check_summary)

    def test_shutdown_flushes_drive_before_unassign(self):
        state_path = self.root / "queue.json"
        queue.persist(state_path, {"status": "completed"})
        order = []
        module = types.ModuleType("google.colab")
        module.drive = types.SimpleNamespace(
            flush_and_unmount=lambda **kwargs: order.append("flush"))
        module.runtime = types.SimpleNamespace(unassign=lambda: order.append("unassign"))
        with patch.dict("sys.modules", {"google.colab": module}), patch.object(
            queue.os, "sync", create=True
        ):
            queue.shutdown_runtime(state_path)
        self.assertEqual(order, ["flush", "unassign"])
        self.assertEqual(queue.read_json(self.root / "shutdown.json")["queue_status"], "completed")

    def test_flush_failure_still_requests_user_authorized_shutdown(self):
        state_path = self.root / "queue.json"
        queue.persist(state_path, {"status": "completed_with_errors"})
        order = []

        def flush(**kwargs):
            order.append("flush")
            raise OSError("fixture Drive failure")

        module = types.ModuleType("google.colab")
        module.drive = types.SimpleNamespace(flush_and_unmount=flush)
        module.runtime = types.SimpleNamespace(unassign=lambda: order.append("unassign"))
        with patch.dict("sys.modules", {"google.colab": module}), patch.object(
            queue.os, "sync", create=True
        ):
            queue.shutdown_runtime(state_path)
        self.assertEqual(order, ["flush", "unassign"])


if __name__ == "__main__":
    unittest.main()
