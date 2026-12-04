"""Notebook progress must reflect persisted worker state and escape log text."""

import json
import tempfile
import unittest
from pathlib import Path

from movie_rating.experiments.colab_monitor import render_progress


class ColabMonitorTests(unittest.TestCase):
    def test_setup_and_failed_stage_are_visible_without_completed_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "colab-queues/batch"
            folder.mkdir(parents=True)
            (folder / "setup.json").write_text(json.dumps({
                "status": "installing", "message": "Installing libraries"}))
            page = render_progress(root, "batch")
            self.assertIn("Đang cài thư viện", page)
            self.assertIn("Installing libraries", page)
            self.assertIn("0/6", page)
            (folder / "queue.json").write_text(json.dumps({
                "status": "completed_with_errors", "stages": [
                    {"variant": "baseline", "algorithm": "linear", "status": "failed"}]}))
            page = render_progress(root, "batch")
            self.assertIn("Có lượt lỗi", page)
            self.assertIn("Lỗi", page)
            self.assertIn("0/1", page)

    def test_current_algorithm_fit_count_and_epoch_log_are_displayed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "colab-queues/batch"
            folder.mkdir(parents=True)
            (folder / "queue.json").write_text(json.dumps({
                "status": "running", "stages": [{"variant": "improved", "algorithm": "svd",
                "improvement_method": "svd_plus_plus_genre", "status": "running",
                "run_id": "worker"}]}))
            worker = root / "experiments/worker"
            worker.mkdir(parents=True)
            (worker / "job.json").write_text(json.dumps({
                "progress": 37, "stage": "search:svd", "message": "fit <script>",
                "search_counts": {"fits_completed": 7, "fits_planned": 40}}))
            (worker / "events.jsonl").write_text(json.dumps({
                "time": "today", "message": "epoch 2/15"}) + "\n")
            page = render_progress(root, "batch")
            for value in ("SVD++ with Genre Embeddings", "Cải tiến", "search:svd", "37%", "fits_completed",
                          "epoch 2/15", "fit &lt;script&gt;"):
                self.assertIn(value, page)
            self.assertNotIn("fit <script>", page)


if __name__ == "__main__":
    unittest.main()
