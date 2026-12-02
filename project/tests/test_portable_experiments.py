"""Portable bundles must preserve results/logs and never overwrite local runs."""

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from movie_rating.experiments.portable import bundle_source, export_run, import_run


class PortableExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.root = self.base / "remote"
        self.run_id = "20261201T120000-colab"
        self.folder = self.root / self.run_id
        self.folder.mkdir(parents=True)
        self.job = {"id": self.run_id, "status": "completed", "progress": 100}
        self.result = {"id": self.run_id, "variants": {
            "baseline": {"test": {"linear": {"rmse": 0.8, "mae": 0.6}}}}}
        for name, value in (("job.json", self.job), ("result.json", self.result)):
            (self.folder / name).write_text(json.dumps(value), encoding="utf-8")
        (self.folder / "events.jsonl").write_text('{"message":"Hoàn tất"}\n', encoding="utf-8")
        (self.folder / "stdout.log").write_text("finished\n", encoding="utf-8")
        (self.folder / "data").mkdir()
        (self.folder / "data/train.parquet").write_bytes(b"parquet fixture")
        (self.folder / "scratch").mkdir()
        (self.folder / "scratch/cache.bin").write_bytes(b"do not transfer")
        self.bundle = self.base / "result.zip"
        self.local = self.base / "local"

    def export(self, include_data=True):
        export_run(self.root, self.run_id, self.bundle, include_data)

    def rewrite(self, change):
        with zipfile.ZipFile(self.bundle) as archive:
            files = {name: archive.read(name) for name in archive.namelist()}
        change(files)
        with zipfile.ZipFile(self.bundle, "w") as archive:
            for name, value in files.items():
                archive.writestr(name, value)

    def test_roundtrip_preserves_results_logs_and_data(self):
        self.export()
        target = import_run(self.bundle, self.local)
        self.assertEqual(json.loads((target / "result.json").read_text()), self.result)
        self.assertEqual((target / "events.jsonl").read_bytes(),
                         (self.folder / "events.jsonl").read_bytes())
        self.assertEqual((target / "data/train.parquet").read_bytes(), b"parquet fixture")
        self.assertFalse((target / "scratch").exists())

    def test_lightweight_bundle_keeps_logs_without_data(self):
        self.export(include_data=False)
        target = import_run(self.bundle, self.local)
        self.assertTrue((target / "stdout.log").is_file())
        self.assertFalse((target / "data").exists())

    def test_existing_run_is_not_overwritten(self):
        self.export()
        target = import_run(self.bundle, self.local)
        marker = target / "local.txt"
        marker.write_text("keep")
        with self.assertRaises(FileExistsError):
            import_run(self.bundle, self.local)
        self.assertEqual(marker.read_text(), "keep")

    def test_corrupted_result_leaves_no_imported_run(self):
        self.export()
        self.rewrite(lambda files: files.update({f"{self.run_id}/result.json": b"{}"}))
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            import_run(self.bundle, self.local)
        self.assertEqual(list(self.local.iterdir()), [])

    def test_path_traversal_is_rejected(self):
        self.export()

        def mutate(files):
            manifest = json.loads(files["bundle.json"])
            manifest["files"]["../../escape.log"] = "0" * 64
            files["bundle.json"] = json.dumps(manifest)
            files[f"{self.run_id}/../../escape.log"] = b"escape"

        self.rewrite(mutate)
        with self.assertRaises(ValueError):
            import_run(self.bundle, self.local)
        self.assertFalse((self.base / "escape.log").exists())

    def test_failed_run_can_transfer_diagnostics(self):
        self.job["status"] = "failed"
        (self.folder / "job.json").write_text(json.dumps(self.job), encoding="utf-8")
        (self.folder / "result.json").unlink()
        (self.folder / "stderr.log").write_text("CUDA out of memory\n")
        self.export()
        target = import_run(self.bundle, self.local)
        self.assertEqual((target / "stderr.log").read_text(), "CUDA out of memory\n")

    def test_running_run_cannot_be_exported(self):
        self.job["status"] = "running"
        (self.folder / "job.json").write_text(json.dumps(self.job), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.export()

    def test_duplicate_members_are_rejected(self):
        self.export()
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with zipfile.ZipFile(self.bundle, "a") as archive:
                archive.writestr("bundle.json", "{}")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            import_run(self.bundle, self.local)

    def test_source_bundle_omits_private_and_generated_files(self):
        project = self.base / "project"
        (project / "src/movie_rating").mkdir(parents=True)
        (project / "src/movie_rating/__init__.py").write_text("")
        (project / "pyproject.toml").write_text("[project]\nname='test'")
        (project / ".env").write_text("SECRET=private")
        (project / "artifacts").mkdir()
        (project / "artifacts/private.json").write_text("{}")
        source = bundle_source(self.base / "source.zip", project)
        with zipfile.ZipFile(source) as archive:
            self.assertEqual(set(archive.namelist()), {
                "project/pyproject.toml", "project/src/movie_rating/__init__.py",
                "colab-source.json",
            })


if __name__ == "__main__":
    unittest.main()
