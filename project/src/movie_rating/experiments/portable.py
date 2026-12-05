"""Run on Colab and transfer experiment results without loading model pickles."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import zipfile
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4
from movie_rating.experiments.devices import DEVICE_CHOICES, validate_device

from movie_rating.experiments import (
    ALGORITHM_IDS,
    SPLIT_STRATEGY,
    SVD_GENRE_TAG_METHOD,
    SVD_METHOD_NAMES,
    resolve_improvement_method,
)

PROJECT = Path(__file__).resolve().parents[3]
RUN_FILES = frozenset({
    "job.json", "result.json", "baseline.json", "improved.json", "configuration.json",
    "provenance.json", "environment.json", "events.jsonl", "stdout.log", "stderr.log",
    "error.log", "data/train.parquet", "data/validation.parquet", "data/test.parquet",
    "data/movies.parquet", "data/tags.parquet", "data/independent_test.parquet",
})


def _read_json(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path.name}")
    return value


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _run_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", value):
        raise ValueError("Invalid experiment run ID")
    return value


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def _new_archive(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(prefix=".movie-export-", dir=output.parent) as temporary:
        staged = Path(temporary) / "bundle.zip"
        with zipfile.ZipFile(staged, "w", zipfile.ZIP_DEFLATED) as archive:
            yield archive
        if output.exists():
            raise FileExistsError(output)
        staged.rename(output)


def _validate_run(folder, run_id):
    job = _read_json(folder / "job.json")
    if job.get("id") != run_id or job.get("status") not in {"completed", "failed"}:
        raise ValueError("Run must have a matching ID and completed/failed status")
    if job["status"] == "completed":
        result = _read_json(folder / "result.json")
        if (result.get("id") != run_id or not isinstance(result.get("variants"), dict)
                or not result["variants"]):
            raise ValueError("Completed run has invalid result.json")


def bundle_source(output, project=PROJECT):
    """Package application source/config only; omit CSVs, credentials and artifacts."""
    project, output = project.resolve(), output.resolve()
    files = [project / "pyproject.toml", *sorted((project / "configs").glob("*.toml"))]
    files += sorted((project / "src/movie_rating").rglob("*.py"))
    files += sorted(project.glob("requirements*.txt"))
    if not all(p.is_file() and not p.is_symlink() for p in files):
        raise ValueError("Source files must be regular files")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=project,
                                         text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    manifest = {"created_at": datetime.now(UTC).isoformat(), "git_commit": commit,
                "files": {f"project/{p.relative_to(project).as_posix()}": _sha256(p)
                          for p in files}}
    with _new_archive(output) as archive:
        for path in files:
            archive.write(path, f"project/{path.relative_to(project).as_posix()}")
        archive.writestr("colab-source.json", json.dumps(manifest, indent=2))
    return output


def export_run(root, run_id, output, include_data=True):
    run_id = _run_id(run_id)
    folder, output = (root / run_id).resolve(), output.resolve()
    if folder.parent != root.resolve() or (root / run_id).is_symlink():
        raise ValueError("Run folder must be inside the experiments directory")
    if output.is_relative_to(folder):
        raise ValueError("Export ZIP must be outside the run folder")
    _validate_run(folder, run_id)
    files = []
    for name in sorted(RUN_FILES):
        path = folder / name
        if not include_data and name.startswith("data/"):
            continue
        if path.exists():
            if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(folder):
                raise ValueError(f"Invalid run file: {name}")
            files.append((name, path))
    manifest = {"format": "movie-rating-experiment", "version": 1, "run_id": run_id,
                "includes_data": include_data,
                "files": {name: _sha256(path) for name, path in files}}
    with _new_archive(output) as archive:
        archive.writestr("bundle.json", json.dumps(manifest, indent=2))
        for name, path in files:
            archive.write(path, f"{run_id}/{name}")
    return output


def import_run(archive_path, root):
    """Verify every member in staging, then publish the complete run without overwrites."""
    with zipfile.ZipFile(archive_path) as archive:
        members = archive.infolist()
        names = [entry.filename for entry in members]
        if len(names) != len(set(names)) or "bundle.json" not in names:
            raise ValueError("Missing manifest or duplicate ZIP members")
        if archive.getinfo("bundle.json").file_size > 1_000_000:
            raise ValueError("Bundle manifest is too large")
        manifest = json.loads(archive.read("bundle.json"))
        if (not isinstance(manifest, dict)
                or manifest.get("format") != "movie-rating-experiment"
                or manifest.get("version") != 1):
            raise ValueError("Unsupported experiment bundle")
        run_id = _run_id(manifest.get("run_id"))
        hashes = manifest.get("files")
        if (not isinstance(hashes, dict) or "job.json" not in hashes
                or not set(hashes).issubset(RUN_FILES)):
            raise ValueError("Invalid bundle file list")
        expected = {"bundle.json", *(f"{run_id}/{name}" for name in hashes)}
        if set(names) != expected:
            raise ValueError("ZIP contents do not match the manifest")
        for entry in members:
            if entry.is_dir() or (entry.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Directories and symlinks are not allowed in the bundle")
        root = root.resolve()
        root.mkdir(parents=True, exist_ok=True)
        target = root / run_id
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Run already exists; nothing overwritten: {run_id}")
        with tempfile.TemporaryDirectory(prefix=".colab-import-", dir=root) as temporary:
            staging = Path(temporary) / run_id
            staging.mkdir()
            for name, expected_hash in hashes.items():
                if not isinstance(expected_hash, str) or not re.fullmatch(r"[a-f0-9]{64}",
                                                                          expected_hash):
                    raise ValueError("Invalid SHA-256 checksum")
                path = staging / name
                path.parent.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256()
                with archive.open(f"{run_id}/{name}") as source, path.open("xb") as dest:
                    while chunk := source.read(1024 * 1024):
                        digest.update(chunk)
                        dest.write(chunk)
                if digest.hexdigest() != expected_hash:
                    raise ValueError(f"Checksum mismatch: {name}")
            _validate_run(staging, run_id)
            staging.rename(target)
    return target


def run_colab(dataset, artifacts, algorithms, variant="both", sample_size="250k", seed=42,
              refit_85=True, *, run_id=None, prepared_from=None, improvement_method=None, device="auto"):
    """Run the existing CLI with persistent logs and local temporary feature buffers."""
    validate_device(device)
    if variant not in {"baseline", "improved", "both"}:
        raise ValueError(f"Unknown experiment variant: {variant}")
    requested = set(algorithms)
    if not requested or len(requested) != len(algorithms) or requested - set(ALGORITHM_IDS):
        raise ValueError("Choose at least one unique supported algorithm.")
    if variant == "improved" and requested != {"svd"}:
        raise ValueError("Improved experiments support SVD only.")
    if variant == "both" and "svd" not in requested:
        raise ValueError("Combined experiments need SVD for the improved variant.")
    improvement_method = resolve_improvement_method(variant, improvement_method)
    algorithms = [algorithm for algorithm in ALGORITHM_IDS if algorithm in requested]
    dataset, artifacts = dataset.resolve(), artifacts.resolve()
    required = ("ratings.csv", "movies.csv")
    if improvement_method == SVD_GENRE_TAG_METHOD:
        required += ("tags.csv",)
    for name in required:
        if not (dataset / name).is_file():
            raise FileNotFoundError(dataset / name)
    run_id = _run_id(run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%S-") + uuid4().hex[:8])
    if prepared_from is not None:
        _run_id(prepared_from)
    folder = artifacts / "experiments" / run_id
    folder.mkdir(parents=True, exist_ok=False)
    model_names = " + ".join(algorithms)
    if improvement_method is not None:
        name = SVD_METHOD_NAMES[improvement_method]
        model_names = name if variant == "improved" else f"{model_names} / {name}"
    job = {
        "id": run_id, "name": f"Colab {variant}: {model_names} ({sample_size})",
        "status": "queued", "stage": "queued", "progress": 0,
        "created_at": datetime.now(UTC).isoformat(), "variant": variant,
        "algorithms": algorithms, "sample_size": sample_size, "seed": seed,
        "refit_85": refit_85, "split_strategy": SPLIT_STRATEGY,
        "device": device,
        "message": "Starting Colab worker",
    }
    if improvement_method is not None:
        job["improvement_method"] = improvement_method
    _write_json(folder / "job.json", job)
    packages = {}
    for name in ("numpy", "pandas", "scikit-learn", "xgboost", "torch", "numba",
                 "scipy", "pyarrow"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    source_manifest = PROJECT.parent / "colab-source.json"
    _write_json(folder / "environment.json", {
        "origin": "colab", "python": sys.version, "platform": platform.platform(),
        "packages": packages,
        "source": _read_json(source_manifest) if source_manifest.is_file() else None,
    })
    command = [sys.executable, "-u", "-m", "movie_rating.experiments.run", "--queued",
               "--run-id", run_id, "--variant", variant, "--sample-size", sample_size,
               "--seed", str(seed), "--device", device, "--algorithms", *algorithms]
    if improvement_method is not None:
        command += ["--improvement-method", improvement_method]
    if refit_85:
        command.append("--refit-85")
    if prepared_from:
        command += ["--prepared-from", prepared_from]
    print(f"RUN_ID={run_id}\nArtifacts: {folder}", flush=True)
    try:
        with tempfile.TemporaryDirectory(prefix="movie-experiment-") as scratch:
            env = {**os.environ, "MOVIE_DATASET_DIR": str(dataset),
                   "MOVIE_ARTIFACTS_DIR": str(artifacts), "MOVIE_SCRATCH_DIR": scratch,
                   "PYTHONIOENCODING": "utf-8"}
            with (folder / "stdout.log").open("w", encoding="utf-8") as out, (
                folder / "stderr.log"
            ).open("w", encoding="utf-8") as err:
                process = subprocess.Popen(command, cwd=PROJECT, env=env,
                                           stdout=subprocess.PIPE, stderr=err,
                                           text=True, encoding="utf-8", bufsize=1)
                try:
                    for line in process.stdout:
                        out.write(line)
                        out.flush()
                        print(line, end="", flush=True)
                    code = process.wait()
                finally:
                    if process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
                    process.stdout.close()
        if code:
            raise RuntimeError(f"Worker exited with code {code}; see {folder / 'stderr.log'}")
    except BaseException as error:
        job = _read_json(folder / "job.json")
        if job["status"] not in {"completed", "failed"}:
            job.update(status="failed", stage="failed", message=str(error) or "Interrupted",
                       completed_at=datetime.now(UTC).isoformat())
            _write_json(folder / "job.json", job)
        raise
    return run_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    source = commands.add_parser("source", help="Build a source ZIP for the Colab notebook")
    source.add_argument("--output", type=Path, required=True)
    export = commands.add_parser("export", help="Export one completed or failed run")
    export.add_argument("run_id")
    export.add_argument("--root", type=Path, default=PROJECT / "artifacts/experiments")
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--without-data", action="store_true")
    imp = commands.add_parser("import", help="Import a bundle without overwriting local runs")
    imp.add_argument("archive", type=Path)
    imp.add_argument("--root", type=Path, default=PROJECT / "artifacts/experiments")
    run = commands.add_parser("run", help="Run with persistent stdout/stderr and environment")
    run.add_argument("--dataset", type=Path, required=True)
    run.add_argument("--artifacts", type=Path, required=True)
    run.add_argument("--algorithms", nargs="+", choices=ALGORITHM_IDS, required=True)
    run.add_argument("--variant", choices=["baseline", "improved", "both"], default="both")
    run.add_argument("--improvement-method", choices=SVD_METHOD_NAMES,
                     help="One method for improved or both (default: svd_aupd)")
    run.add_argument("--sample-size", choices=["250k", "all"], default="250k")
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--no-refit-85", action="store_true")
    run.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    run.add_argument("--run-id")
    run.add_argument("--prepared-from")
    args = parser.parse_args()
    try:
        if args.command == "source":
            print(bundle_source(args.output))
        elif args.command == "export":
            print(export_run(args.root, args.run_id, args.output, not args.without_data))
        elif args.command == "import":
            print(import_run(args.archive, args.root))
        else:
            if args.seed < 0:
                raise ValueError("Seed must be nonnegative.")
            run_colab(args.dataset, args.artifacts, args.algorithms, args.variant, args.sample_size,
                      args.seed, not args.no_refit_85,
                      run_id=args.run_id, prepared_from=args.prepared_from,
                      improvement_method=args.improvement_method, device=args.device)
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
