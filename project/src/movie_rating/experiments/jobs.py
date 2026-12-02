"""Persisted experiment jobs, subprocess launch, and incremental event logs."""

import json
import os
import re
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from threading import Lock
from uuid import uuid4

import psutil

from movie_rating.experiments.data import SPLIT_STRATEGIES

ALGORITHM_IDS = ("linear", "xgboost", "svd", "ncf")
BASELINE_NAMES = {
    "linear": "Linear Regression",
    "xgboost": "XGBoost",
    "svd": "SVD",
    "ncf": "NCF",
}
IMPROVED_NAMES = {
    "linear": "Linear",
    "xgboost": "XGBoost",
    "svd": "SVD",
    "ncf": "NCF",
}


def utc_now():
    return datetime.now(UTC).isoformat()


def valid_run_id(value):
    return bool(re.fullmatch(r"[A-Za-z0-9_-]{1,80}", value))


def experiment_run_name(variant, algorithms, sample_size, split_strategy):
    """Build a readable display name while keeping run IDs safe for filesystem paths."""
    if variant not in {"baseline", "improved"} or sample_size not in {"250k", "all"}:
        return None
    if variant == "improved" and len(algorithms) != 1:
        return None

    sample_name = "25m" if sample_size == "all" else "250k"
    split_name = "Moc" if split_strategy == "global_temporal" else "User"
    vietnam_time = datetime.now(UTC).astimezone(timezone(timedelta(hours=7)))
    timestamp = vietnam_time.strftime("%d%m%y%H%M%S")

    if variant == "baseline":
        model_names = "+".join(BASELINE_NAMES[name] for name in algorithms)
        prefix = model_names
    else:
        # The improved-model view selects one algorithm at a time.
        prefix = f"Improved_{IMPROVED_NAMES[algorithms[0]]}"

    return f"{prefix}_{sample_name}_{split_name}_{timestamp}"


def write_json(path, value):
    """Atomic JSON replacement with distinct temporary files for concurrent jobs."""
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        for attempt in range(24):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                if attempt == 23:
                    raise
                time.sleep(min(0.2, 0.025 * (attempt + 1)))
    finally:
        temporary.unlink(missing_ok=True)


def append_event(folder, stage, message):
    event = {"time": utc_now(), "stage": stage, "message": message}
    with (Path(folder) / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, ensure_ascii=False) + "\n")


def read_events(folder, cursor=0, limit=100):
    """Read complete JSON lines from a byte cursor; never reread the whole log."""
    path = Path(folder) / "events.jsonl"
    if not path.exists():
        return {"entries": [], "next_cursor": 0, "has_more": False, "reset": cursor != 0}
    size = path.stat().st_size
    reset = cursor > size
    entries = []
    with path.open("rb") as stream:
        stream.seek(0 if reset else cursor)
        for _ in range(limit):
            position = stream.tell()
            line = stream.readline(65_536)
            if not line or not line.endswith(b"\n"):
                stream.seek(position)
                break
            try:
                event = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            event["cursor"] = position
            entries.append(event)
        next_cursor = stream.tell()
    return {"entries": entries, "next_cursor": next_cursor,
            "has_more": next_cursor < size, "reset": reset}


class ExperimentJobs:
    def __init__(self, settings):
        self.settings = settings
        self.root = settings.artifacts_dir / "experiments"
        self.lock = Lock()
        self.processes = {}

    def folder(self, run_id):
        if not valid_run_id(run_id):
            raise ValueError("Mã thực nghiệm không hợp lệ.")
        folder = self.root / run_id
        if not (folder / "job.json").is_file():
            raise FileNotFoundError("Không tìm thấy lượt thực nghiệm.")
        return folder

    def read_job(self, run_id):
        folder = self.folder(run_id)
        try:
            job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raise FileNotFoundError("Không đọc được lượt thực nghiệm.")
        legacy_message = str(job.get("message", ""))
        if "experiments moved to Colab" in legacy_message or "Local training stopped" in legacy_message:
            job["message"] = (
                "Tiến trình huấn luyện local đã dừng trước khi hoàn tất."
            )
        process = self.processes.get(run_id)
        if process is not None and process.poll() is not None:
            self.processes.pop(run_id, None)
        pid = job.get("pid")
        marker = folder / "worker.json"
        if not pid and marker.is_file():
            pid = json.loads(marker.read_text(encoding="utf-8")).get("pid")
        if job["status"] in {"queued", "running"} and pid and not psutil.pid_exists(pid):
            job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
            if job["status"] not in {"queued", "running"}:
                return job
            job.update(status="failed", stage="failed", completed_at=utc_now(),
                       updated_at=utc_now(),
                       message="Tiến trình thực nghiệm đã dừng trước khi hoàn tất.")
            append_event(folder, "failed", job["message"])
            write_json(folder / "job.json", job)
        return job

    def list_jobs(self, limit=50):
        if not self.root.exists():
            return []
        folders = []
        for path in self.root.iterdir():
            try:
                if path.is_dir():
                    folders.append(path)
            except OSError:
                continue
        folders = sorted(folders, reverse=True)
        if limit is not None:
            folders = folders[:limit]
        jobs = []
        for folder in folders:
            try:
                if not valid_run_id(folder.name) or not (folder / "job.json").is_file():
                    continue
                jobs.append(self.read_job(folder.name))
            except (OSError, FileNotFoundError, json.JSONDecodeError):
                continue
        return jobs

    def cached_preparation(self, max_users, seed, sample_size=None,
                           split_strategy="per_user_temporal"):
        for job in self.list_jobs():
            folder = self.root / job["id"]
            manifest = folder / "provenance.json"
            if not manifest.is_file():
                continue
            data = json.loads(manifest.read_text(encoding="utf-8"))
            source = Path(data.get("source", "")).resolve()
            requested_scope_matches = (
                data.get("sample_size") == sample_size
                if sample_size is not None
                else data.get("sample_size") is None and data.get("requested_users") == max_users
            )
            if (not requested_scope_matches or data.get("seed") != seed
                    or data.get("split_strategy", "per_user_temporal") != split_strategy
                    or source != self.settings.dataset_dir.resolve()):
                continue
            unchanged = all(
                (self.settings.dataset_dir / name).is_file()
                and (self.settings.dataset_dir / name).stat().st_size == fingerprint["bytes"]
                and (self.settings.dataset_dir / name).stat().st_mtime_ns == fingerprint["mtime_ns"]
                for name, fingerprint in data.get("files", {}).items())
            files = [folder / "data" / f"{name}.parquet"
                     for name in ("train", "validation", "test", "movies")]
            if data.get("files") and unchanged and all(path.is_file() for path in files):
                return job["id"]
        return None

    def start(self, *, variant, algorithms, max_users=1000, sample_size=None, seed=42,
              refit_85=False, split_strategy="per_user_temporal"):
        """Allow one active worker per variant and reuse identical active requests."""
        if (variant not in {"baseline", "improved"} or not algorithms
                or len(algorithms) != len(set(algorithms)) or set(algorithms) - set(ALGORITHM_IDS)):
            raise ValueError("Chọn phiên bản và ít nhất một thuật toán hợp lệ.")
        if split_strategy not in SPLIT_STRATEGIES:
            raise ValueError("Unknown temporal split strategy.")
        if variant == "improved" and "svd" in algorithms and split_strategy != "per_user_temporal":
            raise ValueError(
                "Improved SVD uses the per_user_temporal 70/15/15 split strategy.")
        algorithms = [name for name in ALGORITHM_IDS if name in algorithms]
        with self.lock:
            for active in self.list_jobs():
                if active["status"] not in {"queued", "running"}:
                    continue
                if active["variant"] not in {variant, "both"}:
                    continue
                if (active["variant"] == variant and active.get("algorithms") == algorithms
                        and active.get("sample_size") == sample_size
                        and (sample_size is not None or active.get("max_users") == max_users)
                        and active.get("seed") == seed
                        and active.get("refit_85", False) == refit_85
                        and active.get("split_strategy", "per_user_temporal") == split_strategy):
                    return active
                raise RuntimeError("Mục này đang có thực nghiệm chạy. Vui lòng chờ hoàn tất.")
            for name in ("ratings.csv", "movies.csv"):
                if not (self.settings.dataset_dir / name).is_file():
                    raise FileNotFoundError(
                        "Chưa có ratings.csv và movies.csv để chạy thực nghiệm.")
            prepared = self.cached_preparation(max_users, seed, sample_size, split_strategy)
            run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S-") + uuid4().hex[:8]
            folder = self.root / run_id
            folder.mkdir(parents=True, exist_ok=False)
            job = {"id": run_id, "variant": variant, "algorithms": algorithms,
                   "name": experiment_run_name(variant, algorithms, sample_size, split_strategy)
                   or run_id,
                   "max_users": max_users if sample_size is None else None,
                   "sample_size": sample_size, "seed": seed, "refit_85": refit_85,
                   "split_strategy": split_strategy,
                   "status": "queued", "stage": "queued", "progress": 0,
                   "created_at": utc_now(), "message": "Đang khởi động thực nghiệm."}
            write_json(folder / "job.json", job)
            append_event(folder, "queued", job["message"])
            command = [sys.executable, "-B", "-X", "utf8", "-m",
                       "movie_rating.experiments.run", "--variant", variant,
                       "--seed", str(seed), "--split-strategy", split_strategy,
                       "--run-id", run_id, "--queued"]
            if sample_size is None:
                command += ["--max-users", str(max_users)]
            else:
                command += ["--sample-size", sample_size]
            command += ["--algorithms", *algorithms]
            if refit_85:
                command.append("--refit-85")
            if prepared:
                command += ["--prepared-from", prepared]
            env = {**os.environ, "MOVIE_DATASET_DIR": str(self.settings.dataset_dir),
                   "MOVIE_ARTIFACTS_DIR": str(self.settings.artifacts_dir),
                   "MOVIE_SCRATCH_DIR": str(folder / "scratch"), "PYTHONIOENCODING": "utf-8"}
            try:
                with (folder / "stdout.log").open("w", encoding="utf-8") as stdout:
                    with (folder / "stderr.log").open("w", encoding="utf-8") as stderr:
                        process = subprocess.Popen(
                            command, cwd=str(Path(__file__).resolve().parents[3]), env=env,
                            stdout=stdout, stderr=stderr,
                            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                        )
                self.processes[run_id] = process
                write_json(folder / "worker.json", {"pid": process.pid})
            except OSError as error:
                job.update(status="failed", stage="failed", completed_at=utc_now(),
                           message=str(error))
                append_event(folder, "failed", str(error))
                write_json(folder / "job.json", job)
                raise
            return job
