"""Sequential full-data experiment queue with Drive checkpoints and runtime shutdown."""

import argparse
import csv
import hashlib
import json
import os
import signal
import socket
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from movie_rating.experiments import ALGORITHM_IDS, SPLIT_STRATEGY, SVD_METHOD_NAMES
from movie_rating.experiments.portable import _run_id, export_run, run_colab

BASELINE_PLAN = tuple(("baseline", algorithm, None) for algorithm in ALGORITHM_IDS)
PLAN = BASELINE_PLAN + tuple(("improved", "svd", method) for method in SVD_METHOD_NAMES)
TERMINAL = {"completed", "completed_with_errors", "failed", "interrupted"}


def now():
    return datetime.now(UTC).isoformat()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def persist(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def process_alive(pid):
    try:
        status = Path(f"/proc/{int(pid)}/stat")
        if status.is_file() and status.read_text().rsplit(")", 1)[1].split()[0] == "Z":
            return False
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def validate_scope(scope):
    if (scope.get("sample_size") != "all" or scope.get("mode") != "all_users"
            or scope.get("source_ratings", 0) < 25_000_000
            or scope.get("sampled_ratings") != scope.get("source_ratings")
            or scope.get("split_strategy") != SPLIT_STRATEGY
            or not scope.get("sample_sha256") or not scope.get("test_sha256")):
        raise ValueError("Queue requires the full 25M dataset and the per-user split")
    return {key: scope[key] for key in ("sample_sha256", "test_sha256",
                                        "included_ratings", "test_ratings")}


def prepared_run(folder):
    required = [folder / "provenance.json"] + [
        folder / "data" / f"{name}.parquet" for name in ("train", "validation", "test", "movies")
    ]
    if not all(path.is_file() for path in required):
        return None
    try:
        validate_scope(read_json(folder / "provenance.json"))
    except (OSError, ValueError):
        return None
    return folder.name


def stage_key(stage):
    return stage["variant"], stage["algorithm"], stage.get("improvement_method")


def pending_stage(variant, algorithm, improvement_method):
    return {"variant": variant, "algorithm": algorithm, "improvement_method": improvement_method,
            "status": "pending", "attempts": []}


def stage_result(folder, variant, algorithm, improvement_method):
    if read_json(folder / "job.json").get("status") != "completed":
        raise ValueError("Experiment did not complete")
    result = read_json(folder / "result.json")
    if result.get("id") != folder.name or set(result.get("variants", {})) != {variant}:
        raise ValueError("Result does not match the queued experiment")
    fingerprint = validate_scope(result["scope"])
    scores = result["variants"][variant]
    options = scores.get("improvement_options", {}).get(algorithm, [])
    if improvement_method is not None and [option["id"] for option in options] != [improvement_method]:
        raise ValueError("Result does not match the queued SVD method")
    return fingerprint, {"validation": scores["validation"][algorithm],
                         "test": scores["test"][algorithm],
                         "best_parameters": scores["best_parameters"][algorithm],
                         "improvement_options": options}


def _load_queue(path, batch_id, seed):
    state = read_json(path)
    stages = [stage for stage in state["stages"] if stage_key(stage) in PLAN]
    saved = {stage_key(stage): stage for stage in stages}
    if (state.get("id") != batch_id or state.get("seed") != seed
            or state.get("sample_size") != "all"
            or state.get("split_strategy") != SPLIT_STRATEGY
            or state.get("refit_85") is not True
            or len(saved) != len(stages)
            or tuple(key for key in saved if key[0] == "baseline") != BASELINE_PLAN):
        raise ValueError("Existing queue has a different configuration")
    # Older queues can reuse their baselines and prepare one pending stage per SVD method.
    return {**state, "stages": [saved.get(key) or pending_stage(*key) for key in PLAN]}


def validate_resume(artifacts, batch_id, seed=42):
    """Require saved baselines and verified splits before permitting continuation."""
    artifacts = Path(artifacts).resolve()
    state = _load_queue(artifacts / "colab-queues" / _run_id(batch_id) / "queue.json", batch_id, seed)
    root = artifacts / "experiments"
    for index, stage in enumerate(state["stages"]):
        if index < 3 and stage["status"] != "completed":
            raise ValueError("Continuation requires the first three completed baselines")
        if stage["status"] == "completed":
            fingerprint, _ = stage_result(root / _run_id(stage["run_id"]), *stage_key(stage))
            if fingerprint != state.get("fingerprint"):
                raise ValueError("Saved result has a different sample/Test fingerprint")
    prepared = _run_id(state.get("prepared_from"))
    if prepared_run(root / prepared) != prepared:
        raise ValueError("Verified saved full-data splits are missing; continuation stopped")
    if validate_scope(read_json(root / prepared / "provenance.json")) != state["fingerprint"]:
        raise ValueError("Prepared splits have a different sample/Test fingerprint")
    return state


def run_queue(dataset, artifacts, batch_id, seed=42, *, resume_only=False):
    """Checkpoint every algorithm in the requested baseline-first order, then return."""
    batch_id = _run_id(batch_id)
    if seed < 0:
        raise ValueError("Seed must be nonnegative")
    artifacts = artifacts.resolve()
    if resume_only:
        validate_resume(artifacts, batch_id, seed)
    root = artifacts / "experiments"
    folder = artifacts / "colab-queues" / batch_id
    folder.mkdir(parents=True, exist_ok=True)
    state_path = folder / "queue.json"
    if state_path.is_file():
        state = _load_queue(state_path, batch_id, seed)
        if (state.get("hostname") == socket.gethostname()
                and state.get("status") == "running" and process_alive(state.get("pid"))):
            raise RuntimeError("This queue already has a live controller")
    else:
        state = {"id": batch_id, "created_at": now(), "sample_size": "all", "seed": seed,
                 "split_strategy": SPLIT_STRATEGY, "refit_85": True,
                 "auto_shutdown": False, "prepared_from": None, "fingerprint": None,
                 "stages": [pending_stage(*key) for key in PLAN]}
    state.update(status="running", pid=os.getpid(), hostname=socket.gethostname(),
                 updated_at=now())

    def save():
        state["updated_at"] = now()
        persist(state_path, state)
        summary = {"id": batch_id, "status": state["status"],
                   "fingerprint": state.get("fingerprint"), "stages": [
                       {k: s[k] for k in ("variant", "algorithm", "improvement_method",
                                          "status", "run_id",
                                          "metrics", "bundle", "error") if k in s}
                       for s in state["stages"]]}
        persist(folder / "summary.json", summary)
        # Publish partial metrics after every checkpoint, including the four-baseline block.
        for variant in ("baseline", "improved"):
            stages = [stage for stage in state["stages"] if stage["variant"] == variant]
            persist(folder / f"{variant}-results.json", {
                "status": "completed" if all(s["status"] == "completed" for s in stages)
                else "incomplete", "updated_at": state["updated_at"],
                "stages": [{k: s[k] for k in ("algorithm", "improvement_method",
                                             "status", "run_id", "metrics",
                                             "bundle", "error") if k in s} for s in stages],
            })
        rows = []
        for stage in state["stages"]:
            for split, scores in stage.get("metrics", {}).items():
                if split in {"validation", "test"}:
                    rows.append({"variant": stage["variant"], "algorithm": stage["algorithm"],
                                 "improvement_method": stage.get("improvement_method"),
                                 "split": split, "run_id": stage["run_id"],
                                 "rmse": scores.get("rmse"), "mae": scores.get("mae"),
                                 "r2": scores.get("r2")})
        temporary = folder / ".metrics.csv.tmp"
        with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[
                "variant", "algorithm", "improvement_method", "split", "run_id",
                "rmse", "mae", "r2"])
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(folder / "metrics.csv")

    save()
    try:
        for index, stage in enumerate(state["stages"]):
            variant, algorithm, improvement_method = stage_key(stage)
            model = SVD_METHOD_NAMES[improvement_method] if improvement_method else algorithm
            if stage["status"] == "completed":
                fingerprint, _ = stage_result(root / stage["run_id"], *stage_key(stage))
                if fingerprint != state["fingerprint"]:
                    raise ValueError("Completed queue result has a different sample/Test")
                print(f"SKIP completed: {variant} {model}", flush=True)
                continue
            run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S-") + uuid4().hex[:8]
            state["current_stage"] = index + 1
            stage.update(status="running", run_id=run_id, started_at=now())
            stage.pop("error", None)
            stage["attempts"].append({"run_id": run_id, "started_at": now()})
            save()
            print(f"STAGE {index + 1}/{len(state['stages'])}: {variant} {model}; "
                  f"ALL 25M; {run_id}", flush=True)
            try:
                run_colab(dataset, artifacts, [algorithm], variant=variant, sample_size="all",
                          seed=seed, refit_85=True, improvement_method=improvement_method,
                          run_id=run_id, prepared_from=state.get("prepared_from"))
                fingerprint, metrics = stage_result(root / run_id, *stage_key(stage))
                if state["fingerprint"] and fingerprint != state["fingerprint"]:
                    raise ValueError("The queued runs do not share the same sample/Test")
                state["fingerprint"] = fingerprint
                if not state["prepared_from"]:
                    state["prepared_from"] = prepared_run(root / run_id)
                output = folder / "exports" / f"{run_id}.zip"
                export_run(root, run_id, output, include_data=run_id == state["prepared_from"])
                with output.open("rb") as stream:
                    checksum = hashlib.file_digest(stream, "sha256").hexdigest()
                stage.update(status="completed", completed_at=now(), metrics=metrics,
                             bundle=str(output), bundle_sha256=checksum)
                stage["attempts"][-1]["status"] = "completed"
                save()
            except Exception as error:
                stage.update(status="failed", error=str(error), completed_at=now())
                stage["attempts"][-1].update(status="failed", error=str(error))
                if not state["prepared_from"]:
                    state["prepared_from"] = prepared_run(root / run_id)
                error_path = folder / f"{run_id}-queue-error.log"
                error_path.write_text(traceback.format_exc(), encoding="utf-8")
                failed_job = root / run_id / "job.json"
                if failed_job.is_file() and read_json(failed_job).get("status") == "failed":
                    diagnostic = folder / "exports" / f"{run_id}.zip"
                    try:
                        export_run(root, run_id, diagnostic, include_data=False)
                        stage["bundle"] = str(diagnostic)
                    except Exception:
                        traceback.print_exc()
                save()
                traceback.print_exc()
                if not state["prepared_from"]:
                    raise RuntimeError(
                        "No verified full-data splits remain; queue stopped"
                    ) from error
        state["status"] = ("completed" if all(s["status"] == "completed"
                                              for s in state["stages"])
                           else "completed_with_errors")
    except BaseException as error:
        state.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                     error=str(error))
        raise
    finally:
        state["finished_at"] = now()
        save()
        print(f"QUEUE {state['status']}: {state_path}", flush=True)
    return state


def shutdown_runtime(state_path):
    """Persist the shutdown intent, flush Drive, then use Colab's supported unassign."""
    from google.colab import drive, runtime

    marker = state_path.with_name("shutdown.json")
    persist(marker, {"requested_at": now(), "reason": "queue finished",
                     "queue_status": read_json(state_path)["status"],
                     "action": "flush_drive_then_unassign"})
    os.sync()
    try:
        drive.flush_and_unmount(timeout_ms=180_000)
    except Exception as error:
        print(f"Drive final synchronization failed: {error}", flush=True)
        try:
            persist(marker, {"requested_at": now(), "flush_error": str(error),
                             "action": "unassign_requested"})
        except OSError:
            traceback.print_exc()
    finally:
        runtime.unassign()


def watch_queue(state_path, controller_pid):
    """Run under the Colab kernel's Python so google.colab stays available."""
    if not os.environ.get("COLAB_RELEASE_TAG") or not os.environ.get("TBE_RUNTIME_ADDR"):
        raise RuntimeError("Shutdown watcher requires a managed Colab runtime")
    persist(state_path.with_name("watcher.json"), {
        "pid": os.getpid(), "controller_pid": controller_pid, "armed_at": now(),
        "shutdown_after_terminal_state": True,
    })
    while True:
        try:
            state = read_json(state_path) if state_path.is_file() else {}
        except (OSError, ValueError):
            state = {}
        if state.get("status") in TERMINAL:
            break
        if not process_alive(controller_pid):
            state.update(status="failed", error="Queue controller stopped unexpectedly",
                         finished_at=now())
            persist(state_path, state)
            break
        time.sleep(10)
    time.sleep(5)
    shutdown_runtime(state_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--dataset", type=Path, required=True)
    run.add_argument("--artifacts", type=Path, required=True)
    run.add_argument("--batch-id", required=True)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--resume-only", action="store_true",
                     help="Require saved completed baselines; never start a fresh queue")
    watch = commands.add_parser("watch")
    watch.add_argument("--state", type=Path, required=True)
    watch.add_argument("--controller-pid", type=int, required=True)
    args = parser.parse_args()
    if args.command == "watch":
        watch_queue(args.state, args.controller_pid)
    else:
        def interrupt(_signum, _frame):
            raise KeyboardInterrupt("Queue interrupted")
        signal.signal(signal.SIGTERM, interrupt)
        run_queue(args.dataset, args.artifacts, args.batch_id, args.seed,
                  resume_only=args.resume_only)


if __name__ == "__main__":
    main()
