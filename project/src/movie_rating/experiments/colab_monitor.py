"""Live notebook display backed by the queue's persisted job and event files."""

import html
import json
import time
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from threading import Thread

from movie_rating.experiments import SVD_RESULT_METHOD_NAMES
from movie_rating.experiments.colab_queue import PLAN, pending_stage, stage_key

NAMES = {"linear": "Linear Regression", "xgboost": "XGBoost", "svd": "SVD", "ncf": "NCF"}
STATUS = {"pending": "Chờ", "running": "Đang chạy", "completed": "Hoàn tất",
          "failed": "Lỗi", "interrupted": "Bị ngắt", "completed_with_errors": "Có lượt lỗi",
          "installing": "Đang cài thư viện", "data": "Đang chuẩn bị dữ liệu"}


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def render_progress(artifacts, batch_id):
    artifacts = Path(artifacts)
    folder = artifacts / "colab-queues" / batch_id
    state = read_json(folder / "queue.json")
    setup = read_json(folder / "setup.json")
    if not state:
        state = {"status": setup.get("status", "pending"),
                 "stages": [pending_stage(*key) for key in PLAN]}

    def escape(value):
        return html.escape(str(value))
    rows, current, events, scope, counts = [], {}, [], {}, {}
    completed = 0
    stages = [stage for stage in state.get("stages", []) if stage_key(stage) in PLAN]
    for index, stage in enumerate(stages, 1):
        job = read_json(artifacts / "experiments" / stage.get("run_id", "_") / "job.json")
        status = stage["status"]
        completed += status == "completed"
        progress = 100 if status == "completed" else job.get("progress", 0)
        label = "Cơ sở" if stage["variant"] == "baseline" else "Cải tiến"
        name = SVD_RESULT_METHOD_NAMES.get(
            stage.get("improvement_method"), NAMES[stage["algorithm"]])
        rows.append(f"<tr><td>{index}/{len(stages)}</td><td>{label}</td>"
                    f"<td>{escape(name)}</td>"
                    f"<td>{STATUS.get(status, escape(status))}</td>"
                    f"<td><progress max='100' value='{int(progress)}'></progress> "
                    f"{int(progress)}%</td><td>{escape(job.get('stage', ''))}</td></tr>")
        if status == "running":
            current = {**job, "algorithm_name": name, "variant_name": label}
            scope = job.get("scope", {})
            counts = job.get("search_counts", {})
            log = artifacts / "experiments" / stage["run_id"] / "events.jsonl"
            try:
                with log.open("rb") as stream:
                    stream.seek(max(0, log.stat().st_size - 20_000))
                    lines = stream.read().decode("utf-8", errors="replace").splitlines()
                for line in lines[-10:]:
                    try:
                        event = json.loads(line)
                        events.append(escape(f"{event['time']} | {event['message']}"))
                    except (ValueError, KeyError):
                        pass
            except OSError:
                pass
    elapsed = ""
    if current.get("started_at"):
        started = datetime.fromisoformat(current["started_at"])
        seconds = int((datetime.now(UTC) - started).total_seconds())
        elapsed = f"{seconds // 3600:02}:{seconds // 60 % 60:02}:{seconds % 60:02}"
    split = scope.get("split_report", {})
    extra = (f"<p>CV: {escape(counts)} · Thời gian lượt hiện tại: {escape(elapsed)}</p>"
             if current else "")
    split_info = (f"<p>Số dòng Train/Validation/Test: {escape(split.get('ratings', {}))}<br>"
                  f"Tỷ lệ thực tế: {escape(split.get('actual_ratios', {}))}</p>") if split else ""
    timestamp = datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")
    status_name = STATUS.get(state.get("status"), escape(state.get("status", "Chờ khởi động")))
    return ("<div style='font:14px system-ui;line-height:1.6'>"
            f"<h3>MovieLens 25M · 70/15/15 · Đã hoàn tất {completed}/{len(stages)}</h3>"
            f"<p><b>Trạng thái: {status_name}</b>"
            f" · Cập nhật: {escape(timestamp)}</p>"
            f"<p><b>Đang chạy: {escape(current.get('algorithm_name', '—'))} "
            f"{escape(current.get('variant_name', ''))}</b><br>"
            f"{escape(current.get('message', setup.get('message', '')))}</p>{extra}"
            "<table style='border-collapse:collapse;width:100%;text-align:left'>"
            "<thead><tr><th>Lượt</th><th>Phiên bản</th><th>Thuật toán</th><th>Trạng thái</th>"
            "<th>Tiến độ ước tính</th><th>Giai đoạn</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table>" + split_info
            + "<pre style='white-space:pre-wrap;max-height:300px;overflow:auto'>"
            + "\n".join(events) + "</pre>"
            + f"<p>Kết quả và log: {escape(artifacts)}<br>"
            "Phần trăm dựa trên số lượt fit và giai đoạn, không phải thời gian còn lại.</p></div>")


def monitor_queue(artifacts, batch_id, interval=10, *, background=False):
    from IPython.display import HTML, display

    folder = Path(artifacts) / "colab-queues" / batch_id
    folder.mkdir(parents=True, exist_ok=True)
    handle = display(HTML(render_progress(artifacts, batch_id)), display_id=True)

    def refresh():
        while True:
            page = render_progress(artifacts, batch_id)
            handle.update(HTML(page))
            try:
                (folder / "progress.html").write_text(
                    "<!doctype html><meta charset='utf-8'>"
                    "<meta http-equiv='refresh' content='15'>" + page,
                    encoding="utf-8")
            except OSError:
                # Some mounted Google Drive filesystems reject rewriting HTML;
                # the live notebook display can still update from queue state.
                pass
            state = read_json(folder / "queue.json")
            setup = read_json(folder / "setup.json")
            if not state and setup.get("status") == "failed":
                break
            terminal = {"completed", "completed_with_errors", "failed", "interrupted"}
            if state.get("status") in terminal:
                break
            time.sleep(interval)

    if background:
        worker = Thread(target=refresh, name="colab-progress", daemon=True)
        worker.start()
        return worker
    refresh()
