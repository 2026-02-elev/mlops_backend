"""학습 작업 관리. 학습은 오래 걸리므로 요청을 받으면 작업 ID만 바로 돌려주고 뒤에서 실행한다.

작업 기록은 DATA_DIR/jobs.json에 남아서 컨테이너가 재시작돼도 조회된다.
재시작 순간에 돌고 있던 작업은 시작할 때 '중단됨'으로 표시한다.
"""
import json
import threading
import uuid
from datetime import datetime, timezone

from app.config import data_dir
from app.core import deploy, gate, registry
from app.pipelines import PIPELINES

_lock = threading.Lock()


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _file():
    folder = data_dir()
    folder.mkdir(parents=True, exist_ok=True)
    return folder / "jobs.json"


def _read() -> dict:
    path = _file()
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _write(all_jobs: dict):
    _file().write_text(json.dumps(all_jobs, ensure_ascii=False, indent=2), encoding="utf-8")


def create(model: str, params: dict) -> dict:
    job = {"job_id": uuid.uuid4().hex[:8], "model": model, "status": "queued",
           "trigger": params.get("trigger", "manual"), "created_at": _now(), "finished_at": None,
           "version": None, "promoted": None, "gate": None, "error": None}
    with _lock:
        all_jobs = _read()
        all_jobs[job["job_id"]] = job
        _write(all_jobs)
    return dict(job)


def get(job_id: str) -> dict | None:
    with _lock:
        return _read().get(job_id)


def list_jobs(limit: int = 20) -> list[dict]:
    with _lock:
        all_jobs = list(_read().values())
    return sorted(all_jobs, key=lambda j: j["created_at"], reverse=True)[:limit]


def _update(job_id: str, **fields):
    with _lock:
        all_jobs = _read()
        all_jobs[job_id].update(fields)
        _write(all_jobs)


def mark_interrupted():
    """컨테이너가 시작할 때 부른다. 끝나지 못한 작업을 실패로 정리한다."""
    with _lock:
        all_jobs = _read()
        for job in all_jobs.values():
            if job["status"] in ("queued", "running"):
                job.update(status="failed", error="컨테이너 재시작으로 중단됨", finished_at=_now())
        _write(all_jobs)


def run(job_id: str, model: str, params: dict) -> None:
    """뒤에서 실행된다: 데이터 가져오기 → 학습 → 저장소 등록 → (auto_promote면) 게이트 → 승격."""
    _update(job_id, status="running")
    try:
        result = PIPELINES[model](params)
        manifest = registry.register(model, result["model"], result["metrics"], result["input_spec"],
                                     result.get("data_range"), result.get("extra_files"))
        fields = {"version": manifest["version"]}
        if params.get("auto_promote"):
            decision = gate.evaluate(model, manifest["version"])
            fields["gate"] = decision
            fields["promoted"] = decision["passed"]
            if decision["passed"]:
                deploy.promote(model, manifest["version"])
        _update(job_id, status="succeeded", finished_at=_now(), **fields)
    except Exception as e:  # 실패해도 서버는 살아 있고, 원인은 작업 기록으로 확인한다
        _update(job_id, status="failed", error=f"{type(e).__name__}: {e}", finished_at=_now())
