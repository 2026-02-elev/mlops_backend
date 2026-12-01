"""자동 재학습. 주기마다 '재학습이 필요한가'를 확인하고, 필요하면 학습 → 게이트 → 승격까지 자동으로 돌린다.

재학습 조건 (하나라도 맞으면):
  1. 운영 중인 ② 모델이 없음
  2. 드리프트 감지 (monitoring.residual_health)
  3. 운영 모델을 만든 뒤 라벨 정정이 FEEDBACK_RETRAIN_THRESHOLD건 이상 쌓임

RETRAIN_INTERVAL_MIN=0이면 자동 실행은 꺼지고, POST /scheduler/tick으로 한 번씩 직접 돌릴 수 있다.
DATA_SOURCE=gateway에서는 최근 RETRAIN_WINDOW_HOURS(기본 24시간)만 읽어 학습한다 (메모리 보호. 큰 학습은 GPU PC에서 하고
모델 가져오기로 올린다). 서버 AI 주기 실행(server_ai)과 같은 잠금을 써서 둘이 동시에 메모리를 쓰지 않는다.
"""
import threading
from datetime import datetime, timedelta, timezone

from app.config import data_source, feedback_retrain_threshold, retrain_interval_min, retrain_window_hours
from app.core import jobs, monitoring, registry, server_ai, store

DEFAULT_PACK = "pack-01"
_state = {"running": False, "last_tick": None, "last_decision": None, "last_job": None, "last_error": None}
_stop = threading.Event()


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def decide(pack_id: str = DEFAULT_PACK) -> dict:
    reasons = []
    production = registry.production("residual")
    if production is None:
        reasons.append("운영 중인 모델 없음")
    else:
        health = monitoring.residual_health(pack_id)
        if health.get("drift"):
            reasons.append(f"드리프트 감지 (잔차 비율 {health['ratio']})")
        threshold = feedback_retrain_threshold()
        if threshold > 0:
            since = production["created_at"]
            n_new = sum(1 for f in store.read_all("feedback") if f.get("received_at", "") >= since)
            if n_new >= threshold:
                reasons.append(f"라벨 정정 {n_new}건 누적")
    return {"retrain": bool(reasons), "reasons": reasons}


def tick(pack_id: str = DEFAULT_PACK) -> dict:
    """한 번 확인하고 필요하면 재학습한다. 결과는 기록으로 남긴다."""
    decision = decide(pack_id)
    job = None
    if decision["retrain"]:
        params = {"pack_id": pack_id, "auto_promote": True, "trigger": "scheduler"}
        if data_source() == "gateway":
            end = datetime.now(timezone.utc)
            params.update(start=end - timedelta(hours=retrain_window_hours()), end=end)
        job = jobs.create("residual", params)
        with server_ai.HEAVY:
            jobs.run(job["job_id"], "residual", params)
        job = jobs.get(job["job_id"])
    _state.update(last_tick=_now(), last_decision=decision, last_job=job["job_id"] if job else None)
    store.append("scheduler", {"ts": _state["last_tick"], "pack_id": pack_id, **decision,
                               "job_id": _state["last_job"]})
    return {"decision": decision, "job": job}


def _loop(interval_s: float):
    while not _stop.wait(interval_s):
        try:
            tick()
            _state["last_error"] = None
        except Exception as e:  # 한 번 실패해도 다음 주기에 다시 시도한다
            _state["last_error"] = f"{type(e).__name__}: {e}"


def start():
    minutes = retrain_interval_min()
    if minutes <= 0 or _state["running"]:
        return
    _stop.clear()
    threading.Thread(target=_loop, args=(minutes * 60,), daemon=True, name="retrain-scheduler").start()
    _state["running"] = True


def stop():
    _stop.set()
    _state["running"] = False


def status() -> dict:
    return {**_state, "interval_min": retrain_interval_min(), "feedback_threshold": feedback_retrain_threshold(),
            "data_source": data_source(),
            "window_hours": retrain_window_hours() if data_source() == "gateway" else None}
