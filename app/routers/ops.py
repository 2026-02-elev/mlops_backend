"""운영: 모니터링, 자동 재학습, 서버 AI 주기 실행."""
import os
import threading
import time
from datetime import datetime

from fastapi import APIRouter, Query

from app import config
from app.core import monitoring, scheduler, server_ai

router = APIRouter(tags=["운영"])


@router.get("/monitoring/residual")
def residual_health(pack_id: str = Query("pack-01", description="볼 팩"),
                    device_id: str | None = Query(None, description="볼 장비. 비우면 데이터에 있는 장비 전부"),
                    start: datetime | None = Query(None, description="기간 시작. 비우면 DATA_SOURCE=gateway에서 최근 MONITOR_WINDOW_HOURS"),
                    end: datetime | None = Query(None, description="기간 끝. 비우면 지금")):
    """운영 중인 ② 모델의 최근 잔차 비율(드리프트)·이상 판정률과, DATA_SOURCE=gateway면 엣지 실제 판정(ai_predictions)의 오경보율.

    DATA_SOURCE=gateway에서 기간을 비우면 결과를 MONITOR_CACHE_S(600초) 동안 재사용한다. 계산이 Gateway에서
    최근 몇 시간치를 받아 오는 무거운 일이라(1 GB 서버에서 20초 이상), 대시보드를 열 때마다 다시 하지 않는다.
    오래된 결과는 바로 돌려주고 뒤에서 한 번만 다시 계산한다."""
    if start is None and end is None and config.data_source() == "gateway" and _cache_ttl() > 0:
        return _cached_health(pack_id, device_id)
    return monitoring.residual_health(pack_id, start, end, device_id)


_cache: dict = {}
_cache_lock = threading.Lock()
_refreshing: set = set()


def _cache_ttl() -> float:
    return float(os.getenv("MONITOR_CACHE_S", "600"))


def _compute(key) -> dict:
    body = monitoring.residual_health(key[0], None, None, key[1])
    if body.get("status") != "gateway_error":
        with _cache_lock:
            _cache[key] = (time.monotonic(), body)
    return body


def _refresh_bg(key) -> None:
    try:
        _compute(key)
    finally:
        with _cache_lock:
            _refreshing.discard(key)


def _cached_health(pack_id: str, device_id: str | None) -> dict:
    """계산은 키마다 동시에 하나만 (요청이 몰려도 서버에서 한 번). 결과가 아직 없으면 바로 status=computing."""
    key = (pack_id, device_id)
    with _cache_lock:
        hit = _cache.get(key)
        stale = hit is None or time.monotonic() - hit[0] > _cache_ttl()
        start_bg = stale and key not in _refreshing
        if start_bg:
            _refreshing.add(key)
    if start_bg:
        threading.Thread(target=_refresh_bg, args=(key,), daemon=True).start()
    if hit is None:
        return {"pack_id": pack_id, "status": "computing", "drift": False,
                "detail": "최근 데이터를 계산하는 중입니다. 잠시 뒤 다시 보세요."}
    return {**hit[1], "cached_age_s": round(time.monotonic() - hit[0], 1)}


def warm_cache(pack_id: str = "pack-01") -> None:
    """서비스 시작 때 한 번 뒤에서 계산해 둔다 (DATA_SOURCE=gateway일 때만)."""
    if config.data_source() == "gateway" and _cache_ttl() > 0:
        _cached_health(pack_id, None)


@router.get("/scheduler")
def scheduler_status():
    """자동 재학습 설정과 마지막 실행 결과. server_ai 칸은 서버 AI(④⑤⑥) 주기 실행 상태와 마지막 요약."""
    return {**scheduler.status(), "server_ai": server_ai.status()}


@router.post("/scheduler/tick")
def scheduler_tick(pack_id: str = Query("pack-01", description="재학습 여부를 볼 팩")):
    """재학습이 필요한지 지금 한 번 확인하고, 필요하면 학습 → 게이트 → 승격까지 실행한다."""
    return scheduler.tick(pack_id)


@router.post("/scheduler/predict")
def scheduler_predict(pack_id: str | None = Query(None, description="분석할 팩. 비우면 데이터에 있는 팩 전부"),
                      device_id: str | None = Query(None, description="분석할 장비. 비우면 데이터에 있는 장비 전부"),
                      window_hours: float | None = Query(None, gt=0, le=24,
                                                         description="분석할 최근 기간(시간). 비우면 PREDICT_WINDOW_HOURS")):
    """서버 AI 주기 실행을 지금 한 번: 최근 기간의 ④ 열화 → ⑤ 잔여 수명, ⑥ 의심 구간을 계산해 Gateway ai_results에 저장한다."""
    return server_ai.run_once(pack_id, device_id, window_hours)
