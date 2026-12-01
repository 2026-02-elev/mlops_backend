"""운영: 모니터링, 자동 재학습, 서버 AI 주기 실행."""
from datetime import datetime

from fastapi import APIRouter, Query

from app.core import monitoring, scheduler, server_ai

router = APIRouter(tags=["운영"])


@router.get("/monitoring/residual")
def residual_health(pack_id: str = Query("pack-01", description="볼 팩"),
                    device_id: str | None = Query(None, description="볼 장비. 비우면 데이터에 있는 장비 전부"),
                    start: datetime | None = Query(None, description="기간 시작. 비우면 DATA_SOURCE=gateway에서 최근 MONITOR_WINDOW_HOURS"),
                    end: datetime | None = Query(None, description="기간 끝. 비우면 지금")):
    """운영 중인 ② 모델의 최근 잔차 비율(드리프트)·이상 판정률과, DATA_SOURCE=gateway면 엣지 실제 판정(ai_predictions)의 오경보율."""
    return monitoring.residual_health(pack_id, start, end, device_id)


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
