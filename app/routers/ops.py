"""운영: 모니터링과 자동 재학습."""
from fastapi import APIRouter

from app.core import monitoring, scheduler

router = APIRouter(tags=["운영"])


@router.get("/monitoring/residual")
def residual_health(pack_id: str = "pack-01"):
    """운영 중인 ② 모델의 최근 잔차 비율(드리프트)과 이상 판정률(오경보)."""
    return monitoring.residual_health(pack_id)


@router.get("/scheduler")
def scheduler_status():
    """자동 재학습 설정과 마지막 실행 결과."""
    return scheduler.status()


@router.post("/scheduler/tick")
def scheduler_tick(pack_id: str = "pack-01"):
    """재학습이 필요한지 지금 한 번 확인하고, 필요하면 학습 → 게이트 → 승격까지 실행한다."""
    return scheduler.tick(pack_id)
