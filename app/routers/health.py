from datetime import datetime, timezone

from fastapi import APIRouter

from app.config import SERVICE, VERSION, data_source, gateway_url

router = APIRouter(tags=["상태"])
STARTED_AT = datetime.now(timezone.utc)


@router.get("/health")
def health():
    """API Gateway와 Docker가 이 컨테이너가 살아 있는지 확인하는 경로."""
    uptime = (datetime.now(timezone.utc) - STARTED_AT).total_seconds()
    return {"status": "ok", "service": SERVICE, "version": VERSION, "uptime_s": round(uptime, 1),
            "data_source": data_source(), "gateway_configured": bool(gateway_url())}
