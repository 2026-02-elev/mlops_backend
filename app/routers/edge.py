"""엣지가 OTA를 적용한 뒤 보고하는 모델 버전 기록 (배포 이력).
대시보드의 '어느 엣지가 어떤 버전인지'에 쓴다. 지금은 임시 저장소(파일)에 쌓는다.

보고 상태:
  applied      새 버전 적용 성공 → 이 버전이 지금 버전
  failed       검증 실패로 적용 안 함 → 지금 버전은 그대로
  rolled_back  적용 뒤 문제가 생겨 되돌림 → version은 되돌린 뒤의 버전
"""
from datetime import datetime, timezone

from fastapi import APIRouter

from app.core import store
from app.schemas import EdgeVersionReport

router = APIRouter(prefix="/edge", tags=["엣지 버전"])
ACTIVE_STATUSES = ("applied", "rolled_back")


@router.post("/versions", status_code=201)
def report_version(report: EdgeVersionReport):
    """엣지 OTA 에이전트가 적용 결과(적용 / 실패 / 되돌림)를 보고한다."""
    record = {**report.model_dump(), "received_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    return store.append("edge_versions", record)


@router.get("/versions")
def list_versions():
    """팩·모델별로 지금 적용돼 있는 버전과 전체 보고 이력."""
    history = store.read_all("edge_versions")
    current = {}
    for r in history:
        if r["status"] in ACTIVE_STATUSES:
            current[(r["pack_id"], r["model"])] = r
    return {"current": list(current.values()), "history": history}
