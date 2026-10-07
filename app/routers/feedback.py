"""사용자 라벨 정정. 쌓이면 재학습 조건이 되고, ③ 분류기의 학습 데이터가 된다.
지금은 임시 저장소(파일)에 쌓고, DB가 정해지면 app.core.store만 바꾼다."""
from datetime import datetime, timezone

from fastapi import APIRouter

from app.core import store
from app.schemas import FeedbackIn

router = APIRouter(prefix="/feedback", tags=["피드백"])


@router.post("", status_code=201)
def submit_feedback(item: FeedbackIn):
    """판정이 틀렸을 때 사람이 확인한 실제 상태를 받는다."""
    record = {**item.model_dump(), "received_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    return store.append("feedback", record)


@router.get("")
def list_feedback(pack_id: str | None = None):
    """쌓인 라벨 정정 목록."""
    items = store.read_all("feedback")
    return [f for f in items if pack_id is None or f["pack_id"] == pack_id]
