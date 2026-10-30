"""팩 보정. 리그(팩)마다 다른 셀 정전용량 비율을 정상 충·방전 데이터로 구해 두고, 엣지가 받아 ②에 넣는다."""
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException

from app.core import data_client, store
from app.pipelines import calibration

router = APIRouter(prefix="/packs", tags=["팩 보정"])


@router.post("/{pack_id}/calibrate", responses={422: {"description": "보정에 쓸 정상 충·방전 구간이 부족함"}})
def calibrate(pack_id: str):
    """이 팩의 정상 운전 데이터로 셀 이득(보정값)을 구해 저장한다. 셀이 건강할 때(리그 설치 직후) 실행한다."""
    runs = [r for r in data_client.load_runs(pack_id) if r["label"] is None or not r["label"].any()]
    cal = calibration.estimate(runs)
    if cal is None:
        raise HTTPException(422, f"보정에 쓸 정상 충·방전 구간이 {calibration.MIN_SEGMENTS}개보다 적음")
    record = {"pack_id": pack_id, **cal, "runs": len(runs),
              "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    store.append("calibration", record)
    return record


@router.get("/{pack_id}/calibration", responses={404: {"description": "보정값이 아직 없음"}})
def get_calibration(pack_id: str):
    """이 팩의 최신 보정값. 엣지 OTA 에이전트가 받아 간다."""
    found = [r for r in store.read_all("calibration") if r.get("pack_id") == pack_id]
    if not found:
        raise HTTPException(404, f"{pack_id}의 보정값이 없음. POST /packs/{pack_id}/calibrate 먼저")
    return found[-1]
