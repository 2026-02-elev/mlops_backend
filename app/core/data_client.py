"""학습·추론 데이터 가져오기. 어디서 오든 telemetry.py의 run 형식으로 돌려준다.

DATA_SOURCE
    demo    작은 가짜 데이터 (demo_data.py). 테스트·시연용
    files   TELEMETRY_DIR 아래의 normalized_sample_v1 파일 (합성 생성기 결과, 수집기 outbox)
    gateway API Gateway의 /api/v1/datasets/export (PostgreSQL 원본). gateway_client.py가 기간을 나눠 받는다
            받은 레코드는 실측 번들과 같은 규칙(app/core/measured.py)으로 cycle 단위 run을 만든다.
            라벨 CSV가 없으므로 라벨은 레코드의 fault_requested, 제외는 record_status와 전압 0 이하로 정한다.
            부하 측정(CGP)은 export에 아직 없어서 부하 측정 판정 학습은 이 경로로 할 수 없다 (Gateway에 요청함)
"""
import zlib

from app.config import data_source, telemetry_dir
from app.core import demo_data, gateway_client, measured, telemetry


def load_runs(pack_id: str = "pack-01", start=None, end=None, split: str | None = None,
              device_id: str | None = None) -> list[dict]:
    src = data_source()
    if src == "demo":
        runs = demo_data.runs(seed=zlib.crc32(pack_id.encode()) % 1000)
    elif src == "files":
        runs = telemetry.load_runs(telemetry_dir())
        if not runs:
            raise FileNotFoundError(f"{telemetry_dir()} 아래에 normalized_sample_v1 데이터가 없음")
    elif src == "gateway":
        runs = gateway_runs(pack_id, start, end, device_id)
    else:
        raise ValueError(f"알 수 없는 데이터 소스 '{src}' (demo / files / gateway)")
    if split:
        runs = [r for r in runs if r["split"] == split]
    return runs


def gateway_runs(pack_id: str | None = None, start=None, end=None, device_id: str | None = None) -> list[dict]:
    """Gateway export → cycle 단위 run. Gateway에 팩 조건이 없어서 pack_id는 받은 뒤 거른다."""
    data = gateway_client.export_dataset(start, end, device_id=device_id)
    records = [s["payload"] for s in data["samples"] if isinstance(s.get("payload"), dict)]
    if pack_id:
        records = [r for r in records if r.get("pack_id") in (None, pack_id)]
    if not records:
        raise FileNotFoundError(f"Gateway에서 받은 데이터가 없음 (기간 {gateway_client.default_range(start, end)}, "
                                f"pack {pack_id}, device {device_id})")
    runs, _ = measured.runs_from_records(records)
    if not runs:
        raise FileNotFoundError(f"Gateway 데이터 {len(records)}행에서 run을 만들지 못함 (cycle이 너무 짧음)")
    return runs
