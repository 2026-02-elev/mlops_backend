"""학습·추론 데이터 가져오기. 어디서 오든 telemetry.py의 run 형식으로 돌려준다.

DATA_SOURCE
    demo    작은 가짜 데이터 (demo_data.py). 테스트·시연용
    files   TELEMETRY_DIR 아래의 normalized_sample_v1 파일 (합성 생성기 결과, 수집기 outbox)
    gateway API Gateway → 시계열 DB (아키텍처 명세서 5.2). Gateway API가 정해지면 여기만 채운다
"""
import zlib

from app.config import data_source, telemetry_dir
from app.core import demo_data, telemetry


def load_runs(pack_id: str = "pack-01", start=None, end=None, split: str | None = None) -> list[dict]:
    src = data_source()
    if src == "demo":
        runs = demo_data.runs(seed=zlib.crc32(pack_id.encode()) % 1000)
    elif src == "files":
        runs = telemetry.load_runs(telemetry_dir())
        if not runs:
            raise FileNotFoundError(f"{telemetry_dir()} 아래에 normalized_sample_v1 데이터가 없음")
    else:
        raise NotImplementedError(f"데이터 소스 '{src}'는 아직 연결되지 않았다 (Gateway 연동 예정)")
    if split:
        runs = [r for r in runs if r["split"] == split]
    return runs
