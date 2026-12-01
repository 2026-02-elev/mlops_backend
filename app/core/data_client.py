"""학습·추론 데이터 가져오기. 어디서 오든 telemetry.py의 run 형식으로 돌려준다.

DATA_SOURCE
    gateway (기본) API Gateway의 /api/v1/datasets/export (PostgreSQL 원본 = 운영 실측). gateway_client.py가 기간을 나눠 받는다
            받은 레코드는 실측 번들과 같은 규칙(app/core/measured.py)으로 cycle 단위 run을 만든다.
            라벨 CSV가 없으므로 라벨은 레코드의 fault_requested로 정하고, 제외는 record_status, 준비 단계,
            diagnostics의 experiment_phase에서 끝내 완료되지 못한 phase, 전압 0 이하로 정한다.
            부하 측정 판정 학습 데이터(load_tests)는 diagnostics의 LOADED_SAMPLE과 직전 휴지 텔레메트리로 만든다.
            Gateway에 못 닿거나(연결 실패, 401 토큰, 503) 데이터가 없으면 GatewayError / FileNotFoundError를 낸다.
            부르는 쪽이 502·404나 작업 실패 기록으로 바꾸므로 서비스가 죽지 않는다.
    demo    작은 가짜 데이터 (demo_data.py). 테스트·시연용
    files   TELEMETRY_DIR 아래의 normalized_sample_v1 파일 (합성 생성기 결과, 수집기 outbox). 오프라인 개발용
"""
import zlib

from app.config import data_source, telemetry_dir
from app.core import demo_data, gateway_client, measured, telemetry


def load_runs(pack_id: str | None = "pack-01", start=None, end=None, split: str | None = None,
              device_id: str | None = None, max_samples: int | None = None) -> list[dict]:
    """pack_id=None이면 (gateway에서) 팩을 거르지 않는다. max_samples는 gateway export의 행 수 상한."""
    src = data_source()
    if src == "demo":
        runs = demo_data.runs(seed=zlib.crc32((pack_id or "pack-01").encode()) % 1000)
    elif src == "files":
        runs = telemetry.load_runs(telemetry_dir())
        if not runs:
            raise FileNotFoundError(f"{telemetry_dir()} 아래에 normalized_sample_v1 데이터가 없음")
    elif src == "gateway":
        runs = gateway_runs(pack_id, start, end, device_id, max_samples)
    else:
        raise ValueError(f"알 수 없는 데이터 소스 '{src}' (demo / files / gateway)")
    if split:
        runs = [r for r in runs if r["split"] == split]
    return runs


def _gateway_export(pack_id, start, end, device_id, max_samples=None) -> dict:
    if not gateway_client.enabled():
        raise gateway_client.GatewayError("DATA_SOURCE=gateway인데 GATEWAY_URL이 비어 있음 "
                                          "(개발·테스트에서는 DATA_SOURCE=demo 또는 files)")
    data = gateway_client.export_dataset(start, end, device_id=device_id, max_samples=max_samples)
    records = [s["payload"] for s in data["samples"] if isinstance(s.get("payload"), dict)]
    diags = [d["payload"] for d in data.get("diagnostics") or [] if isinstance(d.get("payload"), dict)]
    if pack_id:
        records = [r for r in records if r.get("pack_id") in (None, pack_id)]
        diags = [d for d in diags if d.get("pack_id") in (None, pack_id)]
    if not records:
        raise FileNotFoundError(f"Gateway에서 받은 데이터가 없음 (기간 {gateway_client.default_range(start, end)}, "
                                f"pack {pack_id}, device {device_id})")
    return {"records": records, "diagnostics": diags, "incomplete": measured.incomplete_phases(diags)}


def gateway_runs(pack_id: str | None = None, start=None, end=None, device_id: str | None = None,
                 max_samples: int | None = None) -> list[dict]:
    """Gateway export → cycle 단위 run. Gateway에 팩 조건이 없어서 pack_id는 받은 뒤 거른다."""
    ex = _gateway_export(pack_id, start, end, device_id, max_samples)
    runs, _ = measured.runs_from_records(ex["records"], incomplete=ex["incomplete"])
    if not runs:
        raise FileNotFoundError(f"Gateway 데이터 {len(ex['records'])}행에서 run을 만들지 못함 (cycle이 너무 짧음)")
    return runs


def load_tests(pack_id: str = "pack-01", start=None, end=None, device_id: str | None = None) -> list[dict]:
    """부하 측정 판정 학습 데이터 (부하 중 전압과 직전 휴지 전압 쌍). Gateway에서만 받을 수 있다
    (파일 번들은 scripts/train_all.py가 직접 읽는다)."""
    if data_source() != "gateway":
        raise ValueError("부하 측정 데이터는 DATA_SOURCE=gateway에서만 받을 수 있음 (파일 번들은 scripts/train_all.py)")
    ex = _gateway_export(pack_id, start, end, device_id)
    sessions = {}
    for r in ex["records"]:
        sessions[r["run_id"]] = sessions.get(r["run_id"], 0) + 1
    splits = measured.assign_splits(sessions)
    loaded = measured.loaded_from_diagnostics(ex["diagnostics"], ex["incomplete"])
    tests = measured.load_tests(loaded, ex["records"], splits)
    if not tests:
        raise FileNotFoundError(f"Gateway 데이터에 부하 측정(LOADED_SAMPLE)과 짝지을 휴지 전압이 없음 "
                                f"(diagnostics {len(ex['diagnostics'])}건, LOADED_SAMPLE {len(loaded)}건)")
    return tests
