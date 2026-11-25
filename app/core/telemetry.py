"""텔레메트리 표준 형식. 모든 모델이 이 형식 하나만 읽는다.

입력은 팀 공통 형식 normalized_sample_v1 (data-collector 실측, data-generator 합성 모두 같음).
    - 1초에 한 줄, 셀 번호 1~4 (배열 순서 = 셀 1, 2, 3, 4)
    - 측정 못 한 값은 null + 품질 표시. 0으로 채우지 않는다 → 여기서는 NaN으로 바꾼다
합성 데이터에는 truth.jsonl(정답)과 manifest.json(파라미터)이 같이 있다. 정답은 라벨로만 쓰고 모델 입력으로 쓰지 않는다.

run 하나 = 끊김 없이 이어진 기록 하나. 형식:
    run_id, source, split          식별자, synthetic/measured_*, train/val/test
    t (T,)                         경과 시간 [s]
    ts (T,)                        측정 시각 (timestamp_utc, epoch 초). 없으면 NaN. 결과에 실제 시각을 붙일 때만 쓴다
    v (T,4)                       셀 전압 [V], 무효면 NaN
    i (T,)                         팩 전류 [A] (충전 +, 방전 -), 없으면 NaN
    temp (T,4)                     셀 온도 [°C], 무효면 NaN
    charge, discharge (T,)         Nano가 명령한 충·방전 상태
    trip (T,)                      ① 고정 임계값이 TRIP 상태인지
    label (T,4) 또는 None           셀별 정답 0 정상 / 1 내부저항 증가 / 2 누설 / 3 과열 (합성 데이터만)
    ambiguous (T,) 또는 None        라벨이 바뀌는 경계 근처라 평가에서 뺄 시점
    exclude (T,) 또는 None          센서·통신 고장 구간 (셀은 정상이지만 측정을 믿을 수 없음). 학습·오경보 계산에서 뺀다
    params                         합성 파라미터 (정전용량 등, ④ 검증용)
"""
import json
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

CLASSES = ["normal", "esr", "leak", "heat"]
CLASS_KO = {"normal": "정상", "esr": "내부저항 증가", "leak": "누설", "heat": "과열"}
N_CELLS = 4
SPLIT_FRACTIONS = (0.7, 0.15)   # train, val (나머지 test). run_id로 정해서 같은 run이 섞이지 않는다


def split_of(run_id: str) -> str:
    u = (zlib.crc32(run_id.encode()) % 10000) / 10000
    if u < SPLIT_FRACTIONS[0]:
        return "train"
    return "val" if u < SPLIT_FRACTIONS[0] + SPLIT_FRACTIONS[1] else "test"


def _arr(values, n=N_CELLS):
    if values is None:
        return [np.nan] * n
    return [np.nan if x is None else float(x) for x in values]


def _voltage_ok(rec) -> bool:
    return rec.get("voltage_quality", "VALID") == "VALID" and rec.get("record_status", "OK") == "OK"


def _label_from_truth(t) -> list[int]:
    out = []
    for k in range(N_CELLS):
        bit = 1 << k
        if t.get("target_esr_mask", 0) & bit:
            out.append(1)
        elif t.get("target_leak_mask", 0) & bit:
            out.append(2)
        elif t.get("target_heat_mask", 0) & bit:
            out.append(3)
        else:
            out.append(0)
    return out


def epoch_s(x) -> float:
    """ISO 8601 시각 → epoch 초. 없거나 읽을 수 없으면 NaN."""
    if not x:
        return np.nan
    try:
        t = datetime.fromisoformat(str(x).replace("Z", "+00:00"))
    except ValueError:
        return np.nan
    return (t if t.tzinfo else t.replace(tzinfo=timezone.utc)).timestamp()


def iso_at(run: dict, k: int) -> str | None:
    """run의 k번째 시점의 실제 시각 (UTC ISO 8601, ms). 시각이 없는 run이면 None."""
    ts = run.get("ts")
    if ts is None or not 0 <= k < len(ts) or not np.isfinite(ts[k]):
        return None
    return datetime.fromtimestamp(float(ts[k]), timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def from_records(records: list[dict], truth: list[dict] | None = None, run_id: str | None = None,
                 split: str | None = None, params: dict | None = None) -> dict:
    """normalized_sample_v1 레코드 목록 → run 하나."""
    records = [r for r in records if r.get("schema_version", "normalized_sample_v1") == "normalized_sample_v1"]
    if not records:
        raise ValueError("레코드가 없음")
    run_id = run_id or records[0].get("run_id", "run")
    t0 = records[0].get("t_sim_s")
    t = []
    for k, r in enumerate(records):
        if r.get("t_sim_s") is not None and t0 is not None:
            t.append(float(r["t_sim_s"]) - float(t0))
        else:
            t.append(float(k))
    v = np.array([_arr(r.get("cell_voltage_v")) if _voltage_ok(r) else [np.nan] * N_CELLS for r in records])
    temp = np.array([[x if q == "VALID" else np.nan for x, q in
                      zip(_arr(r.get("cell_temperature_c")), r.get("temperature_quality") or ["MISSING"] * N_CELLS)]
                     for r in records])
    cur = np.array([float(r["pack_current_a"]) if r.get("pack_current_a") is not None
                    and r.get("current_quality", "VALID") == "VALID" else np.nan for r in records])
    run = {
        "run_id": run_id,
        "source": records[0].get("source", ""),
        "split": split or split_of(run_id),
        "t": np.asarray(t),
        "ts": np.array([epoch_s(r.get("timestamp_utc")) for r in records], dtype=float),
        "v": v,
        "i": cur,
        "temp": temp,
        "charge": np.array([bool(r.get("charge_commanded")) for r in records]),
        "discharge": np.array([bool(r.get("discharge_commanded")) for r in records]),
        "trip": np.array([str(r.get("trip_reason", "NONE")) not in ("NONE", "0", "")
                          or str(r.get("controller_state", "")).startswith("TRIP") for r in records]),
        "label": None,
        "ambiguous": None,
        "exclude": None,
        "params": params or {},
    }
    if truth:
        by_t = {round(float(x["t_sim_s"])): x for x in truth}
        labels, amb, excl = [], [], []
        for r in records:
            x = by_t.get(round(float(r.get("t_sim_s", 0))))
            labels.append(_label_from_truth(x) if x else [0] * N_CELLS)
            amb.append(bool(x.get("label_ambiguous")) if x else True)
            excl.append(bool(x and (x.get("target_sensor_fault") or x.get("target_transport_fault")
                                    or x.get("target_i2c_fault"))))
        run["label"] = np.array(labels, dtype=int)
        run["ambiguous"] = np.array(amb)
        run["exclude"] = np.array(excl)
    return run


def usable(run: dict) -> np.ndarray:
    """학습·평가에 쓸 수 있는 시점 (센서·통신 고장 구간이 아님)."""
    return np.ones(len(run["t"]), bool) if run.get("exclude") is None else ~run["exclude"]


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_run(path: Path) -> dict:
    """합성 run 폴더(observations.jsonl, truth.jsonl, manifest.json) 또는 수집기 samples-*.jsonl 파일 하나."""
    path = Path(path)
    if path.is_file():
        return from_records(_read_jsonl(path), run_id=path.stem)
    obs = _read_jsonl(path / "observations.jsonl")
    truth = _read_jsonl(path / "truth.jsonl") if (path / "truth.jsonl").exists() else None
    params, run_id = {}, path.name
    if (path / "manifest.json").exists():
        m = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        run_id = m.get("run_id", run_id)
        params = {k: v.get("value") if isinstance(v, dict) else v for k, v in (m.get("parameters") or {}).items()}
        params["scenario_id"] = m.get("scenario_id")
        params["scenario_domain"] = m.get("scenario_domain")
    return from_records(obs, truth, run_id=run_id, params=params)


def load_runs(root: Path) -> list[dict]:
    """root 아래의 run을 모두 읽는다. 상태가 complete가 아닌 합성 run은 건너뛴다."""
    root = Path(root)
    runs = []
    for obs in sorted(root.rglob("observations.jsonl")):
        man = obs.parent / "manifest.json"
        if man.exists() and json.loads(man.read_text(encoding="utf-8")).get("status") not in (None, "complete"):
            continue
        runs.append(load_run(obs.parent))
    for f in sorted(root.rglob("samples-*.jsonl")):
        runs.append(load_run(f))
    return runs


def regime(charge: np.ndarray, discharge: np.ndarray) -> np.ndarray:
    """운전 상태: 0 휴지 / 1 충전 / 2 방전."""
    return np.where(charge, 1, np.where(discharge, 2, 0))


def is_normal_run(run: dict) -> bool:
    return run["label"] is not None and not run["label"].any()


def summary(runs: list[dict]) -> dict:
    out = {"runs": len(runs), "samples": int(sum(len(r["t"]) for r in runs)), "by_split": {}, "fault_samples": {}}
    for r in runs:
        out["by_split"][r["split"]] = out["by_split"].get(r["split"], 0) + 1
        if r["label"] is not None:
            for c, name in enumerate(CLASSES[1:], start=1):
                out["fault_samples"][name] = out["fault_samples"].get(name, 0) + int((r["label"] == c).sum())
    out["sources"] = sorted({r["source"] for r in runs})
    return out
