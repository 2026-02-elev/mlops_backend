"""실측 고장 데이터셋(cellguard_fault_dataset_*.jsonl.gz, 하드웨어 담당 2026-11-21)을 telemetry run 형식으로 읽는다.

엣지 v3가 리그에서 무작위 에피소드(약 3~5분)를 반복하며 고장을 명령으로 주입한 기록이다 (펌웨어 0.2.0, 셀 4.7 F).
정상 15%, 단일 고장 45%, 복합 고장 40% (2~3종을 동시에, 같은 셀 또는 다른 셀). 데이터 README가 형식과 규칙의 원본이다.

에피소드 하나 = run 하나
    분할은 데이터에 적힌 label.split을 그대로 쓴다 (에피소드 단위 시간 순서 70 / 15 / 15%).
    단계: session → baseline → charge → hold → 주입(stim_* / compound / esr_injection) → post → heat_cooldown
          → balance_top → drain → rest

라벨 (명령한 주입이고 실제 셀 고장을 검증한 값이 아니다)
    label_multi (T, 4, 3)  셀마다 ESR·LEAK·HEAT 켜짐 (label.active_faults). 한 셀에 고장이 여러 개일 수 있다
    label       (T, 4)     기존 정수 라벨 (0 정상, 1 esr, 2 leak, 3 heat). 한 셀에 여러 개면 HEAT > LEAK > ESR 하나로 줄인다
                           (③ softmax는 그런 창을 학습에서 뺀다)
    exclude                셀 균형(balance) 방전 중과 그 뒤 BALANCE_AFTER_S. 누설과 같은 스위치를 쓰는 정상 동작이라
                           학습과 오경보 계산에서 뺀다. 엣지는 자기가 균형 방전을 명령한 것을 안다
    ambiguous_cell (T, 4)  주입한 셀에서 첫 주입 이후, 주입이 꺼진 뒤의 post·cooldown·balance·drain·rest
                           (열과 전압 차가 남아 정상이라고도 고장이라고도 하기 어렵다. 데이터 README 6-3).
                           주입하지 않은 셀의 같은 구간은 정상이다 (충전 직후 자연 이완을 정상으로 배워야 오경보가 준다).
                           ③은 셀마다 이 값을 본다. ambiguous (T,)는 어느 셀이든 애매한 시점 (다른 코드 호환용)

부하 측정(loaded_sample)은 엣지 v3와 같은 규칙으로 직전 휴지 CGT와 짝짓는다
    (충전·방전 명령이 없고 전압이 유효한 CGT, Nano 시각 차 3초 이내). 라벨은 label.esr_cells
    (없으면 0, 셀 하나면 그 셀 1~4, 둘 이상이면 -1 = 복합. 부하 판정 학습·평가에서 뺀다).

입력에서 쓰면 안 되는 필드(정답 누설): fault_requested, esr/leak 명령 마스크, heater_pwm_command, controller_state,
고장 이름이 들어간 phase. 여기서는 마스크를 균형 구간 셀을 찾는 데만 쓰고(평가용 정답), 모델 입력에는 넣지 않는다.
충전·방전 명령은 ②③의 동작 상태 입력이다 (엣지가 자기 명령으로 안다).
"""
import gzip
import io
import json
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from app.core import telemetry

FAULTS = ("ESR", "LEAK", "HEAT")          # label_multi 순서 = edge_ref.classifier.FAULT_CLASSES (esr, leak, heat)
FAULT_INDEX = {f: i for i, f in enumerate(FAULTS)}
CLASS_OF = {"ESR": 1, "LEAK": 2, "HEAT": 3}
COLLAPSE_PRIORITY = ("HEAT", "LEAK", "ESR")
BALANCE_AFTER_S = 20.0
AFTER_PHASES = {"post", "heat_cooldown", "balance_top", "drain", "rest"}
REST_MAX_GAP_MS = 3000
SOURCE = "measured_fault_episodes"


def _iso_s(x) -> float | None:
    if not x:
        return None
    return datetime.fromisoformat(str(x).replace("Z", "+00:00")).timestamp()


def _open_records(path: Path) -> list[dict]:
    """zip(데이터 파일과 README) / .jsonl.gz / 그 둘이 있는 폴더."""
    path = Path(path)
    if path.is_dir():
        found = sorted(path.glob("cellguard_fault_dataset_*.jsonl.gz")) or sorted(path.glob("*.zip"))
        if not found:
            raise FileNotFoundError(f"{path}에 cellguard_fault_dataset_*.jsonl.gz가 없음")
        path = found[0]
    if path.suffix == ".zip":
        z = zipfile.ZipFile(path)
        name = next(n for n in z.namelist() if n.endswith(".jsonl.gz"))
        raw = io.BytesIO(z.read(name))
    else:
        raw = open(path, "rb")
    with gzip.open(raw, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def is_dataset(path) -> bool:
    path = Path(path)
    if path.is_dir():
        return any(path.glob("cellguard_fault_dataset_*.jsonl.gz"))
    if path.suffix == ".zip" and path.exists():
        return any(n.startswith("cellguard_fault_dataset_") for n in zipfile.ZipFile(path).namelist())
    return path.name.startswith("cellguard_fault_dataset_") and path.name.endswith(".jsonl.gz")


def _mask_cells(mask) -> list[int]:
    m = int(mask or 0)
    return [k for k in range(telemetry.N_CELLS) if m >> k & 1]


def _episode_run(recs: list[dict], start: dict | None, result: dict | None) -> dict:
    recs = sorted(recs, key=lambda r: (r.get("t_sim_s") or 0.0))
    lab0 = recs[0]["label"]
    run = telemetry.from_records(recs, run_id=lab0["episode_id"], split=lab0["split"])
    n = len(recs)
    multi = np.zeros((n, telemetry.N_CELLS, len(FAULTS)), dtype=np.uint8)
    balance = np.zeros((n, telemetry.N_CELLS), dtype=bool)
    for k, r in enumerate(recs):
        for a in r["label"].get("active_faults") or []:
            if a.get("type") in FAULT_INDEX and a.get("cell"):
                multi[k, int(a["cell"]) - 1, FAULT_INDEX[a["type"]]] = 1
        if r["label"].get("non_fault_actuation") == "balance":
            balance[k, _mask_cells(r.get("leak_command_mask"))] = True
    label = np.zeros((n, telemetry.N_CELLS), dtype=int)
    for f in reversed(COLLAPSE_PRIORITY):             # 뒤에 쓴 것이 이긴다 → HEAT가 가장 우선
        label[multi[:, :, FAULT_INDEX[f]] == 1] = CLASS_OF[f]
    t = run["t"]
    exclude = np.zeros(n, dtype=bool)
    bal_t = t[balance.any(axis=1)]
    if len(bal_t):
        j = np.searchsorted(bal_t, t, side="right") - 1          # 직전 균형 샘플
        exclude = (j >= 0) & (t - bal_t[np.clip(j, 0, None)] <= BALANCE_AFTER_S)
    phases = [r.get("phase") for r in recs]
    after = np.array([p in AFTER_PHASES for p in phases])
    amb_cell = np.zeros((n, telemetry.N_CELLS), dtype=bool)
    for c in range(telemetry.N_CELLS):
        on = multi[:, c].any(axis=1)
        if on.any():                                   # 주입한 셀만: 그 셀의 첫 주입 이후, 주입이 꺼진 뒤의 단계
            first = int(np.argmax(on))
            amb_cell[first:, c] = after[first:] & ~on[first:]
    ambiguous = amb_cell.any(axis=1)
    details = (result or {}).get("details") or {}
    run.update({
        "label": label, "label_multi": multi, "exclude": exclude, "ambiguous": ambiguous,
        "ambiguous_cell": amb_cell, "balance": balance,
        "phase": phases, "ts": np.array([_iso_s(r.get("timestamp_utc")) or np.nan for r in recs]),
        "nano": np.array([r.get("nano_millis") if r.get("nano_millis") is not None else -1 for r in recs], dtype=np.int64),
        "device_id": recs[0].get("device_id"), "pack_id": recs[0].get("pack_id"),
        "source": SOURCE if lab0["episode_shape"] == "none" else SOURCE + "_fault",
        "event_grace_s": 20.0,
        "params": {"episode_id": lab0["episode_id"], "episode_index": lab0.get("episode_index"),
                   "session_id": recs[0].get("run_id"), "episode_class": lab0["episode_class"],
                   "episode_shape": lab0["episode_shape"], "episode_fault_cells": lab0.get("episode_fault_cells"),
                   "plan": ((start or {}).get("details") or {}).get("faults"),
                   "target_mv": ((start or {}).get("details") or {}).get("target_mv"),
                   "applied": details.get("faults") or [], "edge_detections": details.get("detections") or [],
                   "edge_false_alarms": details.get("false_alarms") or [], "overlap": details.get("overlap"),
                   "firmware_version": recs[0].get("firmware_version"), "edge_version": recs[0].get("edge_version"),
                   "label_semantics": "commanded_experiment_condition_not_verified_physical_fault"},
    })
    return run


def _rest_ok(r: dict) -> bool:
    v = r.get("cell_voltage_v") or [None] * telemetry.N_CELLS
    return (not r.get("charge_commanded") and not r.get("discharge_commanded") and r.get("nano_millis") is not None
            and r.get("voltage_quality", "VALID") == "VALID" and all(x is not None and x > 0 for x in v))


def _load_tests(run: dict, recs: list[dict], loaded: list[dict]) -> list[dict]:
    """에피소드 안에서 부하 측정마다 직전 휴지 CGT를 붙인다 (엣지 AiEngine._loaded와 같은 규칙)."""
    recs = sorted(recs, key=lambda r: (r.get("t_sim_s") or 0.0))
    rest = [(int(r["nano_millis"]), k) for k, r in enumerate(recs) if _rest_ok(r)]
    if not rest:
        return []
    rest_ms = np.array([m for m, _ in rest])
    out = []
    for x in sorted(loaded, key=lambda d: (d.get("details") or {}).get("nano_ms") or 0):
        det = x.get("details") or {}
        mv, ms = det.get("cells_mv") or [], det.get("nano_ms")
        if det.get("direction") not in ("DISCHARGE", 2, "2") or len(mv) != 4 or ms is None:
            continue
        if any(m is None or not 0 < m < 10000 for m in mv):
            continue
        j = int(np.searchsorted(rest_ms, int(ms), side="right")) - 1
        if j < 0 or int(ms) - rest_ms[j] > REST_MAX_GAP_MS:
            continue
        k = rest[j][1]
        cells = sorted(int(c) for c in (x["label"].get("esr_cells") or []))
        label = 0 if not cells else (cells[0] if len(cells) == 1 else -1)
        out.append({"session_id": run["params"]["session_id"], "cycle_id": run["run_id"], "episode_id": run["run_id"],
                    "split": run["split"], "phase": det.get("phase"), "label": label, "esr_cells": cells,
                    "v_rest": [float(v) for v in run["v"][k]], "v_load": [m / 1000.0 for m in mv],
                    "rest_gap_ms": int(int(ms) - rest_ms[j]), "rest_index": k,
                    "t": float(run["t"][k] + (int(ms) - rest_ms[j]) / 1000.0)})
    return out


def read(path) -> dict:
    """{"runs": 에피소드 run 목록, "load_tests": 부하 측정 쌍, "meta": 데이터 첫 줄, "summary": 개요}."""
    recs = _open_records(Path(path))
    meta = recs[0] if recs and recs[0].get("record_type") == "meta" else {}
    tel, loaded = defaultdict(list), defaultdict(list)
    starts, results = {}, {}
    for r in recs:
        rt, lab = r.get("record_type"), r.get("label") or {}
        eid = lab.get("episode_id")
        if rt == "telemetry" and eid:
            tel[eid].append(r)
        elif rt == "loaded_sample" and eid:
            loaded[eid].append(r)
        elif rt == "episode_start" and eid:
            starts[eid] = r
        elif rt == "episode_result" and eid:
            results[eid] = r
    runs, tests = [], []
    for eid in sorted(tel, key=lambda e: tel[e][0]["label"].get("episode_index") or 0):
        if len(tel[eid]) < 30:
            continue
        run = _episode_run(tel[eid], starts.get(eid), results.get(eid))
        runs.append(run)
        tests += _load_tests(run, tel[eid], loaded.get(eid, []))
    by_split = defaultdict(int)
    for r in runs:
        by_split[r["split"]] += 1
    return {"runs": runs, "load_tests": tests, "meta": meta,
            "summary": {"episodes": len(runs), "by_split": dict(by_split), "records": len(recs),
                        "telemetry": sum(len(v) for v in tel.values()), "load_tests": len(tests),
                        "classes": {c: sum(1 for r in runs if r["params"]["episode_class"] == c)
                                    for c in sorted({r["params"]["episode_class"] for r in runs})}}}
