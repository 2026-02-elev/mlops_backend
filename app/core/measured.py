"""실측 번들(수집기 export, 2026-11-10~)을 telemetry run 형식으로 읽는다.

번들 폴더에 있는 파일
    all_observations.jsonl          모든 CGT 1초 샘플 (normalized_sample_v1, 중단·제외 구간 포함)
    ai_training_labels.csv          sample_id별 실험 라벨과 학습 적격성 (없으면 레코드의 fault_requested로 대신)
    all_loaded_observations.jsonl   부하 중 CGP 셀 전압 (별도 측정 영역, ESR 판정용)

라벨 규칙 (AI_DATASET_README.md를 따른다)
    - 라벨은 "명령한 주입"이다 (injection_type, cell_id, injection_active). 실제 셀 고장을 검증한 값이 아니다.
    - 제외(exclude): training_eligible이 아니거나 phase가 완료되지 않았거나(censored·aborted),
      셀 전압이 0 이하·누락인 샘플. 학습과 오경보 계산에서 뺀다.
    - 애매(ambiguous): 주입이 끝난 뒤 post_perturbation, cooldown. 과열 뒤 온도가 남아 있고 누설 뒤 전압 차이가 남아 있어서
      정상이라고도 고장이라고도 하기 어렵다. ③ 창 라벨과 ⑥ 평가에서 뺀다.
    - 이벤트 탐지는 주입 구간이 끝난 뒤 EVENT_GRACE_S까지 인정한다 (주입이 8~60초로 짧기 때문).

run 나누기
    실험 세션(run_id) 하나에 control, esr, leak, heat cycle이 번갈아 들어 있다. cycle 하나를 run 하나로 만든다.
    control cycle은 정상 run, 주입이 있는 cycle은 고장 run이 되어 ②의 "정상 run으로 학습, 고장 run으로 평가" 구조를 그대로 쓴다.
    분할은 세션 단위 시간 순서다 (세션 시작 지점의 누적 샘플 비율이 60% 전이면 train, 80% 전이면 val, 나머지 test).
    같은 세션의 cycle은 같은 분할이다. 2026-11-10 번들은 train 65% / val 16% / test 20%가 된다.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from app.core import telemetry

CLASS_OF = {"ESR": 1, "LEAK": 2, "HEAT": 3}
AFTER_PHASES = {"post_perturbation", "cooldown"}
SPLIT_BOUNDS = (0.60, 0.80)
MIN_CYCLE_SAMPLES = 30
EVENT_GRACE_S = 20.0
REST_MAX_GAP_MS = 3000        # 부하 측정 직전 휴지 CGT를 찾을 때 허용하는 최대 시간 차
# 라벨 CSV가 없을 때(Gateway export) 학습에서 뺄 준비 단계. 번들 라벨 CSV에서 training_eligible=false였던 phase
NON_EXPERIMENT_PHASES = {"voltage_conditioning", "conditioning_passive_wait", "startup_spread_wait"}
INVALID_MV = -32768           # 엣지 v3가 측정 실패 셀에 넣는 값


def is_bundle(path) -> bool:
    return (Path(path) / "all_observations.jsonl").exists()


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _read_labels(path: Path) -> dict[str, dict]:
    f = path / "ai_training_labels.csv"
    if not f.exists():
        return {}
    with open(f, encoding="utf-8", newline="") as fh:
        return {row["sample_id"]: row for row in csv.DictReader(fh)}


def _true(x) -> bool:
    return str(x).strip().lower() == "true"


def _int_or_none(x):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None


def incomplete_phases(diagnostics: list[dict]) -> set[tuple]:
    """diagnostics의 experiment_phase 기록 → 끝내 COMPLETED가 되지 못한 (run_id, phase_index) 집합 (중단·미완료).
    라벨 CSV의 phase_result·phase_censored 대신 Gateway export에서 쓴다."""
    last = {}
    for d in sorted(diagnostics, key=lambda d: str(d.get("occurred_at") or "")):
        if d.get("kind") != "experiment_phase":
            continue
        det = d.get("details") or {}
        if det.get("phase_index") is not None:
            last[(d.get("run_id"), det["phase_index"])] = det.get("state")
    return {k for k, state in last.items() if state != "COMPLETED"}


def _phase_of(rec: dict):
    ctx = rec.get("experiment_context") or {}
    return rec.get("phase") or (rec.get("details") or {}).get("phase") or ctx.get("phase"), ctx.get("phase_index")


def sample_label(rec: dict, row: dict | None, incomplete: set | None = None) -> dict:
    """샘플 하나의 (적격 여부, 클래스, 대상 셀 0~3 또는 None).
    라벨 CSV가 없으면 레코드의 fault_requested로 라벨을, record_status·준비 단계·미완료 phase로 제외를 정한다."""
    if row is not None:
        eligible = (_true(row.get("training_eligible")) and row.get("phase_result") == "COMPLETED"
                    and not _true(row.get("phase_censored")))
        itype = row.get("injection_type") or "NONE"
        active = _true(row.get("injection_active"))
        cell = _int_or_none(row.get("cell_id"))
    else:
        fr = rec.get("fault_requested") or {}
        phase, phase_index = _phase_of(rec)
        eligible = (rec.get("record_status", "OK") == "OK" and phase not in NON_EXPERIMENT_PHASES
                    and (rec.get("run_id"), phase_index) not in (incomplete or set()))
        itype, active, cell = fr.get("type") or "NONE", bool(fr.get("active")), fr.get("cell_id")
    v = rec.get("cell_voltage_v") or [None] * telemetry.N_CELLS
    if any(x is None or x <= 0 for x in v):
        eligible = False
    cls = CLASS_OF.get(itype, 0) if active else 0
    return {"eligible": eligible, "cls": cls, "cell": (cell - 1) if cls and cell else None}


def assign_splits(counts: dict[str, int]) -> dict[str, str]:
    """세션 run_id(시각이 들어 있어 정렬하면 시간 순) → 분할. 세션 시작 지점의 누적 샘플 비율로 정한다.
    세션이 몇 개 안 되면(Gateway에 막 쌓이기 시작했을 때) 비율만으로는 val이 비어 게이트가 판정을 못 하므로,
    세션이 3개 이상인데 val이 없으면 마지막 train 세션을 val로 돌린다."""
    total = sum(counts.values()) or 1
    out, acc = {}, 0
    for rid in sorted(counts):
        frac = acc / total
        out[rid] = "train" if frac < SPLIT_BOUNDS[0] else "val" if frac < SPLIT_BOUNDS[1] else "test"
        acc += counts[rid]
    train = [r for r, s in out.items() if s == "train"]
    if len(out) >= 3 and "val" not in out.values() and len(train) >= 2:
        out[train[-1]] = "val"
    return out


def _cycle_run(recs: list[dict], labs: list[dict], session: str, cycle, split: str) -> dict:
    run = telemetry.from_records(recs, run_id=f"{session}#c{cycle}", split=split)
    n = len(recs)
    label = np.zeros((n, telemetry.N_CELLS), dtype=int)
    exclude = np.zeros(n, dtype=bool)
    for k, lab in enumerate(labs):
        exclude[k] = not lab["eligible"]
        if lab["eligible"] and lab["cls"] and lab["cell"] is not None:   # 제외 구간의 주입은 이벤트로 세지 않는다
            label[k, lab["cell"]] = lab["cls"]
    phases = [r.get("phase") for r in recs]
    has_fault = bool(label.any())
    ambiguous = np.array([has_fault and p in AFTER_PHASES for p in phases])
    scen = next((r.get("scenario_id") for r in recs if r.get("scenario_id")), None)
    run.update({"label": label, "exclude": exclude, "ambiguous": ambiguous, "device_id": recs[0].get("device_id"),
                "pack_id": recs[0].get("pack_id"),
                "source": "measured_fault_injection" if has_fault else recs[0].get("source", "measured_normal"),
                "event_grace_s": EVENT_GRACE_S,
                "params": {"session_id": session, "cycle_id": cycle, "scenario_id": scen,
                           "hardware_revision": recs[0].get("hardware_revision"),
                           "firmware_version": recs[0].get("firmware_version"),
                           "label_semantics": "commanded_experiment_condition_not_verified_physical_fault"}})
    return run


def _rest_index(records: list[dict]) -> dict[str, dict]:
    """세션별 휴지 CGT (nano 시각 오름차순): 부하 측정 직전의 기준 전압을 찾는 데 쓴다."""
    by = defaultdict(list)
    for r in records:
        v = r.get("cell_voltage_v") or [None] * 4
        if (r.get("charge_commanded") or r.get("discharge_commanded") or r.get("nano_millis") is None
                or r.get("voltage_quality") != "VALID" or any(x is None or x <= 0 for x in v)):
            continue
        by[(r["run_id"], r.get("nano_boot_epoch", 0))].append((int(r["nano_millis"]), v))
    out = {}
    for key, rows in by.items():
        rows.sort(key=lambda x: x[0])
        out[key] = {"ms": np.array([m for m, _ in rows]), "v": np.array([v for _, v in rows], dtype=float)}
    return out


def _load_label(x: dict) -> int:
    """부하 측정의 정답 셀. esr_injection phase의 요청 셀(번들) → Nano ESR 출력 마스크(엣지 v3) 순으로 본다.
    0 = ESR 없음, 1~4 = 그 셀, -1 = ESR 셀이 둘 이상 (복합 고장, 판정기 학습·평가에서 뺀다)."""
    esr_cell = (x.get("requested") or {}).get("esr_cell")
    if x.get("phase") == "esr_injection" and esr_cell:
        return int(esr_cell)
    mask = int(x.get("esr_command_mask") or 0)
    cells = [k + 1 for k in range(4) if mask >> k & 1]
    return cells[0] if len(cells) == 1 else (-1 if cells else 0)


def loaded_from_diagnostics(diagnostics: list[dict], incomplete: set | None = None) -> list[dict]:
    """Gateway export의 diagnostics(diagnostic_record_v1) 중 LOADED_SAMPLE → load_tests가 읽는 부하 측정 형식.
    수집기 1.3.3(phase·요청 셀이 최상위·experiment_context)과 엣지 v3(details에 phase·esr_mask) 둘 다 읽는다.
    방전 부하만 쓰고, 준비 단계·미완료 phase·측정 실패 셀이 있으면 학습에서 뺀다."""
    out = []
    for d in diagnostics:
        if d.get("kind") != "LOADED_SAMPLE":
            continue
        det, ctx = d.get("details") or {}, d.get("experiment_context") or {}
        if (det.get("direction_name") or det.get("direction")) not in ("DISCHARGE", 2, "2"):
            continue
        mv = det.get("cells_mv") or []
        if len(mv) != 4:
            continue
        phase, phase_index = _phase_of(d)
        ok = [m is not None and m != INVALID_MV and 0 < m < 10000 for m in mv]
        out.append({
            "run_id": d.get("run_id"), "nano_sample_ms": det.get("nano_ms"), "phase": phase,
            "cycle_id": d.get("cycle_id", det.get("cycle_id")),
            "training_eligible": phase not in NON_EXPERIMENT_PHASES
            and (d.get("run_id"), phase_index) not in (incomplete or set()),
            "phase_result": "COMPLETED", "phase_censored": False,
            "experiment_context": {"nano_boot_epoch": ctx.get("nano_boot_epoch", 0)},
            "requested": ctx.get("requested") or {}, "esr_command_mask": det.get("esr_mask", 0),
            "cell_voltage_v": [m / 1000.0 if good else None for m, good in zip(mv, ok)],
            "cell_value_status": ["REPORTED" if good else "INVALID" for good in ok],
        })
    return out


def load_tests(loaded: list[dict], records: list[dict], splits: dict[str, str]) -> list[dict]:
    """부하 중 측정(CGP)마다 직전 휴지 전압을 붙인다. ESR은 부하가 걸릴 때만 보이므로 이 쌍으로 판정한다.
    라벨: _load_label (요청 ESR 셀 또는 ESR 출력 마스크, ESR이 없으면 0, ESR 셀이 둘 이상이면 -1)."""
    rest = _rest_index(records)
    out = []
    for x in loaded:
        if not (x.get("training_eligible") and x.get("phase_result") == "COMPLETED" and not x.get("phase_censored")):
            continue
        v = x.get("cell_voltage_v") or [None] * 4
        if any(a is None or a <= 0 for a in v) or any(s != "REPORTED" for s in x.get("cell_value_status") or ["?"]):
            continue
        epoch = (x.get("experiment_context") or {}).get("nano_boot_epoch", 0)
        idx = rest.get((x["run_id"], epoch))
        ms = x.get("nano_sample_ms")
        if idx is None or ms is None:
            continue
        j = int(np.searchsorted(idx["ms"], int(ms), side="right")) - 1
        if j < 0 or int(ms) - idx["ms"][j] > REST_MAX_GAP_MS:
            continue
        label = _load_label(x)
        out.append({"session_id": x["run_id"], "split": splits.get(x["run_id"], "train"), "cycle_id": x.get("cycle_id"),
                    "phase": x.get("phase"), "label": label, "v_rest": idx["v"][j].tolist(),
                    "v_load": [float(a) for a in v], "rest_gap_ms": int(int(ms) - idx["ms"][j])})
    return out


def runs_from_records(records: list[dict], labels: dict | None = None,
                      incomplete: set | None = None) -> tuple[list[dict], dict[str, str]]:
    """normalized_sample_v1 레코드 목록 → (cycle run 목록, 세션별 분할). 파일 번들과 Gateway export가 같이 쓴다.
    labels(sample_id → 라벨 CSV 행)가 없으면 레코드의 fault_requested와 record_status로 라벨·제외를 정한다.
    incomplete: incomplete_phases()가 낸 미완료 phase (Gateway export의 diagnostics에서)."""
    labels = labels or {}
    records = [r for r in records if r.get("schema_version") == "normalized_sample_v1"]
    by_session = defaultdict(list)
    for r in records:
        by_session[r["run_id"]].append(r)
    splits = assign_splits({k: len(v) for k, v in by_session.items()})
    runs = []
    for session in sorted(by_session):
        recs = sorted(by_session[session], key=lambda r: (r.get("nano_boot_epoch", 0), r.get("t_sim_s") or 0.0))
        start = 0
        for k in range(1, len(recs) + 1):
            if k < len(recs) and recs[k].get("cycle_id") == recs[start].get("cycle_id"):
                continue
            chunk = recs[start:k]
            start = k
            if len(chunk) < MIN_CYCLE_SAMPLES:
                continue
            labs = [sample_label(r, labels.get(r.get("sample_id")), incomplete) for r in chunk]
            runs.append(_cycle_run(chunk, labs, session, chunk[0].get("cycle_id"), splits[session]))
    return runs, splits


def read_bundle(path) -> dict:
    """{"runs": cycle run 목록, "load_tests": 부하 측정 쌍 목록, "summary": 개요}."""
    path = Path(path)
    records = [r for r in _read_jsonl(path / "all_observations.jsonl")
               if r.get("schema_version") == "normalized_sample_v1"]
    labels = _read_labels(path)
    runs, splits = runs_from_records(records, labels)
    by_session = splits

    loaded_path = path / "all_loaded_observations.jsonl"
    tests = load_tests(_read_jsonl(loaded_path), records, splits) if loaded_path.exists() else []
    return {"runs": runs, "load_tests": tests,
            "summary": {"sessions": len(by_session), "splits": splits, "records": len(records),
                        "labels_csv": bool(labels)}}


def load_runs(path) -> list[dict]:
    return read_bundle(path)["runs"]
