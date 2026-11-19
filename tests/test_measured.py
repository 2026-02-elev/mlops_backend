"""실측 번들 읽기, 부하 측정 ESR 판정, 짧은 창 설정 확인 (서버·PyTorch 없이).
실행: python -m pytest -q -p no:cacheprovider tests/test_measured.py"""
import csv
import json

import numpy as np
import pytest

from app.core import measured
from app.edge_ref.load_check import LoadEsrCheck, relative_drop_mv
from app.pipelines import classifier, events, load_esr, residual

S1 = "run-20261101T000000Z-aaaa"
RNG = np.random.default_rng(0)


def _rec(session, k, cycle, scen, phase, v, fr=None, charge=False):
    return {"schema_version": "normalized_sample_v1", "run_id": session, "device_id": "pi", "pack_id": "p",
            "sample_id": f"{session}:sample:{k}", "t_sim_s": float(k), "nano_millis": 1000 * k, "nano_boot_epoch": 0,
            "cycle_id": cycle, "scenario_id": scen, "phase": phase, "source": "measured_normal",
            "cell_voltage_v": [round(float(x), 3) for x in v], "voltage_quality": "VALID", "record_status": "OK",
            "cell_temperature_c": [23.0, 23.0, 23.0, 23.0], "temperature_quality": ["VALID"] * 4,
            "pack_current_a": None, "current_quality": "INA219_UNAVAILABLE",
            "charge_commanded": charge, "discharge_commanded": False, "trip_reason": "NONE", "controller_state": "READY",
            "fault_requested": fr or {"type": "NONE", "cell_id": None, "active": False}}


def _session(session, k0=0):
    """control cycle 40줄, leak cycle 40줄(셀 2에 10~19 주입, 20~29 post), 짧은 cycle 5줄."""
    recs, labels = [], []
    k = k0
    for cycle, scen in ((1, "control"), (2, "leak"), (3, "control")):
        n = 5 if cycle == 3 else 40
        v = np.full(4, 0.5)
        for j in range(n):
            phase, fr = "baseline_before_perturbation", None
            if scen == "leak" and 10 <= j < 20:
                phase, fr = "leak_injection", {"type": "LEAK", "cell_id": 2, "active": True}
                v[1] -= 0.002
            elif scen == "leak" and 20 <= j < 30:
                phase = "post_perturbation"
            r = _rec(session, k, cycle, scen, phase, v + RNG.normal(0, 0.0005, 4), fr)
            recs.append(r)
            eligible = not (scen == "control" and j == 3)
            labels.append({"sample_id": r["sample_id"], "run_id": session, "training_eligible": str(eligible).lower(),
                           "phase_result": "COMPLETED", "phase_censored": "false", "phase": phase,
                           "injection_type": fr["type"] if fr else "NONE", "injection_active": str(bool(fr)).lower(),
                           "cell_id": fr["cell_id"] if fr else ""})
            k += 1
    recs[5]["cell_voltage_v"][0] = 0.0          # 전압 0 → 제외
    return recs, labels


def _write_bundle(tmp_path, with_labels=True):
    recs, labels = _session(S1)
    with open(tmp_path / "all_observations.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    if with_labels:
        with open(tmp_path / "ai_training_labels.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(labels[0]))
            w.writeheader()
            w.writerows(labels)
    return tmp_path


@pytest.mark.parametrize("with_labels", [True, False])
def test_bundle_splits_cycles_and_maps_commanded_labels(tmp_path, with_labels):
    b = measured.read_bundle(_write_bundle(tmp_path, with_labels))
    runs = b["runs"]
    assert [r["run_id"] for r in runs] == [f"{S1}#c1", f"{S1}#c2"]            # 5줄짜리 cycle은 버린다
    ctrl, leak = runs
    assert not ctrl["label"].any()                                            # control cycle = 정상 run
    assert (leak["label"][10:20, 1] == 2).all() and leak["label"].sum() == 20
    assert leak["ambiguous"][20:30].all() and not leak["ambiguous"][:20].any() and not ctrl["ambiguous"].any()
    assert ctrl["exclude"][5]                                                 # 전압 0
    assert ctrl["exclude"][3] == with_labels                                  # 라벨 CSV의 training_eligible=false
    assert leak["event_grace_s"] == measured.EVENT_GRACE_S
    assert leak["source"] == "measured_fault_injection"


def test_sessions_split_in_time_order():
    s = measured.assign_splits({"run-3": 20, "run-1": 60, "run-2": 20})
    assert s == {"run-1": "train", "run-2": "val", "run-3": "test"}
    # 실제 Gateway 확인에서 나온 경우: 비율만으로는 train, train, test가 되어 val이 비고 게이트가 승격하지 않았다
    s = measured.assign_splits({"run-1": 2988, "run-2": 1710, "run-3": 789})
    assert s == {"run-1": "train", "run-2": "val", "run-3": "test"}
    assert set(measured.assign_splits({"run-1": 50, "run-2": 50}).values()) == {"train"}   # 세션 둘은 그대로


def test_event_grace_extends_detection_after_short_injection():
    run = {"run_id": "r", "t": np.arange(40.0), "label": np.zeros((40, 4), int)}
    run["label"][10:13, 0] = 2
    alarm = np.zeros((40, 4), bool)
    alarm[20, 0] = True
    ev = events.fault_events(run)[0]
    assert events.detect(run, alarm, ev) is None
    assert events.detect({**run, "event_grace_s": 10.0}, alarm, ev) == 10.0


def _load_pair(session, ms, cycle, phase, esr_cell, extra_drop):
    v_rest = 0.5 + RNG.normal(0, 0.003, 4)
    drop = 0.05 + RNG.normal(0, 0.002, 4)
    if esr_cell:
        drop[esr_cell - 1] += extra_drop
    rest = _rec(session, ms // 1000, cycle, "esr", "baseline_between_loads", v_rest)
    loaded = {"run_id": session, "nano_sample_ms": ms + 400, "cycle_id": cycle, "phase": phase,
              "training_eligible": True, "phase_result": "COMPLETED", "phase_censored": False,
              "experiment_context": {"nano_boot_epoch": 0}, "requested": {"esr_cell": esr_cell},
              "cell_voltage_v": (v_rest - drop).tolist(), "cell_value_status": ["REPORTED"] * 4}
    return rest, loaded


def test_load_esr_detects_extra_drop_on_the_right_cell():
    sessions = {"run-a": "train", "run-b": "val", "run-c": "test"}
    records, loaded = [], []
    ms = 10_000
    for s in sessions:
        for c in range(30):
            for phase, cell in (("control_load", None), ("esr_injection", c % 4 + 1)):
                r, x = _load_pair(s, ms, c, phase, cell, 0.06)
                records.append(r)
                loaded.append(x)
                ms += 5000
    tests = measured.load_tests(loaded, records, sessions)
    assert len(tests) == len(loaded) and {t["label"] for t in tests} == {0, 1, 2, 3, 4}
    assert all(t["rest_gap_ms"] == 400 for t in tests)
    out = load_esr.train_on(tests)
    te = out["metrics"]["test"]
    assert te["event_recall"] == 1.0 and te["cell_identification"] == 1.0 and te["false_alarm_rate"] == 0.0
    # 엣지 기준 구현과 테스트 벡터가 같은 값을 낸다
    chk = LoadEsrCheck(out["model"])
    for step in out["extra_files"]["test_vectors.json"]["steps"][:5]:
        z = chk.check(step["input"]["v_rest"], step["input"]["v_load"])["z"]
        assert np.allclose(z, step["expected"]["z"], atol=1e-6)


def test_relative_drop_is_zero_when_all_cells_drop_equally():
    assert np.allclose(relative_drop_mv([0.5] * 4, [0.45] * 4), 0.0)


def test_temp_rise_ignores_constant_offset_and_sees_heating():
    from app.edge_ref.residual import ResidualScorer
    n = 300
    temp = np.full((n, 4), 23.0) + RNG.normal(0, 0.02, (n, 4))
    temp[:, 0] += 0.5                                   # 셀 1은 원래 0.5°C 높다 (level 방식이면 계속 점수가 높음)
    temp[200:230, 2] += np.linspace(0, 0.6, 30)         # 셀 3을 30초 동안 0.6°C 가열
    model = {"coef": np.zeros((4, 4, 3)).tolist(), "residual_std_mv": [[3.0] * 4] * 4, "ewma_lambda": 0.02,
             "threshold": 4.0, "temp_mode": "rise", "temp_std_c": [0.03] * 4,
             "temp_base_lambda": residual.TEMP_BASE_LAMBDA, "temp_fast_lambda": residual.TEMP_FAST_LAMBDA}
    sc = ResidualScorer(model)
    st = np.array([sc.update({"t": float(k), "v": np.full(4, 0.5), "i": np.nan, "temp": temp[k],
                              "charge": False, "discharge": False})["score_t"] for k in range(n)])
    assert st[:200].max() < 4
    assert st[215:235, 2].max() > 8 and st[215:235, [0, 1, 3]].max() < 4


def test_target_recall_counts_only_assigned_faults():
    summ = {"esr": {"events": 4, "detected": 0}, "leak": {"events": 2, "detected": 0},
            "heat": {"events": 4, "detected": 4}, "all": {"recall": 0.4}}
    assert residual.target_recall(summ) == 0.4
    assert residual.target_recall(summ, ["heat"]) == 1.0


def test_residual_fit_rise_mode_fields(tmp_path):
    runs = measured.read_bundle(_write_bundle(tmp_path))["runs"]
    m = residual.fit([r for r in runs if not r["label"].any()], [], False, temp_mode="rise")
    assert m["temp_mode"] == "rise" and len(m["temp_std_c"]) == 4 and m["temp_offset_c"] is None


def test_short_classifier_windows_on_measured_runs(tmp_path):
    runs = measured.read_bundle(_write_bundle(tmp_path))["runs"]
    model = residual.fit([r for r in runs if not r["label"].any()], [], False)
    X, y, meta = classifier.windows(runs[1], model, stride=1, window_s=20, min_since_onset_s=5)
    assert X.shape[1] == len(classifier.FEATURES)
    assert (y == 2).any()                                    # 12초 주입도 20초 창에서 라벨이 남는다
    ends = [e for _, e, _ in meta]
    assert min(ends) == 19 and not any(20 <= e < 25 for e in ends)   # 주입 직후 애매한 구간 끝 창은 뺀다
