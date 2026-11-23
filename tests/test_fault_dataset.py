"""실측 복합 고장 데이터셋 읽기(core/fault_dataset.py)와 엣지 판정 재생·채점(core/edge_replay.py).
데이터 README와 같은 형식의 작은 가짜 데이터셋을 만들어 확인한다.
실행: python -m pytest -q -p no:cacheprovider tests/test_fault_dataset.py"""
import gzip
import json

import numpy as np
import pytest

from app.core import edge_replay, fault_dataset

EP = {"none": "edge-r1:e00001", "leakheat": "edge-r1:e00002", "esr": "edge-r1:e00003"}
SPLIT = {"none": "train", "leakheat": "val", "esr": "test"}
CLS = {"none": "NONE", "leakheat": "HEAT+LEAK", "esr": "ESR"}


def _tel(ep, k, phase, active=(), balance_mask=0, v=None, charge=False, discharge=False, nano0=0):
    lab = {"episode_id": EP[ep], "episode_index": list(EP).index(ep), "split": SPLIT[ep], "episode_class": CLS[ep],
           "episode_shape": "none" if ep == "none" else ("compound" if ep == "leakheat" else "single"),
           "episode_fault_cells": [] if ep == "none" else [2], "sample_class": "NONE",
           "active_faults": [{"type": f, "cell": c} for f, c in active],
           "non_fault_actuation": "balance" if balance_mask else None}
    return {"record_type": "telemetry", "schema_version": "normalized_sample_v1", "run_id": "edge-r1", "device_id": "pi",
            "pack_id": "pack-01", "timestamp_utc": f"2026-11-18T07:{10 + list(EP).index(ep) * 5 + k // 60:02d}:{k % 60:02d}.000Z",
            "t_sim_s": 1000.0 * list(EP).index(ep) + k, "nano_millis": nano0 + 1000 * k, "telemetry_seq": k,
            "cell_voltage_v": v or [0.6, 0.6, 0.6, 0.6], "cell_temperature_c": [22.0] * 4,
            "temperature_quality": ["VALID"] * 4, "voltage_quality": "VALID", "pack_current_a": None,
            "charge_commanded": charge, "discharge_commanded": discharge, "leak_command_mask": balance_mask,
            "phase": phase, "label": lab}


def _loaded(ep, k_ms, mv, esr_cells, nano0=0):
    return {"record_type": "loaded_sample", "kind": "LOADED_SAMPLE",
            "details": {"phase": "esr_injection", "nano_ms": nano0 + k_ms, "direction": "DISCHARGE",
                        "esr_mask": sum(1 << (c - 1) for c in esr_cells), "cells_mv": mv},
            "label": {"episode_id": EP[ep], "split": SPLIT[ep], "episode_class": CLS[ep], "esr_cells": esr_cells}}


def _result(ep, faults, detections):
    return {"record_type": "episode_result", "details": {"faults": faults, "detections": detections,
                                                          "false_alarms": [d for d in detections if d["match"] == "none"]},
            "label": {"episode_id": EP[ep], "split": SPLIT[ep], "episode_class": CLS[ep]}}


def _write(path):
    recs = [{"record_type": "meta", "episodes": 3}]
    # 정상: 60~69초 셀 3 균형 방전
    recs += [_tel("none", k, "balance_top" if 60 <= k < 70 else "baseline", balance_mask=4 if 60 <= k < 70 else 0)
             for k in range(120)]
    # 같은 셀(2)에 누설+과열 40~59초, 그 뒤 post
    recs += [_tel("leakheat", k, "compound" if 40 <= k < 60 else ("post" if k >= 60 else "baseline"),
                  active=[("LEAK", 2), ("HEAT", 2)] if 40 <= k < 60 else []) for k in range(120)]
    # ESR 셀 2: 부하 측정 4번 (50초 정상 기준 펄스, 60·70초 ESR, 80초 측정 실패)
    nano = 500_000
    recs += [_tel("esr", k, "esr_injection" if 50 <= k <= 80 else "baseline", nano0=nano,
                  discharge=k in (51, 61, 71), active=[("ESR", 2)] if k in (61, 71) else []) for k in range(120)]
    recs += [_loaded("esr", 50_400, [550, 550, 550, 550], [], nano),
             _loaded("esr", 60_400, [550, 500, 550, 550], [2], nano),
             _loaded("esr", 70_400, [550, 500, 550, 550], [2], nano),
             _loaded("esr", 80_400, [550, -32768, 550, 550], [2], nano),
             _loaded("esr", 95_000, [550, 500, 550, 550], [2], nano)]   # 같은 시각의 휴지 CGT와 짝 (차 0 ms)
    recs += [_result("leakheat", [{"type": "LEAK", "cell": 2, "detected": True, "model": "classifier"},
                                  {"type": "HEAT", "cell": 2, "detected": False}],
                     [{"model": "classifier", "type": "LEAK", "cell": 2, "match": "injected", "t_s": 50.0},
                      {"model": "classifier", "type": "LEAK", "cell": 4, "match": "none", "t_s": 90.0}]),
             _result("none", [], [{"model": "classifier", "type": "LEAK", "cell": 3, "match": "balance", "t_s": 65.0}]),
             _result("esr", [{"type": "ESR", "cell": 2, "detected": True, "pulses": 2}], [])]
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    return path


@pytest.fixture()
def ds(tmp_path):
    return fault_dataset.read(_write(tmp_path / "cellguard_fault_dataset_test.jsonl.gz"))


def _run(ds, key):
    return next(r for r in ds["runs"] if r["run_id"] == EP[key])


def test_reads_episodes_with_multi_labels_balance_and_ambiguous(ds, tmp_path):
    assert fault_dataset.is_dataset(tmp_path / "cellguard_fault_dataset_test.jsonl.gz")
    assert ds["summary"]["episodes"] == 3 and {r["split"] for r in ds["runs"]} == {"train", "val", "test"}
    lh = _run(ds, "leakheat")
    assert lh["label_multi"][45, 1].tolist() == [0, 1, 1] and lh["label_multi"][45, [0, 2, 3]].sum() == 0
    assert lh["label"][45, 1] == 3 and lh["label"][45].sum() == 3        # 한 셀 복합 → 정수 라벨은 HEAT 하나
    assert lh["ambiguous"][60:].all() and not lh["ambiguous"][:60].any()   # 주입 뒤 post는 애매
    assert lh["ambiguous_cell"][70, 1] and not lh["ambiguous_cell"][70, [0, 2, 3]].any()   # 주입한 셀만
    nn = _run(ds, "none")
    assert nn["balance"][65, 2] and not nn["balance"][65, [0, 1, 3]].any()
    assert nn["exclude"][60:90].all() and not nn["exclude"][91:].any() and not nn["exclude"][:60].any()
    assert nn["params"]["episode_class"] == "NONE" and not nn["label"].any()


def test_load_tests_pair_with_previous_rest_sample(ds):
    tests = [t for t in ds["load_tests"] if t["episode_id"] == EP["esr"]]
    assert [t["label"] for t in tests] == [0, 2, 2, 2]                    # 측정 실패(-32768) 1건은 뺀다
    first = tests[0]
    assert first["rest_gap_ms"] == 400 and first["split"] == "test" and first["v_load"] == [0.55] * 4
    assert tests[1]["rest_index"] == 60 and abs(tests[1]["t"] - 60.4) < 1e-6   # 방전 명령 중인 61초 CGT는 휴지가 아님


def test_detector_rules_match_edge_v3():
    det = edge_replay.Detector()
    out = {"alarm": np.array([True, False, False, False]), "score_t": np.array([5.0, 0, 0, 0]),
           "score_v": np.array([1.0, 0, 0, 0])}
    got = [det.residual(out, float(t)) for t in range(3)]
    assert got[0] == got[1] == [] and got[2][0]["type"] == "HEAT"          # 3번 연속에 확정
    low = {"probs": np.array([[0.5, 0, 0.5, 0]] * 4), "label": ["leak", "normal", "normal", "normal"]}
    assert sum(len(det.classifier(low, float(t), False)) for t in range(5)) == 0   # 확률 0.6 미만은 보고 안 함
    multi = {"labels": [["leak", "heat"], [], [], []]}
    ev = [e for t in range(3) for e in det.classifier(multi, float(t), True)]
    assert sorted(e["type"] for e in ev) == ["HEAT", "LEAK"]               # 멀티레이블은 고장마다 따로 확정
    esr = {"valid": True, "alarm": np.array([False, True, False, False])}
    assert len(det.load_esr(esr, 0.0)) == 1 and det.load_esr(esr, 30.0) == [] and len(det.load_esr(esr, 100.0)) == 1


def test_scoring_injected_balance_and_false_alarm(ds):
    run, tests = _run(ds, "leakheat"), []
    gts = edge_replay.ground_truth(run, tests)
    dets = [{"t": 45.0, "model": "classifier", "cell": 2, "type": "LEAK"},
            {"t": 150.0, "model": "classifier", "cell": 2, "type": "LEAK"},     # 끝나고 60초가 넘음 → 오경보
            {"t": 50.0, "model": "residual", "cell": 2, "type": "ANOMALY"}]
    s = edge_replay.score_episode(run, dets, gts)
    assert [d["match"] for d in dets] == ["injected", "none", "injected"]
    assert all(f["detected"] for f in s["faults"])                         # 과열은 ANOMALY로 인정 (엣지 규칙)
    assert s["pred"] == "LEAK" and len(s["false_alarms"]) == 1
    nn = _run(ds, "none")
    bal = [{"t": 70.0, "model": "classifier", "cell": 3, "type": "LEAK"}]
    assert edge_replay.score_episode(nn, bal, edge_replay.ground_truth(nn, []))["pred"] == "NONE"
    assert bal[0]["match"] == "balance"


def test_edge_log_and_summary(ds):
    m = edge_replay.evaluate_edge_log(ds["runs"], "val")
    assert m["by_type"]["LEAK"]["recall"] == 1.0 and m["by_type"]["HEAT"]["recall"] == 0.0
    assert m["false_alarms"] == 1
    assert m["episode_accuracy"] == 0.0                                    # 정답 HEAT+LEAK, 예측 LEAK
    assert edge_replay.class_name(["LEAK", "ESR", "ANOMALY"]) == "ESR+LEAK"
    assert edge_replay.evaluate_edge_log(ds["runs"], "train")["none_episodes_with_false_alarm"] == "0/1"


def test_replay_runs_models_end_to_end(ds):
    load_model = {"rel_drop_mean_mv": [0.0] * 4, "rel_drop_std_mv": [2.0] * 4, "threshold": 4.0}
    m = edge_replay.evaluate(ds["runs"], ds["load_tests"], {"load_esr": load_model}, "test")
    assert m["by_type"]["ESR"]["recall"] == 1.0 and m["false_alarms"] == 0 and m["episode_accuracy"] == 1.0


def test_classifier_windows_use_multi_labels(ds):
    from app.pipelines import classifier, residual
    lh = _run(ds, "leakheat")
    nn = _run(ds, "none")
    res = residual.fit([nn], [nn], use_current=False, temp_mode="rise")
    Xs, ys, ms = classifier.windows(lh, res, stride=1, window_s=20, min_since_onset_s=5)
    Xm, ym, mm = classifier.windows(lh, res, stride=1, window_s=20, min_since_onset_s=5, multi=True)
    assert ym.shape[1] == 3 and (ym.sum(axis=1) == 2).any()                # 같은 셀 누설+과열 창
    assert not any(k == 1 and 40 <= e < 60 for _, e, k in ms)              # softmax는 그 창을 뺀다
    assert any(k == 0 and e >= 70 for _, e, k in mm) and not any(k == 1 and e >= 70 for _, e, k in mm)  # post는 주입 셀만 뺀다
    assert classifier.window_counts(ym)["two_or_more"] == int((ym.sum(axis=1) >= 2).sum())
    assert classifier.as_multihot(np.array([0, 2])).tolist() == [[0, 0, 0], [0, 1, 0]]
    assert classifier.label_cooccurrence([lh])["timesteps_with_two_or_more_faults_on_one_cell"] == 20


def test_threshold_tuning_on_replay(ds):
    """확률이 0.7인 가짜 멀티레이블 ③: 임계값 0.5는 정상 에피소드에서 오경보, 0.75 이상이면 조용하다."""
    from app.edge_ref import classifier as edge_clf

    class Fixed:
        def __init__(self, model):
            pass

        def update(self, step):
            p = np.zeros((4, 3))
            p[2, 1] = 0.7 if step["t"] > 30 else 0.0
            return {"probs": p, "labels": []}

    model = {"classes": ["esr", "leak", "heat"], "thresholds": {"esr": 0.5, "leak": 0.5, "heat": 0.5}}
    orig = edge_replay.FaultClassifier
    edge_replay.FaultClassifier = Fixed
    try:
        thr, sel = edge_replay.tune_multilabel_thresholds(ds["runs"], ds["load_tests"], {"classifier": model}, "train")
    finally:
        edge_replay.FaultClassifier = orig
    assert thr["leak"] > 0.7 and sel["chosen"]["false_alarms"] == 0 and thr["esr"] == 0.5
    assert edge_clf.FAULT_CLASSES == ("esr", "leak", "heat")
