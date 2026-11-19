"""부하 측정 ESR 판정 학습·평가 (부하 측정 쌍, app/core/measured.py load_tests).

데이터: 실측 번들(scripts/train_all.py) 또는 Gateway export의 diagnostics(POST /train/load_esr, DATA_SOURCE=gateway).

순서
  1. train의 정상 부하(control_load)로 셀별 상대 강하의 평균·표준편차를 구한다
  2. 임계값 = max(MIN_THRESHOLD, val 정상 부하 최대 z × THRESHOLD_MARGIN)  (② 잔차와 같은 규칙)
  3. test에서 정상 부하 오경보율, ESR 주입 측정의 대상 셀 탐지율, 이벤트(cycle) 단위 탐지율과 셀 식별 정확도를 낸다
ESR 셀이 둘 이상인 부하(복합 고장, 라벨 -1)는 학습·평가에 쓰지 않는다.
"""
import numpy as np

from app.core import data_client
from app.edge_ref.load_check import LoadEsrCheck, relative_drop_mv

MIN_THRESHOLD = 4.0
THRESHOLD_MARGIN = 1.2
MIN_STD_MV = 2.0
N_TEST_VECTORS = 40


def _rel(tests):
    return np.array([relative_drop_mv(t["v_rest"], t["v_load"]) for t in tests]).reshape(-1, 4)


def fit(train_normal: list[dict]) -> dict:
    if len(train_normal) < 10:
        raise ValueError(f"정상 부하 측정이 부족함 ({len(train_normal)}개)")
    R = _rel(train_normal)
    return {"type": "load_esr_check", "rel_drop_mean_mv": R.mean(axis=0).round(4).tolist(),
            "rel_drop_std_mv": np.maximum(R.std(axis=0), MIN_STD_MV).round(4).tolist(), "threshold": MIN_THRESHOLD}


def evaluate(model: dict, tests: list[dict]) -> dict:
    chk = LoadEsrCheck(model)
    res = [chk.check(t["v_rest"], t["v_load"]) for t in tests]
    normal = [r for t, r in zip(tests, res) if t["label"] == 0]
    fault = [(t, r) for t, r in zip(tests, res) if t["label"] > 0]
    events = {}
    for t, r in fault:
        key = (t["session_id"], t["cycle_id"], t["label"])
        e = events.setdefault(key, {"hit": False, "zsum": np.zeros(4)})
        e["hit"] |= bool(r["alarm"][t["label"] - 1])
        e["zsum"] += r["z"]
    ident = [int(np.argmax(e["zsum"])) + 1 == key[2] for key, e in events.items()]
    return {
        "normal_loads": len(normal),
        "false_alarm_rate": round(float(np.mean([r["alarm"].any() for r in normal])), 4) if normal else None,
        "esr_loads": len(fault),
        "load_recall": round(float(np.mean([r["alarm"][t["label"] - 1] for t, r in fault])), 3) if fault else None,
        "wrong_cell_alarms": int(sum(bool(np.delete(r["alarm"], t["label"] - 1).any()) for t, r in fault)),
        "events": len(events),
        "event_recall": round(float(np.mean([e["hit"] for e in events.values()])), 3) if events else None,
        "cell_identification": round(float(np.mean(ident)), 3) if ident else None,
        "fault_z_median": round(float(np.median([r["z"][t["label"] - 1] for t, r in fault])), 2) if fault else None,
        "normal_z_max": round(float(max(r["z"].max() for r in normal)), 2) if normal else None,
    }


def test_vectors(model: dict, tests: list[dict]) -> dict:
    chk = LoadEsrCheck(model)
    steps = []
    for t in tests[:N_TEST_VECTORS]:
        o = chk.check(t["v_rest"], t["v_load"])
        steps.append({"input": {"v_rest": t["v_rest"], "v_load": t["v_load"]},
                      "expected": {"z": o["z"].round(10).tolist(), "alarm": o["alarm"].astype(int).tolist()}})
    return {"description": "엣지 자체 확인용. check(v_rest, v_load)의 z와 alarm을 비교한다",
            "reference": "app/edge_ref/load_check.py", "tolerance": 1e-6, "steps": steps}


def train_on(tests: list[dict]) -> dict:
    by = {s: [t for t in tests if t["split"] == s] for s in ("train", "val", "test")}
    normal = {s: [t for t in v if t["label"] == 0] for s, v in by.items()}
    model = fit(normal["train"])
    cal = normal["val"] or normal["train"]
    zmax = float(max(LoadEsrCheck(model).check(t["v_rest"], t["v_load"])["z"].max() for t in cal))
    model["threshold"] = round(max(MIN_THRESHOLD, THRESHOLD_MARGIN * zmax), 3)
    val, test = evaluate(model, by["val"]), evaluate(model, by["test"] or by["val"])
    metrics = {"val_event_recall": val["event_recall"], "val_false_alarm_rate": val["false_alarm_rate"],
               "val": val, "test": test, "n_tests": {s: len(v) for s, v in by.items()}}
    return {"model": model, "metrics": metrics,
            "input_spec": {"cells": 4, "record": "CGP 부하 측정 + 직전 휴지 CGT", "channels": ["v_rest", "v_load"]},
            "data_range": {"load_tests": len(tests), "sources": ["measured_fault_injection", "measured_normal"]},
            "extra_files": {"test_vectors.json": test_vectors(model, by["test"] or by["val"] or by["train"])}}


def train(params: dict) -> dict:
    """서버 학습 (POST /train/load_esr). DATA_SOURCE=gateway에서 부하 측정 쌍을 받아 학습한다."""
    tests = data_client.load_tests(params.get("pack_id", "pack-01"), params.get("start"), params.get("end"))
    return train_on(tests)
