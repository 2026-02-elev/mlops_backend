"""DATA_SOURCE=demo용 작은 가짜 데이터. 테스트와 시연에서 파이프라인이 끝까지 도는지만 확인한다.

모델 평가에는 쓰지 않는다. 평가는 팀 합성 데이터 생성기(data-generator)의 결과로 한다 (docs/AI_MODELS.md).

리그 구성을 단순하게 흉내 낸다: 5F 슈퍼커패시터 4직렬, 셀마다 1kΩ 상시 방전 저항,
5V에서 22Ω으로 충전, 10Ω으로 방전, 고장은 내부저항 +0.47Ω / 누설 220Ω / 셀 가열.
출력은 normalized_sample_v1 레코드와 정답(truth) 레코드라서 실제 데이터와 같은 경로(telemetry.from_records)로 읽힌다.
"""
import numpy as np

from app.core import telemetry

DT = 0.2            # 물리 계산 간격 [s]
SAMPLE_EVERY = 5    # 1초마다 기록
V_SUPPLY, R_CHARGE, R_DISCHARGE, R_BLEED = 5.0, 22.0, 10.0, 1000.0
R_LEAK, ESR_FAULT = 220.0, 0.47


def _schedule(rng, duration):
    """(시작, 끝, 상태) 목록. 상태 0 휴지 / 1 충전 / 2 방전."""
    segs, t, state = [], 0, 0
    while t < duration:
        length = int(rng.integers(20, 60)) if state == 0 else int(rng.integers(25, 70))
        segs.append((t, min(duration, t + length), state))
        t += length
        state = {0: int(rng.choice([1, 2])), 1: 0, 2: 0}[state]
    return segs


def simulate(seed: int, kind: str = "normal", duration: int = 400, current_sensor: bool = True,
             run_id: str | None = None) -> tuple[list[dict], list[dict]]:
    rng = np.random.default_rng(seed)
    cap = 5.0 * (1 + rng.normal(0, 0.03, 4))
    esr = 0.05 * (1 + rng.normal(0, 0.1, 4))
    vcap = np.full(4, rng.uniform(0.6, 1.2)) + rng.normal(0, 0.005, 4)
    temp = np.full(4, 25.0)
    fault_cell = int(rng.integers(0, 4))
    onset = int(rng.integers(80, duration - 120)) if kind != "normal" else duration + 1
    offset = duration + 1
    segs = _schedule(rng, duration)
    run_id = run_id or f"demo-{kind}-{seed}"
    obs, truth = [], []
    n_steps = int(duration / DT)
    for step in range(n_steps):
        t = step * DT
        state = next(s for a, b, s in segs if a <= t < b)
        active = onset <= t < offset
        leak = np.zeros(4); esr_now = esr.copy(); heat = np.zeros(4)
        if active and kind == "leak":
            leak[fault_cell] = 1.0
        if active and kind == "esr":
            esr_now[fault_cell] += ESR_FAULT
        if active and kind == "heat":
            heat[fault_cell] = 1.0
        if state == 1 and vcap.max() >= 1.55:
            state = 0
        if state == 2 and vcap.min() <= 0.35:
            state = 0
        vpack = vcap.sum()
        if state == 1:
            i = (V_SUPPLY - vpack) / (R_CHARGE + esr_now.sum())
        elif state == 2:
            i = -vpack / (R_DISCHARGE + esr_now.sum())
        else:
            i = 0.0
        vcap = vcap + (i - vcap / R_BLEED - leak * vcap / R_LEAK) / cap * DT
        temp = temp + ((25.0 + 25.0 * heat) - temp) / 60.0 * DT
        if step % SAMPLE_EVERY:
            continue
        vterm = vcap + esr_now * i
        meas = np.round((vterm + rng.normal(0, 0.0015, 4)) / 0.005) * 0.005
        ts = round(t, 3)
        obs.append({
            "schema_version": "normalized_sample_v1", "source": "synthetic", "run_id": run_id,
            "pack_id": "pack-01", "t_sim_s": ts, "record_status": "OK", "voltage_quality": "VALID",
            "cell_voltage_v": [round(float(x), 4) for x in meas],
            "pack_current_a": round(float(i + rng.normal(0, 0.0005)), 4) if current_sensor else None,
            "current_quality": "VALID" if current_sensor else "INA219_UNAVAILABLE",
            "cell_temperature_c": [round(float(x + rng.normal(0, 0.05)), 2) for x in temp],
            "temperature_quality": ["VALID"] * 4,
            "charge_commanded": state == 1, "discharge_commanded": state == 2,
            "trip_reason": "NONE", "controller_state": "ACTIVE" if state else "ARMED",
        })
        bit = 1 << fault_cell
        truth.append({
            "t_sim_s": ts,
            "target_esr_mask": bit if active and kind == "esr" else 0,
            "target_leak_mask": bit if active and kind == "leak" else 0,
            "target_heat_mask": bit if active and kind == "heat" else 0,
            "label_ambiguous": abs(t - onset) <= 1.0,
        })
    return obs, truth


def runs(seed: int = 0, n_per_kind: int = 6, duration: int = 400, current_sensor: bool = True) -> list[dict]:
    """정상 + 고장 3종 run 목록. split은 run 순서로 고정한다 (train 4 : val 1 : test 1)."""
    out = []
    for k, kind in enumerate(["normal", "esr", "leak", "heat"]):
        for j in range(n_per_kind):
            s = seed * 1000 + k * 100 + j
            obs, truth = simulate(s, kind, duration, current_sensor)
            split = "val" if j == n_per_kind - 2 else "test" if j == n_per_kind - 1 else "train"
            out.append(telemetry.from_records(obs, truth, run_id=f"demo-{kind}-{s}", split=split))
    return out
