"""AI 학습용 합성 시나리오 설정 만들기. 팀 생성기(data-generator, cg-sim)에 넣을 YAML을 만든다.

팀 예제 설정(examples/example_scenarios.yaml)은 기능 확인용이라 run이 27개뿐이다.
여기서는 같은 회로 파라미터를 그대로 쓰고, 시나리오만 무작위로 많이 만든다.
    정상 / 내부저항 증가(ESR) / 누설(LEAK) / 과열(HEAT) run을 비율대로
    고장 셀, 시작 시각, 지속 시간, 초기 전압, 충전·휴지·방전 길이를 run마다 무작위로
    셀 정전용량은 셀마다 조금씩 다르게 고정 (실제 리그처럼 팩 하나). --vary-cells면 run마다 새로 뽑는다
    (run마다 다른 팩이 되므로 ②처럼 그 팩의 정상 데이터로 맞추는 모델에는 더 어려운 조건)

온도 센서
    as_built  지금 회로 그대로. 상온에서 온도가 포화돼 null이라 과열 run을 만들 수 없다 (펌웨어가 HEAT 거부)
    revised   가상으로 고친 온도 분압 회로. 모든 run을 simulation_only로 만들고 온도가 유효하다 (과열 포함)
    → 과열 판정은 온도 센서 수정이 전제다 (SAD 10.4). 기본값은 revised.

실행 (cg-sim이 설치된 곳, 예: RTX 3090 PC):
    python scripts/make_synthetic_config.py --base ../data-generator/examples/example_scenarios.yaml \
        --out synth_ml.yaml --runs 400 --seed 1
    cg-sim validate-config --config synth_ml.yaml
    cg-sim generate --config synth_ml.yaml --out data/telemetry/synth_ml --no-emit-uart
"""
import argparse
import random

import yaml

FAMILY = {"normal": "N-04", "esr": "F-01", "leak": "F-03", "heat": "F-04"}   # 생성기의 시나리오 패밀리 접두
SAMPLING = {
    "capacitance_f": {"dist": "normal", "mean": 5.0, "sd": 0.2, "clip": [4.3, 5.7]},
    "basic_esr_ohm": {"dist": "uniform", "low": 0.03, "high": 0.08},
    "bleed_resistance_ohm": {"dist": "normal", "mean": 1000.0, "sd": 10.0},
}


def _cycle(rng, t0=0):
    """휴지 → 충전 → 휴지 → 방전 → 휴지. (동작 목록, 구간 표, 끝 시각)."""
    r1 = rng.randint(10, 60)
    c = rng.randint(40, 120)
    r2 = rng.randint(20, 80)
    d = rng.randint(10, 40)
    r3 = rng.randint(30, 90)
    a = t0 + r1
    acts = [{"t_s": a, "type": "CHARGE", "enable": True},
            {"t_s": a + c, "type": "CHARGE", "enable": False},
            {"t_s": a + c + r2, "type": "DISCHARGE", "enable": True},
            {"t_s": a + c + r2 + d, "type": "DISCHARGE", "enable": False}]
    phases = {"charge": (a, a + c), "discharge": (a + c + r2, a + c + r2 + d)}
    return acts, phases, a + c + r2 + d + r3


def _dur(rng, lo, hi, avail):
    """[lo, hi]에서 고르되 run이 끝나기 전에 끝나게 한다."""
    hi = max(5, min(hi, avail))
    return rng.randint(min(lo, hi), hi)


def scenario(rng, idx, kind, sensor, vary_cells=False):
    cell = rng.randint(1, 4)
    v0 = round(rng.uniform(0.3, 1.15), 3)    # 팩 4.80 V 정상 한계 아래에서 시작
    acts, phases, end = _cycle(rng)
    if kind == "leak":                       # 누설은 휴지 중 기울기로 보이니 쉬는 시간을 길게
        end += rng.randint(150, 400)
    duration = int(end)
    actions = [{"t_s": 0, "type": "ARM"}] + acts
    sc = {"id": f"{FAMILY[kind]}_ml{idx:04d}_{kind}",
          "description": f"AI 학습용 무작위 {kind} run (cell {cell if kind != 'normal' else '-'})",
          "duration_s": duration,
          "initial_voltage_v": [round(v0 + rng.uniform(-0.02, 0.02), 3) for _ in range(4)],
          "tags": ["ml", kind]}
    if vary_cells:
        sc["param_sampling"] = SAMPLING
    if kind == "esr":                        # 충전이나 방전 구간을 덮도록 (전류가 흘러야 보인다)
        ph = phases[rng.choice(["charge", "discharge"])]
        start = max(1, ph[0] - rng.randint(0, 15))
        actions.append({"t_s": start, "type": "ESR", "cell_id": cell, "enable": True,
                        "duration_s": _dur(rng, ph[1] - start + 5, duration, duration - start - 2)})
    elif kind == "leak":
        start = rng.randint(10, 120)
        actions.append({"t_s": start, "type": "LEAK", "cell_id": cell, "enable": True,
                        "duration_s": _dur(rng, 150, duration, duration - start - 2)})
        sc["params"] = {"g_opto": round(rng.uniform(0.5, 1.0), 3)}   # 포토커플러 이득 편차 → 누설 세기 다양화
    elif kind == "heat":
        start = rng.randint(10, 100)
        actions.append({"t_s": start, "type": "HEAT", "cell_id": cell, "pwm": rng.choice([64, 96, 128]),
                        "duration_s": _dur(rng, 100, 250, duration - start - 2)})
    sc["actions"] = sorted(actions, key=lambda a: a["t_s"])
    if sensor == "revised":
        sc["scenario_domain"] = "simulation_only"
        sc["hardware_operable"] = False
        sc["simulation_override"] = {"sensor_revision": "revised_divider_2p5v",
                                     "virtual_heater_safety_model_enabled": kind == "heat"}
    return sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="팀 예제 설정 (회로 파라미터를 그대로 가져옴)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", type=int, default=400)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sensor", choices=["revised", "as_built"], default="revised")
    ap.add_argument("--mix", default="normal:0.4,esr:0.2,leak:0.2,heat:0.2")
    ap.add_argument("--vary-cells", action="store_true", help="run마다 셀 정전용량을 새로 뽑는다 (팩이 매번 다름)")
    a = ap.parse_args()
    with open(a.base, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    pack_rng = random.Random(a.seed + 1000)
    cfg["pack"]["capacitance_f"] = [round(min(5.6, max(4.4, pack_rng.gauss(5.0, 0.2))), 3) for _ in range(4)]
    mix = {k: float(v) for k, v in (p.split(":") for p in a.mix.split(","))}
    if a.sensor == "as_built":
        mix.pop("heat", None)
    rng = random.Random(a.seed)
    kinds = [k for k, w in mix.items() for _ in range(round(w / sum(mix.values()) * a.runs))]
    rng.shuffle(kinds)
    cfg["seed"] = a.seed
    cfg["scenarios"] = [scenario(rng, i, k, a.sensor, a.vary_cells) for i, k in enumerate(kinds)]
    cfg["assumptions"] = list(cfg.get("assumptions") or []) + [
        f"AI training set generated by mlops_backend/scripts/make_synthetic_config.py "
        f"(sensor={a.sensor}, cells={'varied per run' if a.vary_cells else cfg['pack']['capacitance_f']})"]
    with open(a.out, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    counts = {k: kinds.count(k) for k in mix}
    print(f"{a.out}: {len(kinds)} runs {counts}, 합계 {sum(s['duration_s'] for s in cfg['scenarios'])} s")


if __name__ == "__main__":
    main()
