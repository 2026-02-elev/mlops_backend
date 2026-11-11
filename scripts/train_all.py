"""AI 모델 한 번에 학습·평가 (RTX 3090 PC 등 오프라인용). 서버 API 없이 바로 돈다.

    python -m scripts.train_all --data data/telemetry/synth_ml --out reports
    python -m scripts.train_all --data ... --register --promote      # MODEL_DIR 저장소에 등록, 게이트 통과 시 운영 승격

하는 일
    ② 잔차 + EWMA 학습, 고장 종류별 탐지율·지연, 오경보율. 같은 이벤트에서 ① 고정 임계값(TRIP) 탐지율도 같이
    ③ 고장 분류기 학습 (PyTorch, GPU 있으면 GPU), 창 단위 F1·혼동행렬, 이벤트 단위 정확도
    ⑥ 오토인코더 학습 (PyTorch), AUROC·오경보율·고장 종류별 탐지율
    ④ 열화 추정 정확도 (합성 데이터의 실제 정전용량과 비교)
    결과는 reports/<시각>/report.md, report.json

실측 번들(all_observations.jsonl이 있는 폴더, app/core/measured.py)도 그대로 받는다.
    python -m scripts.train_all --data data/measured/2026-11-10 --out reports
    실측이면 ③⑥ 창을 20초·간격 1초로 바꾸고(주입이 8~60초로 짧음), 부하 측정 ESR 판정과 ④ 반복성을 같이 낸다
"""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from app.core import gate, measured, registry, telemetry
from app.core.telemetry import CLASS_KO, CLASSES
from app.pipelines import anomaly, classifier, degradation, load_esr, residual

MEASURED_WINDOW = {"window_s": 20, "stride_s": 1, "min_since_onset_s": 5, "event_onset_s": 5}
SYNTH_WINDOW = {"window_s": classifier.WINDOW_S, "stride_s": classifier.STRIDE_S,
                "min_since_onset_s": classifier.MIN_SINCE_ONSET_S, "event_onset_s": 30}
# 실측 기본값: ② 온도는 상승 점수이고 과열을 맡는다 (내부저항 증가는 부하 측정 판정, 누설은 ③),
# ③ 클래스 가중치는 제곱근, ⑥ 온도 채널도 창 시작 대비 (docs/results/2026-11-11_measured.md 참고)
MEASURED_OPTS = {"temp_mode": "rise", "class_weight": "sqrt", "temp_from_start": True, "residual_targets": ["heat"]}
SYNTH_OPTS = {"temp_mode": "level", "class_weight": "balanced", "temp_from_start": False, "residual_targets": None}


def _fmt(x, pct=False):
    if x is None:
        return "-"
    return f"{100 * x:.1f}%" if pct else (f"{x:.3f}" if isinstance(x, float) else str(x))


def report_md(info: dict) -> str:
    L = [f"# CellGuard AI 학습 결과 ({info['created_at']})", ""]
    d = info["data"]
    L += [f"- 데이터: `{info['data_path']}` — run {d['runs']}개, 샘플 {d['samples']}개, 출처 {', '.join(d['sources'])}",
          f"- 분할(run 단위): {d['by_split']}",
          f"- 고장 샘플 수: {d['fault_samples']}",
          f"- 팩 전류 입력: {'사용' if info['use_current'] else '사용 안 함 (INA219 미확보 기준)'}",
          f"- ② 팩 보정: {info.get('pack_normalized_desc', '사용 안 함')}", ""]
    if "synthetic" in d["sources"]:
        L += ["> 합성 데이터 결과다. 실측이 아니므로 성능으로 소개하지 않고, 방법과 파이프라인 확인용으로 쓴다.", ""]
    if info.get("measured"):
        m = info["measured"]
        L += [f"- 실측 번들: 세션 {m['sessions']}개, CGT {m['records']}건 → cycle run {d['runs']}개 "
              f"(control cycle = 정상 run, 주입 cycle = 고장 run), 부하 측정 쌍 {m['load_tests']}개",
              f"- 세션 분할(시간 순): {m['split_sessions']}",
              f"- ③⑥ 창: {info['window']}, 설정: {info['options']}", "",
              "> 실측(리그 1대, 팩 1개). 라벨은 수집기가 명령한 고장 주입이고 실제 셀 고장을 검증한 라벨이 아니다 "
              "(physical_fault_verified=false). 전류(INA219) 없음, 전압 교정 NOMINAL.", ""]
    r = info["residual"]["metrics"]
    t = r["test"]
    L += ["## ② 잔차 + EWMA (① 고정 임계값과 비교)", "",
          f"선택된 λ = {info['residual']['model']['ewma_lambda']}, 느린 λ = {info['residual']['model']['ewma_lambda_slow']}, "
          f"임계값 = {info['residual']['model']['threshold']}, "
          f"test 정상 run 오경보 = 시간당 {t['false_alarms_per_h']}회", "",
          "| 고장 | 이벤트 | ② 탐지율 | ② 평균 지연(초) | ① TRIP 탐지율 |", "| --- | --- | --- | --- | --- |"]
    for c in CLASSES[1:]:
        a, b = t["residual"][c], t["baseline_trip"][c]
        delay = "-" if a["mean_delay_s"] is None else f"{a['mean_delay_s']:.1f}"
        L.append(f"| {CLASS_KO[c]} | {a['events']} | {_fmt(a['recall'], True)} | {delay} | {_fmt(b['recall'], True)} |")
    if r.get("pack_calibration"):
        L += ["", f"팩 보정: {r['pack_calibration']}"]
    L += ["", f"λ 선택 과정: {r['lambda_search']}", ""]
    if "classifier" in info:
        c = info["classifier"]["metrics"]
        L += ["## ③ 고장 분류기", "",
              f"test 매크로 F1 = {_fmt(c['test']['macro_f1'] if c['test'] else None)}, "
              f"정확도 = {_fmt(c['test']['accuracy'] if c['test'] else None)}, 학습 {c['train_info']}", "",
              "| 클래스 | 창 수 | 재현율 | 정밀도 | 이벤트 정확도 |", "| --- | --- | --- | --- | --- |"]
        for k in CLASSES:
            pc = c["test"]["per_class"][k] if c["test"] else {}
            ev = c["test_events"].get(k, {}) if k != "normal" else {}
            L.append(f"| {CLASS_KO[k]} | {pc.get('support', '-')} | {_fmt(pc.get('recall'), True)} | "
                     f"{_fmt(pc.get('precision'), True)} | {_fmt(ev.get('accuracy'), True) if ev else '-'} |")
        if c["test"]:
            L += ["", "혼동행렬 (행 = 정답, 열 = 예측, 순서 " + " / ".join(CLASS_KO[k] for k in CLASSES) + ")", "", "```"]
            L += ["  ".join(f"{v:6d}" for v in row) for row in c["test"]["confusion"]]
            L += ["```"]
        L.append("")
    if "anomaly" in info:
        a = info["anomaly"]["metrics"]
        te = a["test"] or {}
        L += ["## ⑥ 오토인코더", "",
              f"임계값 = {a['threshold']}, test AUROC = {_fmt(te.get('auroc'))}, "
              f"정상 창 오경보율 = {_fmt(te.get('false_positive_rate'), True)}, 학습 {a['train_info']}", "",
              "| 고장 | 창 탐지율 |", "| --- | --- |"]
        for k in CLASSES[1:]:
            L.append(f"| {CLASS_KO[k]} | {_fmt(te.get('recall_' + k), True)} |")
        L.append("")
    if "load_esr" in info:
        lm = info["load_esr"]["metrics"]
        te = lm["test"]
        L += ["## 부하 측정 내부저항 판정 (CGP 부하 전압 - 직전 휴지 전압)", "",
              f"임계값 = {info['load_esr']['model']['threshold']}, 부하 측정 쌍 {lm['n_tests']}", "",
              "| 항목 | test |", "| --- | --- |",
              f"| 정상 부하 측정 수 | {te['normal_loads']} |",
              f"| 정상 부하 오경보율 | {_fmt(te['false_alarm_rate'], True)} |",
              f"| 내부저항 주입 측정 수 | {te['esr_loads']} |",
              f"| 측정 단위 탐지율 (대상 셀) | {_fmt(te['load_recall'], True)} |",
              f"| 이벤트(cycle) 단위 탐지율 | {_fmt(te['event_recall'], True)} ({te['events']}개) |",
              f"| 셀 식별 정확도 | {_fmt(te['cell_identification'], True)} |",
              f"| 다른 셀 경보 | {te['wrong_cell_alarms']} |",
              f"| z 중앙값 (주입 셀) / 정상 최대 z | {te['fault_z_median']} / {te['normal_z_max']} |", ""]
    g = info["degradation"]
    L += ["## ④ 열화 추정", "",
          f"구간×셀 {g['segments_x_cells']}개, 상대 정전용량 평균 절대 오차 = {_fmt(g['rel_capacitance_mae'])}, "
          f"절대 정전용량 평균 오차 = {g['abs_capacitance_mape_pct'] if g['abs_capacitance_mape_pct'] is not None else '-'}%", ""]
    if info.get("degradation_repeatability"):
        rp = info["degradation_repeatability"]
        L += [f"실측에는 정답 정전용량이 없어서, 정상 구간마다 같은 셀의 상대 정전용량이 얼마나 같게 나오는지(반복성)를 본다. "
              f"구간 {rp['segments']}개", "", "| 셀 | 상대 정전용량 중앙값 | 사분위 범위 | 표준편차 |", "| --- | --- | --- | --- |"]
        for c in rp["cells"]:
            L.append(f"| {c['cell']} | {c['median']} | {c['iqr']} | {c['std']} |")
        L.append("")
    if info.get("registered"):
        L += ["## 저장소 등록", ""] + [f"- {k}: {v}" for k, v in info["registered"].items()] + [""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="normalized_sample_v1 run 폴더들이 있는 경로 (cg-sim generate 출력)")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--use-current", action="store_true", help="②③에 팩 전류 입력 사용 (INA219 있는 경우)")
    ap.add_argument("--pack-normalized", action="store_true", help="② 팩 보정 모델로 학습 (리그마다 보정값과 함께 씀)")
    ap.add_argument("--calibration-mode", choices=["estimated", "oracle"], default="estimated",
                    help="팩 보정을 데이터로 추정(estimated)할지, 합성 데이터의 실제 정전용량(oracle, 상한선)으로 할지")
    ap.add_argument("--skip", default="", help="건너뛸 모델 (예: classifier,anomaly,load_esr)")
    ap.add_argument("--window-s", type=int, default=None, help="③⑥ 창 길이 [s] (기본: 합성 60, 실측 20)")
    ap.add_argument("--stride-s", type=int, default=None, help="③⑥ 창 간격 [s] (기본: 합성 5, 실측 1)")
    ap.add_argument("--temp-mode", choices=["level", "rise"], default=None, help="② 온도 점수 (기본: 합성 level, 실측 rise)")
    ap.add_argument("--class-weight", choices=["balanced", "sqrt"], default=None,
                    help="③ 클래스 가중치 (기본: 합성 balanced, 실측 sqrt)")
    ap.add_argument("--register", action="store_true", help="MODEL_DIR 저장소에 새 버전으로 등록")
    ap.add_argument("--promote", action="store_true", help="등록 후 게이트를 통과하면 운영으로 승격")
    a = ap.parse_args()
    skip = set(filter(None, a.skip.split(",")))

    t0 = time.time()
    is_measured = measured.is_bundle(Path(a.data))
    load_tests = []
    if is_measured:
        bundle = measured.read_bundle(Path(a.data))
        runs, load_tests = bundle["runs"], bundle["load_tests"]
    else:
        runs = telemetry.load_runs(Path(a.data))
    if not runs:
        raise SystemExit(f"{a.data}에 run이 없음")
    win = dict(MEASURED_WINDOW if is_measured else SYNTH_WINDOW)
    for k in ("window_s", "stride_s"):
        if getattr(a, k) is not None:
            win[k] = getattr(a, k)
    opts = dict(MEASURED_OPTS if is_measured else SYNTH_OPTS)
    for k in ("temp_mode", "class_weight"):
        if getattr(a, k) is not None:
            opts[k] = getattr(a, k)
    info = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "data_path": a.data,
            "use_current": a.use_current, "data": telemetry.summary(runs), "window": win, "options": opts,
            "pack_normalized_desc": f"사용 ({a.calibration_mode})" if a.pack_normalized else "사용 안 함"}
    if is_measured:
        s = bundle["summary"]
        info["measured"] = {"sessions": s["sessions"], "records": s["records"], "load_tests": len(load_tests),
                            "split_sessions": {sp: sum(1 for v in s["splits"].values() if v == sp)
                                               for sp in ("train", "val", "test")}}
    print(f"데이터 {info['data']} ({time.time() - t0:.0f}s)")

    t0 = time.time()
    info["residual"] = residual.train_on(runs, use_current=a.use_current, pack_normalized=a.pack_normalized,
                                         calibration_mode=a.calibration_mode, temp_mode=opts["temp_mode"],
                                         target_classes=opts["residual_targets"])
    print(f"② 완료 ({time.time() - t0:.0f}s) val 탐지율 {info['residual']['metrics']['val_event_recall']}")
    if "classifier" not in skip:
        t0 = time.time()
        info["classifier"] = classifier.train_on(runs, residual_model=info["residual"]["model"],
                                                 use_current=a.use_current, log=print,
                                                 class_weight=opts["class_weight"], **win)
        print(f"③ 완료 ({time.time() - t0:.0f}s) val F1 {info['classifier']['metrics']['val_macro_f1']}")
    if "anomaly" not in skip:
        t0 = time.time()
        info["anomaly"] = anomaly.train_on(runs, log=print, window_s=win["window_s"], stride_s=win["stride_s"],
                                           temp_from_start=opts["temp_from_start"])
        print(f"⑥ 완료 ({time.time() - t0:.0f}s) val AUROC {info['anomaly']['metrics']['val_auroc']}")
    if load_tests and "load_esr" not in skip:
        info["load_esr"] = load_esr.train_on(load_tests)
        print(f"부하 ESR 완료: test {info['load_esr']['metrics']['test']}")
    info["degradation"] = degradation.evaluate(runs)
    if is_measured:
        info["degradation_repeatability"] = degradation.repeatability(runs)

    if a.register:
        info["registered"] = {}
        for name in ("residual", "classifier", "anomaly", "load_esr"):
            if name not in info:
                continue
            res = info[name]
            m = registry.register(name, res["model"], res["metrics"], res["input_spec"], res["data_range"],
                                  res.get("extra_files"))
            decision = gate.evaluate(name, m["version"])
            promoted = False
            if a.promote and decision["passed"]:
                registry.promote(name, m["version"])
                promoted = True
            info["registered"][name] = f"{m['version']} 게이트 {'통과' if decision['passed'] else '탈락 ' + str(decision['reasons'])}" \
                                       + (", 운영 승격" if promoted else "")

    out = Path(a.out) / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=True)
    slim = {k: ({kk: vv for kk, vv in v.items() if kk != "extra_files"} if isinstance(v, dict) else v)
            for k, v in info.items()}
    (out / "report.json").write_text(json.dumps(slim, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (out / "report.md").write_text(report_md(info), encoding="utf-8")
    print(f"보고서: {out / 'report.md'}")


if __name__ == "__main__":
    main()
