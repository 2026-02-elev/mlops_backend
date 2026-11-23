"""실측 복합 고장 데이터셋(2026-11-21)으로 엣지 모델을 다시 학습하고, 엣지 v3 판정 규칙으로 재생해 에피소드 단위로 비교한다.

    python -m scripts.train_faults --data cellguard-fault-final.zip --baseline edge_v1_fixtures --out reports
    python -m scripts.train_faults --data ... --register        # MODEL_DIR 저장소에 새 버전으로 등록 (승격은 하지 않음)

하는 일
    ② 잔차 + EWMA (온도 상승 점수, 과열 담당)       NONE 에피소드로 학습, val로 λ·임계값
    ③ 고장 분류기 softmax / 멀티레이블              20초 창, 클래스 가중치 제곱근. 멀티레이블은 셀별 복합 고장 라벨 그대로.
                                                   멀티레이블 leak·heat 임계값은 val 에피소드의 엣지 재생 매크로 F1로 다시 고른다
    부하 측정 판정 (내부저항 증가 담당)              부하 측정과 직전 휴지 전압 쌍
    비교 (val, test): Pi 기록(v1) / v1 재생 / 새 모델(③ softmax) / 새 모델(③ 멀티레이블)
        고장 종류별 탐지율, 오경보, 정상 에피소드 오경보, 에피소드 8분류 정확도·매크로 F1 (app/core/edge_replay.py)
    결과: <out>/<시각>/report.md, report.json, models/*.json
"""
import argparse
import json
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from app.core import edge_replay, fault_dataset, registry
from app.pipelines import classifier, load_esr, residual

WINDOW = {"window_s": 20, "stride_s": 1, "min_since_onset_s": 5, "event_onset_s": 5}
KO = {"ESR": "내부저항 증가", "LEAK": "누설", "HEAT": "과열"}


def _pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def _baseline(path: Path) -> dict:
    out = {}
    for name in ("residual", "classifier", "load_esr"):
        f = next(iter(sorted(path.glob(f"{name}-*.zip"))), None)
        if f is not None:
            out[name] = json.loads(zipfile.ZipFile(f).read("model.json"))
    return out


def compare_table(rows: dict, split: str) -> list[str]:
    L = [f"### {split}", "", "| | 내부저항 증가 | 누설 | 과열 | 오경보 (에피소드당) | 정상 에피소드 중 오경보 | 에피소드 정확도 | 매크로 F1 |",
         "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, m in rows.items():
        bt = m["by_type"]
        cells = [f"{_pct(bt[f]['recall'])} ({bt[f]['detected']}/{bt[f]['applied']})" for f in ("ESR", "LEAK", "HEAT")]
        L.append(f"| {name} | " + " | ".join(cells) + f" | {m['false_alarms']} ({m['false_alarms_per_episode']}) | "
                 f"{m['none_episodes_with_false_alarm']} | {_pct(m['episode_accuracy'])} | {m['episode_macro_f1']} |")
    return L + [""]


def report_md(info: dict) -> str:
    s = info["data"]
    L = [f"# 실측 복합 고장 데이터셋 학습·평가 ({info['created_at']})", "",
         f"- 데이터: `{info['data_path']}` — 에피소드 {s['episodes']}개 {s['by_split']}, CGT {s['telemetry']}행, "
         f"부하 측정 쌍 {s['load_tests']}개",
         f"- 클래스: {s['classes']}",
         "- 라벨은 엣지가 명령한 주입이다 (물리적 고장 검증 아님). 분할은 데이터의 split (에피소드 단위 시간 순서)",
         f"- ③ 창: {info['window']}", "",
         "## 엣지 판정 재생 비교", "",
         "엣지 v3 기본 판정 규칙(② 3번 연속, ③ leak·heat 확률 0.6 이상 3창 연속, 부하 판정 1번, 해제 10번)으로 "
         "에피소드를 처음부터 재생해 채점한다. 'Pi 기록'은 데이터에 남은 실제 판정이고, 'v1 재생'은 같은 v1 패키지를 "
         "이 코드로 돌린 것이다 (둘이 같으면 재생이 엣지와 같게 동작한다는 뜻).", ""]
    for split in ("val", "test"):
        L += compare_table(info["compare"][split], split)
    best = info["compare"]["test"].get(info["best"])
    if best:
        L += [f"### test 클래스별 재현율 ({info['best']})", "", "| 클래스 | 에피소드 | 재현율 | 정밀도 |", "| --- | --- | --- | --- |"]
        for c in best["classes"]:
            p = best["per_class"][c]
            L.append(f"| {c} | {p['support']} | {_pct(p['recall'])} | {_pct(p['precision'])} |")
        L += ["", "혼동행렬 (행 = 정답, 열 = 예측, 순서 " + " / ".join(best["classes"]) + ")", "", "```"]
        L += ["  ".join(f"{v:4d}" for v in row) for row in best["confusion"]] + ["```", "",
              f"오경보 내역: {best['false_alarms_by_model']}", ""]
    r = info["residual"]
    L += ["## 학습 결과", "",
          f"- ② λ = {r['model']['ewma_lambda']}, 느린 λ = {r['model']['ewma_lambda_slow']}, 임계값 = {r['model']['threshold']}, "
          f"val 과열 탐지율 = {r['metrics']['val_event_recall']}, val 정상 오경보 = 시간당 {r['metrics']['val_false_alarms_per_h']}회"]
    for key in ("classifier", "classifier_multi"):
        if key in info:
            m = info[key]["metrics"]
            if key == "classifier":
                L.append(f"- ③ softmax: val 매크로 F1 {m['val_macro_f1']}, test {m['test']['macro_f1'] if m['test'] else '-'}, "
                         f"창 {m['windows']['train']}")
            else:
                te = m["single_fault_test"] or {}
                L.append(f"- ③ 멀티레이블: test 고장별 F1 "
                         f"{ {k: v['f1'] for k, v in (te.get('per_fault') or {}).items()} }, 정확 일치 {te.get('exact_match')}, "
                         f"임계값 {m['thresholds']}, 창 {m['windows']['train']}")
    le = info["load_esr"]
    L += [f"- 부하 판정: 임계값 {le['model']['threshold']}, test {le['metrics']['test']}", ""]
    if info.get("registered"):
        L += ["## 저장소 등록 (승격 안 함)", ""] + [f"- {k}: {v}" for k, v in info["registered"].items()] + [""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="cellguard-fault-final.zip 또는 cellguard_fault_dataset_*.jsonl.gz")
    ap.add_argument("--baseline", default=None, help="비교할 v1 OTA 패키지 폴더 (data-collector edge/tests/fixtures)")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--register", action="store_true", help="MODEL_DIR 저장소에 새 버전으로 등록 (승격은 하지 않음)")
    a = ap.parse_args()

    t0 = time.time()
    ds = fault_dataset.read(a.data)
    runs, tests = ds["runs"], ds["load_tests"]
    info = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "data_path": a.data,
            "data": ds["summary"], "window": WINDOW}
    print(f"데이터 {ds['summary']} ({time.time() - t0:.0f}s)")

    t0 = time.time()
    info["residual"] = residual.train_on(runs, temp_mode="rise", target_classes=["heat"])
    print(f"② 완료 ({time.time() - t0:.0f}s) 임계값 {info['residual']['model']['threshold']}")
    for key, head in (("classifier", "single_label"), ("classifier_multi", "multilabel")):
        t0 = time.time()
        info[key] = classifier.train_on(runs, residual_model=info["residual"]["model"], log=print,
                                        class_weight="sqrt", head=head, **WINDOW)
        print(f"③ {head} 완료 ({time.time() - t0:.0f}s)")
    info["load_esr"] = load_esr.train_on(tests)
    print(f"부하 판정 완료: 임계값 {info['load_esr']['model']['threshold']}")

    new = {"residual": info["residual"]["model"], "load_esr": info["load_esr"]["model"]}
    multi = info["classifier_multi"]["model"]
    window_thr = dict(multi)
    t0 = time.time()
    thresholds, selection = edge_replay.tune_multilabel_thresholds(runs, tests, {**new, "classifier": multi}, "val")
    multi["thresholds"] = thresholds
    multi["threshold_selection"] = {**multi.get("threshold_selection", {}),
                                    "episode_tuning": {k: v for k, v in selection.items() if k != "trials"}}
    info["classifier_multi"]["metrics"]["thresholds"] = thresholds
    info["classifier_multi"]["metrics"]["episode_threshold_tuning"] = selection
    print(f"③ 멀티레이블 임계값 (val 에피소드 기준) {thresholds} ({time.time() - t0:.0f}s)")
    sets = {}
    if a.baseline:
        sets["v1 재생"] = _baseline(Path(a.baseline))
    sets["새 모델 (③ softmax)"] = {**new, "classifier": info["classifier"]["model"]}
    sets["새 모델 (③ 멀티레이블, 창 F1 임계값)"] = {**new, "classifier": window_thr}
    sets["새 모델 (③ 멀티레이블)"] = {**new, "classifier": multi}
    info["compare"] = {}
    for split in ("val", "test"):
        rows = {"Pi 기록 (v1)": edge_replay.evaluate_edge_log(runs, split)}
        for name, models in sets.items():
            t0 = time.time()
            rows[name] = edge_replay.evaluate(runs, tests, models, split)
            print(f"{split} {name}: F1 {rows[name]['episode_macro_f1']} 오경보 {rows[name]['false_alarms']} "
                  f"({time.time() - t0:.0f}s)")
        info["compare"][split] = rows
    val = info["compare"]["val"]
    info["best"] = max((k for k in val if k.startswith("새 모델")), key=lambda k: val[k]["episode_macro_f1"] or 0)
    print(f"val 기준 가장 좋은 조합: {info['best']}")

    out = Path(a.out) / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (out / "models").mkdir(parents=True, exist_ok=True)
    for key in ("residual", "classifier", "classifier_multi", "load_esr"):
        (out / "models" / f"{key}.json").write_text(json.dumps(info[key]["model"]), encoding="utf-8")
    if a.register:
        info["registered"] = {}
        for key, name in (("residual", "residual"), ("classifier", "classifier"), ("load_esr", "load_esr")):
            res = info[key]
            m = registry.register(name, res["model"], res["metrics"], res["input_spec"], res["data_range"],
                                  res.get("extra_files"))
            info["registered"][name] = m["version"]
    slim = {k: ({kk: vv for kk, vv in v.items() if kk not in ("extra_files", "model")} if isinstance(v, dict) else v)
            for k, v in info.items()}
    (out / "report.json").write_text(json.dumps(slim, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (out / "report.md").write_text(report_md(info), encoding="utf-8")
    print(f"보고서: {out / 'report.md'}")


if __name__ == "__main__":
    main()
