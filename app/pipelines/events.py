"""고장 구간(이벤트) 단위 평가. ②③⑥과 ① 기준선을 같은 기준으로 잰다.

이벤트 = 한 run에서 한 셀의 라벨이 같은 고장으로 이어지는 구간.
탐지   = 이벤트 시작부터 HORIZON_S 안에 그 셀에서 경보가 한 번이라도 나면 탐지로 본다.
         run에 event_grace_s가 있으면 이벤트가 끝난 뒤 그만큼까지 인정한다 (실측처럼 주입이 짧고 끝나는 경우).
지연   = 첫 경보 시각 - 이벤트 시작 시각.
오경보 = 정상 run에서 경보가 새로 켜진 횟수를 시간당으로 환산.
"""
import numpy as np

from app.core.telemetry import CLASSES

HORIZON_S = 300.0


def fault_events(run: dict) -> list[dict]:
    if run["label"] is None:
        return []
    out = []
    lab = run["label"]
    for cell in range(lab.shape[1]):
        k = 0
        while k < len(lab):
            c = lab[k, cell]
            if c == 0:
                k += 1
                continue
            j = k
            while j + 1 < len(lab) and lab[j + 1, cell] == c:
                j += 1
            out.append({"run_id": run["run_id"], "cell": cell, "cls": int(c), "start": k, "end": j})
            k = j + 1
    return out


def detect(run: dict, alarm: np.ndarray, ev: dict, per_cell: bool = True) -> float | None:
    """이벤트를 탐지했으면 지연(초), 못 했으면 None. alarm은 (T,4) 또는 (T,)."""
    t = run["t"]
    end = t[ev["end"]] + float(run.get("event_grace_s") or 0.0)
    idx = np.flatnonzero((t >= t[ev["start"]]) & (t <= min(end, t[ev["start"]] + HORIZON_S)))
    if alarm.ndim == 1:
        a = alarm[idx]
    else:
        a = alarm[idx, ev["cell"]] if per_cell else alarm[idx].any(axis=-1)
    hit = np.flatnonzero(a)
    return None if len(hit) == 0 else float(t[idx[hit[0]]] - t[ev["start"]])


def false_alarms_per_hour(runs: list[dict], alarms: list[np.ndarray]) -> float:
    n, seconds = 0, 0.0
    for run, a in zip(runs, alarms):
        any_a = a.any(axis=-1) if a.ndim == 2 else a
        n += int(np.sum(any_a[1:] & ~any_a[:-1]) + int(any_a[0]))
        seconds += float(run["t"][-1] - run["t"][0]) if len(run["t"]) > 1 else 0.0
    return round(n / (seconds / 3600), 3) if seconds > 0 else 0.0


def summarize(runs: list[dict], alarms: list[np.ndarray], per_cell: bool = True) -> dict:
    """고장 종류별 탐지율·평균 지연과 전체 탐지율."""
    by = {c: {"events": 0, "detected": 0, "delays": []} for c in CLASSES[1:]}
    for run, a in zip(runs, alarms):
        for ev in fault_events(run):
            d = detect(run, a, ev, per_cell)
            s = by[CLASSES[ev["cls"]]]
            s["events"] += 1
            if d is not None:
                s["detected"] += 1
                s["delays"].append(d)
    out, tot, hit = {}, 0, 0
    for name, s in by.items():
        tot += s["events"]
        hit += s["detected"]
        out[name] = {"events": s["events"], "detected": s["detected"],
                     "recall": round(s["detected"] / s["events"], 3) if s["events"] else None,
                     "mean_delay_s": round(float(np.mean(s["delays"])), 1) if s["delays"] else None}
    out["all"] = {"events": tot, "recall": round(hit / tot, 3) if tot else None}
    return out
