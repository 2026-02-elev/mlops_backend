"""엣지 v3 AI 판정을 오프라인으로 재생하고 에피소드 단위로 채점한다 (실측 고장 데이터셋, app/core/fault_dataset.py).

엣지(data-collector edge 3.0.0)의 기본 설정과 같은 규칙을 쓴다.
    edge/cg_ai.py Detector
        ② residual    셀 경보가 3번 이어지면 확정. 점수 중 온도 몫이 크면 HEAT, 아니면 ANOMALY
        ③ classifier  같은 고장(leak, heat만 보고)이 확률 0.6 이상으로 3창 이어지면 확정
        부하 판정      부하 측정 한 번의 경보로 확정, 같은 셀은 60초 동안 다시 보고하지 않음
        해제           경보가 10번 이어서 없으면. 같은 (모델, 셀)은 해제 전까지 다시 보고하지 않음
    edge/cellguard_edge.py _on_ai_event, score_episode
        판정이 그 셀의 같은 종류(ANOMALY는 모든 종류) 정답과 시간 여유(HEAT 180, LEAK 60, ESR 30초) 안이면 injected,
        균형 방전과 맞으면 balance, 둘 다 아니면 none(오경보)
        주입한 고장은 시작 1초 전 이후에 그 셀에서 같은 종류나 ANOMALY 판정이 한 번이라도 나면 탐지
멀티레이블 ③(classifier_type=multilabel)은 엣지 v3가 아직 읽지 못한다. 여기서는 셀·고장마다 따로 3창 확정으로 재생한다.

에피소드 분류: 오경보를 포함한 판정의 고장 종류 집합(균형 방전과 맞은 판정, ANOMALY는 뺀다)을
`ESR+HEAT`처럼 이어서 데이터의 episode_class와 비교한다.
"""
from collections import Counter, defaultdict

import numpy as np

from app.edge_ref.classifier import FaultClassifier
from app.edge_ref.load_check import LoadEsrCheck
from app.edge_ref.residual import ResidualScorer

FAULTS = ("ESR", "LEAK", "HEAT")
CLASS_TO_FAULT = {"esr": "ESR", "leak": "LEAK", "heat": "HEAT"}
GRACE_S = {"HEAT": 180.0, "LEAK": 60.0, "ESR": 30.0}
EPISODE_CLASSES = ["NONE", "ESR", "LEAK", "HEAT", "ESR+LEAK", "ESR+HEAT", "HEAT+LEAK", "ESR+HEAT+LEAK"]
DEFAULTS = {"residual_confirm": 3, "classifier_confirm": 3, "classifier_min_prob": 0.6,
            "classifier_report": ("leak", "heat"), "clear_steps": 10, "esr_hold_s": 60.0}
SEGMENT_GAP_S = 5.0


def class_name(types) -> str:
    s = sorted(set(types) & set(FAULTS))
    return "+".join(s) if s else "NONE"


class Detector:
    def __init__(self, cfg: dict | None = None):
        c = {**DEFAULTS, **(cfg or {})}
        self.res_confirm, self.cls_confirm = int(c["residual_confirm"]), int(c["classifier_confirm"])
        self.min_prob, self.report = float(c["classifier_min_prob"]), set(c["classifier_report"])
        self.clear, self.esr_hold = int(c["clear_steps"]), float(c["esr_hold_s"])
        self.res_run, self.res_quiet, self.res_active = np.zeros(4, int), np.zeros(4, int), [False] * 4
        self.cls = {}                               # (셀, 고장) → [연속 수, 조용한 수, 활성]
        self.cls_last, self.cls_active = [None] * 4, [None] * 4
        self.cls_run, self.cls_quiet = [0] * 4, [0] * 4
        self.esr_until = [-1e9] * 4

    def residual(self, out: dict, t: float) -> list[dict]:
        ev = []
        for k in range(4):
            if out["alarm"][k]:
                self.res_run[k] += 1
                self.res_quiet[k] = 0
                if not self.res_active[k] and self.res_run[k] >= self.res_confirm:
                    self.res_active[k] = True
                    heat = float(out["score_t"][k]) >= float(out["score_v"][k])
                    ev.append({"t": t, "model": "residual", "cell": k + 1, "type": "HEAT" if heat else "ANOMALY"})
            else:
                self.res_run[k] = 0
                self.res_quiet[k] += 1
                if self.res_active[k] and self.res_quiet[k] >= self.clear:
                    self.res_active[k] = False
        return ev

    def classifier(self, out: dict | None, t: float, multilabel: bool) -> list[dict]:
        if out is None:
            return []
        return self._multi(out, t) if multilabel else self._single(out, t)

    def _single(self, out, t):
        ev = []
        probs = np.asarray(out["probs"], float)
        for k, label in enumerate(out["label"]):
            fault = label if label in self.report and float(probs[k].max()) >= self.min_prob else None
            self.cls_run[k] = self.cls_run[k] + 1 if fault is not None and fault == self.cls_last[k] else (1 if fault else 0)
            self.cls_last[k] = fault
            if fault:
                self.cls_quiet[k] = 0
                if self.cls_active[k] != fault and self.cls_run[k] >= self.cls_confirm:
                    self.cls_active[k] = fault
                    ev.append({"t": t, "model": "classifier", "cell": k + 1, "type": CLASS_TO_FAULT[fault]})
            else:
                self.cls_quiet[k] += 1
                if self.cls_active[k] and self.cls_quiet[k] >= self.clear:
                    self.cls_active[k] = None
        return ev

    def _multi(self, out, t):
        ev = []
        for k, labels in enumerate(out["labels"]):
            for fault in self.report:
                s = self.cls.setdefault((k, fault), [0, 0, False])
                if fault in labels:
                    s[0] += 1
                    s[1] = 0
                    if not s[2] and s[0] >= self.cls_confirm:
                        s[2] = True
                        ev.append({"t": t, "model": "classifier", "cell": k + 1, "type": CLASS_TO_FAULT[fault]})
                else:
                    s[0] = 0
                    s[1] += 1
                    if s[2] and s[1] >= self.clear:
                        s[2] = False
        return ev

    def load_esr(self, out: dict, t: float) -> list[dict]:
        ev = []
        if not out.get("valid"):
            return ev
        for k in np.flatnonzero(out["alarm"]):
            if t >= self.esr_until[k]:
                ev.append({"t": t, "model": "load_esr", "cell": int(k) + 1, "type": "ESR"})
            self.esr_until[k] = t + self.esr_hold
        return ev


def _step(run: dict, k: int) -> dict:
    return {"t": float(run["t"][k]), "v": run["v"][k], "i": np.nan, "temp": run["temp"][k],
            "charge": bool(run["charge"][k]), "discharge": bool(run["discharge"][k])}


def replay(run: dict, tests: list[dict], models: dict, cfg: dict | None = None) -> list[dict]:
    """에피소드 하나를 처음부터 엣지처럼 돌린다. models: {"residual", "classifier", "load_esr"} (없으면 그 모델은 끔).
    부하 측정은 짝지은 휴지 CGT 바로 뒤에 넣는다."""
    det = Detector(cfg)
    res = ResidualScorer(models["residual"]) if models.get("residual") else None
    clf = FaultClassifier(models["classifier"]) if models.get("classifier") else None
    multi = bool(clf) and models["classifier"].get("classifier_type") == "multilabel"
    chk = LoadEsrCheck(models["load_esr"]) if models.get("load_esr") else None
    after = defaultdict(list)
    for x in tests:
        after[x["rest_index"]].append(x)
    out = []
    for k in range(len(run["t"])):
        step = _step(run, k)
        if res is not None:
            out += det.residual(res.update(step), step["t"])
        if clf is not None:
            out += det.classifier(clf.update(step), step["t"], multi)
        if chk is not None:
            for x in after.get(k, []):
                out += det.load_esr(chk.check(x["v_rest"], x["v_load"]), x["t"])
    return out


def _segments(t: np.ndarray, on: np.ndarray) -> list[tuple[float, float]]:
    idx = np.flatnonzero(on)
    if not len(idx):
        return []
    segs, a, b = [], t[idx[0]], t[idx[0]]
    for j in idx[1:]:
        if t[j] - b > SEGMENT_GAP_S:
            segs.append((a, b))
            a = t[j]
        b = t[j]
    return segs + [(a, b)]


def ground_truth(run: dict, tests: list[dict]) -> list[dict]:
    """[{type, cell, first, last, purpose}] 주입(injection)과 균형 방전(balance) 구간."""
    gts, t = [], run["t"]
    for c in range(4):
        for f, fi in zip(FAULTS, range(len(FAULTS))):
            on = run["label_multi"][:, c, fi].astype(bool)
            if f == "ESR":                                   # ESR은 부하 측정 때만 켜진다
                for x in tests:
                    if c + 1 in x["esr_cells"]:
                        gts.append({"type": f, "cell": c + 1, "first": x["t"], "last": x["t"], "purpose": "injection"})
            gts += [{"type": f, "cell": c + 1, "first": a, "last": b, "purpose": "injection"} for a, b in _segments(t, on)]
        gts += [{"type": "LEAK", "cell": c + 1, "first": a, "last": b, "purpose": "balance"}
                for a, b in _segments(t, run["balance"][:, c])]
    return gts


def match(d: dict, gts: list[dict]) -> str:
    hits = [g for g in gts if g["cell"] == d["cell"] and (d["type"] == "ANOMALY" or g["type"] == d["type"])
            and g["first"] - 1.0 <= d["t"] <= g["last"] + GRACE_S[g["type"]]]
    if any(g["purpose"] == "injection" for g in hits):
        return "injected"
    return "balance" if hits else "none"


def applied_faults(run: dict, gts: list[dict]) -> list[dict]:
    """엣지가 적용했다고 기록한 고장(pulses=0인 ESR은 거절이라 뺀다)과 그 시작 시각(정답 구간의 처음)."""
    out = []
    for a in run["params"]["applied"]:
        if a.get("pulses") == 0:
            continue
        starts = [g["first"] for g in gts if g["purpose"] == "injection" and g["type"] == a["type"]
                  and g["cell"] == a["cell"]]
        out.append({"type": a["type"], "cell": a["cell"], "start": min(starts) if starts else None})
    return out


def score_episode(run: dict, dets: list[dict], gts: list[dict]) -> dict:
    for d in dets:
        d["match"] = match(d, gts)
    faults = []
    for a in applied_faults(run, gts):
        t0 = a["start"] if a["start"] is not None else -1e9
        hit = next((d for d in dets if d["cell"] == a["cell"] and d["t"] >= t0 - 1
                    and d["type"] in (a["type"], "ANOMALY")), None)
        faults.append({**a, "detected": hit is not None, "model": hit and hit["model"],
                       "latency_s": None if hit is None or a["start"] is None else round(hit["t"] - a["start"], 1)})
    return {"episode_id": run["run_id"], "truth": run["params"]["episode_class"],
            "pred": class_name(d["type"] for d in dets if d["match"] != "balance"),
            "faults": faults, "false_alarms": [d for d in dets if d["match"] == "none"], "detections": dets}


def from_edge_log(run: dict) -> dict:
    """데이터에 남은 엣지 판정 기록(episode_result)을 같은 형식으로 (Pi에서 실제로 돈 v1)."""
    dets = run["params"]["edge_detections"]
    faults = [{"type": f["type"], "cell": f["cell"], "detected": bool(f["detected"]), "model": f.get("model"),
               "latency_s": f.get("latency_s")} for f in run["params"]["applied"] if f.get("pulses") != 0]
    return {"episode_id": run["run_id"], "truth": run["params"]["episode_class"],
            "pred": class_name(d["type"] for d in dets if d["match"] != "balance"),
            "faults": faults, "false_alarms": [d for d in dets if d["match"] == "none"], "detections": dets}


def summarize(scored: list[dict]) -> dict:
    """고장 종류별 탐지율, 오경보, 에피소드 8분류 정확도·매크로 F1·클래스별 재현율·혼동행렬."""
    by_type = {f: {"applied": 0, "detected": 0} for f in FAULTS}
    lat = defaultdict(list)
    for s in scored:
        for f in s["faults"]:
            by_type[f["type"]]["applied"] += 1
            by_type[f["type"]]["detected"] += int(f["detected"])
            if f["detected"] and f["latency_s"] is not None:
                lat[f["type"]].append(f["latency_s"])
    for f, v in by_type.items():
        v["recall"] = round(v["detected"] / v["applied"], 3) if v["applied"] else None
        v["median_latency_s"] = round(float(np.median(lat[f])), 1) if lat[f] else None
    fa = Counter(f"{d['model']}:{d['type']}" for s in scored for d in s["false_alarms"])
    none_eps = [s for s in scored if s["truth"] == "NONE"]
    idx = {c: i for i, c in enumerate(EPISODE_CLASSES)}
    conf = np.zeros((len(EPISODE_CLASSES),) * 2, dtype=int)
    for s in scored:
        conf[idx[s["truth"]], idx[s["pred"]]] += 1
    per, f1s = {}, []
    for c, i in idx.items():
        tp, sup, pred = conf[i, i], conf[i].sum(), conf[:, i].sum()
        rec = tp / sup if sup else None
        prec = tp / pred if pred else None
        f1 = 2 * rec * prec / (rec + prec) if rec and prec else (0.0 if sup else None)
        if f1 is not None:
            f1s.append(f1)
        per[c] = {"support": int(sup), "recall": None if rec is None else round(float(rec), 3),
                  "precision": None if prec is None else round(float(prec), 3)}
    n = len(scored)
    return {"episodes": n, "by_type": by_type,
            "false_alarms": int(sum(fa.values())), "false_alarms_per_episode": round(sum(fa.values()) / n, 3) if n else None,
            "false_alarms_by_model": dict(fa),
            "none_episodes_with_false_alarm": f"{sum(1 for s in none_eps if s['false_alarms'])}/{len(none_eps)}",
            "episode_accuracy": round(float(np.trace(conf) / n), 3) if n else None,
            "episode_macro_f1": round(float(np.mean(f1s)), 3) if f1s else None,
            "per_class": per, "confusion": conf.tolist(), "classes": EPISODE_CLASSES}


def evaluate(runs: list[dict], tests: list[dict], models: dict, split: str, cfg: dict | None = None) -> dict:
    by = defaultdict(list)
    for x in tests:
        by[x["episode_id"]].append(x)
    scored = []
    for run in runs:
        if run["split"] != split:
            continue
        ts = by.get(run["run_id"], [])
        gts = ground_truth(run, ts)
        scored.append(score_episode(run, replay(run, ts, models, cfg), gts))
    return summarize(scored)


def evaluate_edge_log(runs: list[dict], split: str) -> dict:
    return summarize([from_edge_log(r) for r in runs if r["split"] == split])


THRESHOLD_GRID = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99)


def _relabel(out: dict | None, names: list[str], cuts: dict) -> dict | None:
    if out is None:
        return None
    p = np.asarray(out["probs"], float)
    return {"labels": [[n for c, n in enumerate(names) if p[k, c] >= cuts[n]] for k in range(p.shape[0])]}


def tune_multilabel_thresholds(runs: list[dict], tests: list[dict], models: dict, split: str = "val",
                               grid=THRESHOLD_GRID, cfg: dict | None = None) -> tuple[dict, dict]:
    """멀티레이블 ③의 leak·heat 임계값을 split 에피소드의 엣지 재생 매크로 F1로 고른다 (동점이면 오경보가 적은 쪽).
    창 단위 F1로 고른 값은 엣지의 3창 연속 확정과 오경보를 반영하지 못한다. 엣지가 보고하는 leak·heat만 고르고
    esr은 모델 값을 둔다. ③ 확률은 임계값과 상관없으므로 한 번만 계산한다."""
    model = models["classifier"]
    names = [str(c).lower() for c in model["classes"]]
    others = {k: v for k, v in models.items() if k != "classifier"}
    by = defaultdict(list)
    for x in tests:
        by[x["episode_id"]].append(x)
    prep = []
    for run in runs:
        if run["split"] != split:
            continue
        ts = by.get(run["run_id"], [])
        clf = FaultClassifier(model)
        trace = [clf.update(_step(run, k)) for k in range(len(run["t"]))]
        prep.append((run, ground_truth(run, ts), replay(run, ts, others, cfg), trace))
    trials = []
    for leak in grid:
        for heat in grid:
            cuts = {**{n: float(model["thresholds"][n]) for n in names}, "leak": leak, "heat": heat}
            scored = []
            for run, gts, base, trace in prep:
                det, cls = Detector(cfg), []
                for k, out in enumerate(trace):
                    cls += det.classifier(_relabel(out, names, cuts), float(run["t"][k]), True)
                dets = sorted([dict(d) for d in base] + cls, key=lambda d: d["t"])
                scored.append(score_episode(run, dets, gts))
            m = summarize(scored)
            trials.append({"leak": leak, "heat": heat, "episode_macro_f1": m["episode_macro_f1"],
                           "false_alarms": m["false_alarms"],
                           "recall": {f: v["recall"] for f, v in m["by_type"].items()}})
    best = max(trials, key=lambda r: (r["episode_macro_f1"] or 0.0, -r["false_alarms"]))
    thresholds = {**{n: float(model["thresholds"][n]) for n in names}, "leak": best["leak"], "heat": best["heat"]}
    return thresholds, {"method": "edge_replay_episode_macro_f1", "split": split, "grid": list(grid),
                        "tie_break": "fewer_false_alarms", "chosen": best, "episodes": len(prep),
                        "window_f1_thresholds": dict(model["thresholds"]), "trials": trials}
