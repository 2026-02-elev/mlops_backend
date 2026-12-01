"""서버 AI 주기 실행 (명세 데이터 흐름 '서버 AI | 주기 실행', 8장).

PREDICT_INTERVAL_MIN(기본 60분)마다 한 번:
  1. Gateway export에서 최근 PREDICT_WINDOW_HOURS(기본 2시간) 텔레메트리를 받는다 (GATEWAY_MAX_SAMPLES행 상한)
  2. 장비·팩마다
       ④ 열화 추세: 셀 1~4의 충·방전 구간별 정전용량·내부저항 → Gateway ai_results (kind=degradation)
       ⑤ 잔여 수명: ④가 낸 절대값(정전용량 F, 내부저항 Ω) 점을 이력(DATA_DIR/degradation_history.jsonl)에 쌓고,
          이력이 rul.MIN_POINTS개 이상인 셀만 운영 ⑤ 모델로 예측 → ai_results (kind=rul)
          팩 전류(INA219)가 없으면 ④가 셀 간 상대값만 내므로 ⑤는 건너뛴다 (이유를 기록)
       ⑥ 의심 구간: 운영 ⑥ 모델이 있으면 Gateway 실험(run)마다 → ai_results (kind=anomaly)
  3. 지난번과 같은 결과는 다시 보내지 않는다 (DATA_DIR/server_ai_sent.json에 결과 지문을 남김)

가볍게 돈다: 학습 작업이 돌고 있거나 앞 실행이 안 끝났으면 이번 차례는 건너뛴다(같은 잠금 HEAVY를 자동 재학습도 쓴다).
Gateway에 못 닿거나(연결 실패, 401, 503) 데이터가 없으면 그 이유를 last_error / last_summary에 남기고 다음 주기에 다시 한다.
상태는 GET /scheduler의 server_ai, 바로 한 번 실행은 POST /scheduler/predict.
"""
import gc
import hashlib
import json
import logging
import threading
from datetime import datetime, timedelta, timezone

from app import config
from app.core import data_client, gateway_client, jobs, registry, store

log = logging.getLogger("cellguard.server_ai")

MAX_POINTS = 200          # Gateway에 함께 보낼 ④ 추이 점 개수 (최근 것부터)
MAX_SEGMENTS = 100        # Gateway에 함께 보낼 ⑥ 의심 구간 개수
HISTORY = "degradation_history"
RUL_HISTORY_MAX = 500     # ⑤에 넣을 최근 ④ 점 개수 상한 (셀마다)

HEAVY = threading.Lock()  # 메모리를 많이 쓰는 일(주기 분석, 자동 재학습)이 겹치지 않게
_stop = threading.Event()
_state = {"running": False, "last_tick": None, "last_error": None, "last_summary": None, "ticks": 0}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---- Gateway에 보낼 모양 (POST /predict/* 와 주기 실행이 같이 쓴다) ----

def session_of(runs: list[dict]) -> str | None:
    """분석한 데이터가 실험 세션 하나에서 왔으면 그 run_id (Gateway의 run_id)."""
    ids = {(r.get("params") or {}).get("session_id") for r in runs}
    return ids.pop() if len(ids) == 1 and None not in ids else None


def degradation_payload(record: dict) -> dict | None:
    """④ 결과에서 Gateway에 보낼 부분. 측정 시각이나 전환 순간 전압 점프(esr_jump_mv)가 없는 점은 Gateway가 받지 않아서 뺀다.
    latest와 n_points도 보낸 점 기준이다. 보낼 점이 없으면 None."""
    points = [p for p in record["points"] if p["esr_jump_mv"] is not None and p["start_at"] and p["end_at"]]
    if not points:
        return None
    summary = {k: v for k, v in record.items() if k not in ("points", "latest", "gateway")}
    return {**summary, "latest": points[-1], "n_points": len(points), "points": points[-MAX_POINTS:]}


def anomaly_payloads(runs: list[dict], segments: list[dict], threshold: float,
                     pack_id: str) -> tuple[list[tuple[str, dict]], int]:
    """⑥ 결과를 Gateway 실험(run)마다 나눈다. Gateway는 ⑥ 결과에 run_id를 요구하기 때문이다.
    ([(Gateway run_id, 보낼 결과)], Gateway run_id가 없어 못 보내는 MLOps 구간 수). 측정 시각이 없는 의심 구간은 뺀다."""
    session = {r["run_id"]: (r.get("params") or {}).get("session_id") for r in runs}
    groups, skipped = {}, 0
    for r in runs:
        s = session[r["run_id"]]
        if s is None:
            skipped += 1
            continue
        groups.setdefault(s, {"runs": 0, "segments": []})["runs"] += 1
    for seg in segments:
        s = session.get(seg["run_id"])
        if s is not None and seg["start_at"] and seg["end_at"]:
            groups[s]["segments"].append(seg)
    return [(s, {"pack_id": pack_id, "threshold": threshold, "runs": g["runs"], "n_segments": len(g["segments"]),
                 "truncated": len(g["segments"]) > MAX_SEGMENTS, "segments": strongest(g["segments"], MAX_SEGMENTS)})
            for s, g in groups.items()], skipped


def strongest(segments: list[dict], n: int) -> list[dict]:
    """최대 오차가 큰 n개를 원래(시간) 순서대로. 앞에서부터 자르면 뒤쪽의 강한 구간이 빠진다."""
    keep = sorted(sorted(range(len(segments)), key=lambda k: -segments[k]["max_error"])[:n])
    return [segments[k] for k in keep]


# ---- 이미 보낸 결과 지문 ----

def _sent_path():
    folder = config.data_dir()
    folder.mkdir(parents=True, exist_ok=True)
    return folder / "server_ai_sent.json"


def _load_sent() -> dict:
    try:
        return json.loads(_sent_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


VOLATILE = ("estimated_at", "predicted_at")   # 실행할 때마다 바뀌는 값은 같은 결과인지 볼 때 뺀다


def _digest(payload: dict) -> str:
    payload = {k: v for k, v in payload.items() if k not in VOLATILE}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def _publish(sent: dict, key: str, kind: str, payload: dict, device: str | None, model_version: str,
             run_id: str | None = None) -> dict:
    """같은 key로 같은 결과를 이미 보냈으면 다시 보내지 않는다. 보내는 데 성공했을 때만 지문을 남긴다."""
    h = _digest({**payload, "model_version": model_version})
    if sent.get(key) == h:
        return {"published": False, "unchanged": True, "reason": "지난번에 보낸 결과와 같아 다시 보내지 않음"}
    res = gateway_client.publish_result(kind, payload, device, model_version, run_id)
    if res.get("published"):
        sent[key] = h
    return res


# ---- 한 번 실행 ----

def _history_add(device: str | None, pack: str | None, rows: list[dict]) -> int:
    """④ 점 중 절대값(정전용량·내부저항)과 측정 시각이 있는 것만 ⑤ 이력에 더한다. 이미 있는 점은 건너뛴다."""
    have = {(h.get("device_id"), h.get("pack_id"), h["cell"], h["run_id"], h["start_at"])
            for h in store.read_all(HISTORY)}
    added = 0
    for r in rows:
        if not (r.get("capacitance_f") and r.get("esr_ohm") and r.get("start_at")):
            continue
        key = (device, pack, r["cell"], r["run_id"], r["start_at"])
        if key in have:
            continue
        have.add(key)
        store.append(HISTORY, {"device_id": device, "pack_id": pack, "cell": r["cell"], "run_id": r["run_id"],
                               "start_at": r["start_at"], "regime": r["regime"],
                               "capacitance_f": r["capacitance_f"], "esr_ohm": r["esr_ohm"]})
        added += 1
    return added


def rul_history(device: str | None, pack: str | None, cell: int) -> dict:
    """⑤ 입력: 한 셀의 ④ 절대값 이력. 충전·방전 중 점이 많은 쪽만 쓰고(두 추정값의 치우침이 다름),
    사이클 번호는 이력 안의 순번(1부터)이다. 리그 셀의 실제 사이클 수가 아니므로 결과는 이 리그 기준 참고값이다."""
    rows = [h for h in store.read_all(HISTORY)
            if h.get("device_id") == device and h.get("pack_id") == pack and h["cell"] == cell]
    if not rows:
        return {"cycle": [], "capacitance_f": [], "esr_ohm": []}
    regimes = {}
    for h in rows:
        regimes.setdefault(h["regime"], []).append(h)
    rows = sorted(max(regimes.values(), key=len), key=lambda h: h["start_at"])
    cycles = list(range(1, len(rows) + 1))[-RUL_HISTORY_MAX:]
    rows = rows[-RUL_HISTORY_MAX:]
    return {"cycle": [float(c) for c in cycles], "capacitance_f": [h["capacitance_f"] for h in rows],
            "esr_ohm": [h["esr_ohm"] for h in rows], "last_at": rows[-1]["start_at"]}


def _analyze(device: str | None, pack: str | None, runs: list[dict], sent: dict) -> dict:
    from app.pipelines import anomaly as anomaly_pipeline
    from app.pipelines import degradation as degradation_pipeline
    from app.pipelines import rul as rul_pipeline

    out = {"device_id": device, "pack_id": pack, "runs": len(runs), "degradation": [], "rul": [], "anomaly": []}
    tag = f"{device}:{pack}"
    session = session_of(runs)

    # ④
    rows = degradation_pipeline.estimate_runs(runs)
    sources = sorted({r["source"] for r in runs})
    for cell in range(1, 5):
        record = {"pack_id": pack, "source": sources, "estimated_at": _now(),
                  **degradation_pipeline.trend(rows, cell)}
        payload = degradation_payload(record)
        if payload is None:
            res = {"published": False, "reason": "보낼 점이 없음 (측정 시각과 전환 순간 전압 점프가 있는 충·방전 구간이 없음)"}
        else:
            res = _publish(sent, f"degradation:{tag}:{cell}", "degradation", payload, device,
                           f"degradation-estimator-{config.VERSION}", session)
        out["degradation"].append({"cell": cell, "n_points": len(record["points"]), **res})
    out["history_added"] = _history_add(device, pack, rows)

    # ⑤ (④ 결과를 그대로 입력으로)
    production = registry.production("rul")
    for cell in range(1, 5):
        if production is None:
            out["rul"].append({"cell": cell, "published": False, "reason": "운영 중인 ⑤ 모델 없음"})
            continue
        hist = rul_history(device, pack, cell)
        n = len(hist["cycle"])
        if n < rul_pipeline.MIN_POINTS:
            out["rul"].append({"cell": cell, "published": False, "history": n,
                               "reason": f"④ 절대값 이력 {n}개 < {rul_pipeline.MIN_POINTS}개 "
                                         f"(정전용량 F·내부저항 Ω는 팩 전류(INA219)가 있어야 나옴)"})
            continue
        try:
            result = rul_pipeline.predict(registry.read_file("rul", production["version"], "model.pkl"),
                                          hist["cycle"], hist["capacitance_f"], hist["esr_ohm"])
        except Exception as e:  # 모델 파일 문제여도 다른 셀·⑥은 계속한다
            out["rul"].append({"cell": cell, "published": False, "reason": f"⑤ 예측 실패: {type(e).__name__}: {e}"})
            continue
        payload = {"pack_id": pack, "cell": cell, **result, "unit": "cycles", "eol_soh": rul_pipeline.EOL_SOH}
        res = _publish(sent, f"rul:{tag}:{cell}", "rul", payload, device, f"rul-{production['version']}")
        out["rul"].append({"cell": cell, "history": n, "rul_cycles": result["rul_cycles"], **res})

    # ⑥
    production = registry.production("anomaly")
    if production is None:
        out["anomaly"].append({"published": False, "reason": "운영 중인 ⑥ 모델 없음"})
    else:
        version = production["version"]
        det = anomaly_pipeline.Detector(registry.load_model("anomaly", version),
                                        registry.read_file("anomaly", version, "model.pt"))
        segments = [s for run in runs for s in det.segments(run)]
        payloads, skipped = anomaly_payloads(runs, segments, det.cfg["threshold"], pack)
        for run_id, p in payloads:
            res = _publish(sent, f"anomaly:{tag}:{run_id}", "anomaly", p, device, f"anomaly-{version}", run_id)
            out["anomaly"].append({"run_id": run_id, "n_segments": p["n_segments"], **res})
        if not payloads:
            out["anomaly"].append({"published": False, "skipped_runs": skipped,
                                   "reason": "Gateway run_id가 있는 데이터가 없음 (⑥ 결과는 실험마다 따로 저장함)"})
    return out


def run_once(pack_id: str | None = None, device_id: str | None = None, window_hours: float | None = None,
             end: datetime | None = None) -> dict:
    """최근 기간을 한 번 분석하고 결과를 Gateway에 보낸다. 요약을 돌려주고 last_summary에도 남긴다.
    pack_id·device_id를 비우면 받은 데이터의 장비·팩마다 따로 분석한다."""
    if not HEAVY.acquire(blocking=False):
        return {"status": "skipped", "reason": "앞 실행이나 자동 재학습이 아직 돌고 있음"}
    try:
        busy = [j["job_id"] for j in jobs.list_jobs(50) if j["status"] in ("queued", "running")]
        if busy:
            return _finish({"status": "skipped", "reason": f"학습 작업 실행 중 {busy} (메모리 보호)"})
        hours = config.predict_window_hours() if window_hours is None else window_hours
        end = end or datetime.now(timezone.utc)
        start = end - timedelta(hours=hours)
        summary = {"status": "ok", "started_at": _now(), "window": {"start": gateway_client._iso(start),
                                                                    "end": gateway_client._iso(end), "hours": hours},
                   "data_source": config.data_source(), "groups": []}
        try:
            runs = data_client.load_runs(pack_id, start, end, device_id=device_id)
        except FileNotFoundError as e:
            return _finish({**summary, "status": "no_data", "reason": str(e)})
        except gateway_client.GatewayError as e:
            return _finish({**summary, "status": "gateway_error", "reason": str(e)}, error=str(e))
        groups = {}
        for r in runs:
            key = (r.get("device_id") or device_id or config.device_id() or None, r.get("pack_id") or pack_id)
            groups.setdefault(key, []).append(r)
        sent = _load_sent()
        try:
            for (device, pack), group in sorted(groups.items(), key=lambda kv: str(kv[0])):
                summary["groups"].append(_analyze(device, pack or "pack-01", group, sent))
        finally:
            _sent_path().write_text(json.dumps(sent, ensure_ascii=False), encoding="utf-8")
        del runs, groups
        return _finish(summary)
    except Exception as e:  # 예상 못 한 오류도 기록만 하고 다음 주기에 다시 한다
        log.exception("서버 AI 주기 실행 실패")
        return _finish({"status": "error", "reason": f"{type(e).__name__}: {e}"}, error=f"{type(e).__name__}: {e}")
    finally:
        HEAVY.release()
        gc.collect()


def _count(summary: dict) -> dict:
    n = {"degradation": 0, "rul": 0, "anomaly": 0}
    for g in summary.get("groups", []):
        for kind in n:
            n[kind] += sum(1 for x in g.get(kind, []) if x.get("published"))
    return n


def _finish(summary: dict, error: str | None = None) -> dict:
    summary["finished_at"] = _now()
    summary["published"] = _count(summary)
    _state.update(last_tick=summary["finished_at"], last_summary=summary, last_error=error, ticks=_state["ticks"] + 1)
    store.append("server_ai", {k: v for k, v in summary.items() if k != "groups"}
                 | {"groups": [{k: g[k] for k in ("device_id", "pack_id", "runs")} for g in summary.get("groups", [])]})
    if error:
        log.warning("서버 AI 주기 실행: %s", error)
    return summary


# ---- 주기 실행 ----

def _loop(interval_s: float, delay_s: float):
    if _stop.wait(delay_s):
        return
    while True:
        run_once()
        if _stop.wait(interval_s):
            return


def start():
    minutes = config.predict_interval_min()
    if minutes <= 0 or _state["running"]:
        return
    _stop.clear()
    threading.Thread(target=_loop, args=(minutes * 60, config.predict_start_delay_s()), daemon=True,
                     name="server-ai-scheduler").start()
    _state["running"] = True


def stop():
    _stop.set()
    _state["running"] = False


def status() -> dict:
    return {**_state, "interval_min": config.predict_interval_min(), "window_hours": config.predict_window_hours(),
            "max_samples": config.gateway_max_samples(), "data_source": config.data_source(),
            "gateway": bool(config.gateway_url())}
