"""엣지가 ② 잔차 + EWMA를 실행하는 방식의 기준 구현. numpy만 쓴다.

엣지 담당은 이 동작과 같은 결과를 내도록 구현하고, OTA 패키지의 test_vectors.json으로 확인한다.
서버의 학습·평가·모니터링도 이 코드를 그대로 써서 서버와 엣지가 같은 계산을 하게 한다.

입력은 1초마다 오는 측정 한 줄 (normalized_sample_v1에서 뽑은 값, step_from_record 참고).

셀 간 비교 잔차 (팩 전류가 없어도 동작):
    직렬이라 네 셀에는 같은 전류가 흐른다. 그래서 셀 k의 전압 변화는 다른 셀들의 평균 전압 변화로 거의 설명된다.
        예상 ΔV_k = coef[상태][k] · [다른 셀 평균 ΔV, 직전 V_k, 1, (전류 I, ΔI)]
    상태는 휴지 / 충전 / 방전 / 전환(직전과 상태가 바뀐 시점) 네 가지라 상태마다 계수가 따로 있다 (ADR-006).
    팩 전류(INA219)가 있으면 use_current=true 모델이 전류 항을 더 쓴다.

점수:
    z      = (실제 ΔV - 예상 ΔV) / 잔차 표준편차[상태][k]
    ewma   = (1-λ)·ewma + λ·z
    점수   = |ewma| / sqrt(λ / (2-λ))      정상일 때 표준편차가 1이 되도록 맞춘 값
    빠른 EWMA(λ)는 내부저항 삽입 같은 급변을, 느린 EWMA(λ_slow, 선택)는 누설처럼 천천히 쌓이는 편차를 본다.
    전압 점수는 둘 중 큰 값이다.
    온도가 유효하면 (셀 온도 - 다른 셀 평균 온도)도 점수를 내고, 둘 중 큰 값을 쓴다. 방식은 모델의 temp_mode:
      level (기본, 합성 데이터용)  편차 그대로 같은 EWMA 점수. 편차가 1초마다 독립인 잡음일 때 맞다
      rise  (실측용)               실측은 셀 간 온도 차가 오래 유지되어(1초 자기상관 0.98) level 점수가 정상에서도 커진다.
                                   느린 기준선(λ_base, 약 5분)을 빼서 "최근 상승"만 보고, 짧은 EWMA(λ_fast)로 다듬은
                                   값을 그대로 점수로 쓴다. 과열은 온도가 오르는 고장이므로 상승(양수)만 본다
    이상   = 점수 > 임계값
측정이 비거나(전압 null) 2초 넘게 끊기면 직전 값을 버리고 다시 시작한다. EWMA는 유지한다.
"""
import numpy as np

REGIMES = ["rest", "charge", "discharge", "transition"]
Z_CLIP = 50.0


def step_from_record(rec: dict) -> dict:
    """normalized_sample_v1 레코드 한 줄 → update()에 넣을 값. null은 NaN으로 바꾼다."""
    def arr(x):
        return np.array([np.nan if v is None else float(v) for v in (x or [None] * 4)])
    v = arr(rec.get("cell_voltage_v"))
    if rec.get("voltage_quality", "VALID") != "VALID":
        v[:] = np.nan
    temp = arr(rec.get("cell_temperature_c"))
    for k, q in enumerate(rec.get("temperature_quality") or ["MISSING"] * 4):
        if q != "VALID":
            temp[k] = np.nan
    i = rec.get("pack_current_a")
    ok_i = i is not None and rec.get("current_quality", "VALID") == "VALID"
    return {"t": float(rec.get("t_sim_s", 0.0)), "v": v, "i": float(i) if ok_i else np.nan, "temp": temp,
            "charge": bool(rec.get("charge_commanded")), "discharge": bool(rec.get("discharge_commanded"))}


def temp_deviation(temp: np.ndarray) -> np.ndarray:
    """(셀 온도 - 유효한 다른 셀 평균 온도). 유효한 셀이 3개 미만이면 모두 NaN."""
    temp = np.asarray(temp, dtype=float)
    ok = np.isfinite(temp)
    out = np.full(len(temp), np.nan)
    if ok.sum() < 3:
        return out
    for k in np.flatnonzero(ok):
        out[k] = temp[k] - temp[ok & (np.arange(len(temp)) != k)].mean()
    return out


def features(dv: np.ndarray, v_prev: np.ndarray, i: float, di: float, use_current: bool) -> np.ndarray:
    """셀별 입력 (셀 4, 특징 F). 학습과 엣지가 같은 함수를 쓴다."""
    n = len(dv)
    others = (dv.sum() - dv) / (n - 1)
    cols = [others, v_prev, np.ones(n)]
    if use_current:
        cols += [np.full(n, i), np.full(n, di)]
    return np.stack(cols, axis=-1)


def regime_index(charge: bool, discharge: bool) -> int:
    return 1 if charge else 2 if discharge else 0


class ResidualScorer:
    def __init__(self, model: dict, calibration: dict | None = None):
        """calibration: 팩 보정 {"cell_gain": [4개]}. 셀 이득 = 같은 전하가 들어갈 때 셀이 다른 셀 평균보다 몇 배 더 변하는지
        (정전용량이 작은 셀은 1보다 큼). pack_normalized 모델은 전압 변화를 이 값으로 나눠 '평균 셀' 기준으로 판단한다.
        보정값이 없으면 모든 셀 1.0 (보정 없음)으로 돈다."""
        self.coef = np.asarray(model["coef"], dtype=float)                 # (상태 4, 셀 4, F)
        self.pack_normalized = bool(model.get("pack_normalized", False))
        self.gain = None
        if self.pack_normalized:
            g = (calibration or {}).get("cell_gain")
            self.gain = np.asarray(g if g is not None else [1.0] * self.coef.shape[1], dtype=float)
        self.std = np.asarray(model["residual_std_mv"], dtype=float) / 1000.0
        self.use_current = bool(model.get("use_current", False))
        self.temp_std = None if model.get("temp_std_c") is None else np.asarray(model["temp_std_c"], dtype=float)
        self.temp_offset = np.asarray(model.get("temp_offset_c") or [0.0] * self.coef.shape[1], dtype=float)
        self.temp_mode = model.get("temp_mode", "level")
        self.temp_lam_base = float(model.get("temp_base_lambda", 1 / 300))
        self.temp_lam_fast = float(model.get("temp_fast_lambda", 0.2))
        self.temp_base = np.full(self.coef.shape[1], np.nan)
        self.lam = float(model["ewma_lambda"])
        self.lam_slow = None if model.get("ewma_lambda_slow") is None else float(model["ewma_lambda_slow"])
        self.threshold = float(model["threshold"])
        self.max_gap = float(model.get("max_gap_s", 2.5))
        self.norm = np.sqrt(self.lam / (2 - self.lam))
        self.norm_slow = None if self.lam_slow is None else np.sqrt(self.lam_slow / (2 - self.lam_slow))
        n = self.coef.shape[1]
        self.ewma_v = np.zeros(n)
        self.ewma_slow = np.zeros(n)
        self.ewma_t = np.zeros(n)
        self._prev = None

    def _out(self, n, valid, dv_hat=None, z=None, reg=-1):
        sv = np.abs(self.ewma_v) / self.norm
        if self.lam_slow is not None:
            sv = np.maximum(sv, np.abs(self.ewma_slow) / self.norm_slow)
        st = self.ewma_t.copy() if self.temp_mode == "rise" else np.abs(self.ewma_t) / self.norm
        score = np.maximum(sv, st)
        return {"valid": valid, "regime": reg,
                "dv_hat": np.zeros(n) if dv_hat is None else dv_hat,
                "z": np.zeros(n) if z is None else z,
                "score_v": sv, "score_t": st, "score": score, "alarm": score > self.threshold}

    def _temp_update(self, temp):
        if self.temp_std is None:
            return
        ok = ~np.isnan(temp)
        if ok.sum() < 3:
            return
        if self.temp_mode == "rise":
            dev = temp_deviation(temp)
            okd = np.isfinite(dev)
            self.temp_base = np.where(okd & np.isnan(self.temp_base), dev, self.temp_base)
            zt = np.where(okd, np.clip((dev - self.temp_base) / self.temp_std, 0.0, Z_CLIP), 0.0)
            self.temp_base = np.where(okd, (1 - self.temp_lam_base) * self.temp_base + self.temp_lam_base * dev,
                                      self.temp_base)
            self.ewma_t = np.where(okd, (1 - self.temp_lam_fast) * self.ewma_t + self.temp_lam_fast * zt, self.ewma_t)
            return
        zt = np.zeros(len(temp))
        for k in np.flatnonzero(ok):
            others = temp[ok & (np.arange(len(temp)) != k)]
            zt[k] = (temp[k] - others.mean() - self.temp_offset[k]) / self.temp_std[k]
        zt = np.clip(zt, -Z_CLIP, Z_CLIP)
        self.ewma_t = np.where(ok, (1 - self.lam) * self.ewma_t + self.lam * zt, self.ewma_t)

    def update(self, step: dict) -> dict:
        """측정 한 줄을 받아 셀별 (예상 ΔV, z, 점수, 이상 여부)를 돌려준다.
        비교할 직전 값이 없으면 valid=False이고 점수는 그대로 둔다."""
        v = np.asarray(step["v"], dtype=float)
        n = len(v)
        temp = np.asarray(step.get("temp", [np.nan] * n), dtype=float)
        i = float(step.get("i", np.nan))
        reg_now = regime_index(step["charge"], step["discharge"])
        self._temp_update(temp)
        bad = np.isnan(v).any() or (self.use_current and np.isnan(i))
        if bad:
            self._prev = None
            return self._out(n, False)
        prev = self._prev
        self._prev = (float(step["t"]), v, i, reg_now)
        if prev is None or step["t"] - prev[0] > self.max_gap:
            return self._out(n, False)
        t_prev, v_prev, i_prev, reg_prev = prev
        r = 3 if reg_now != reg_prev else reg_now
        dv = v - v_prev
        if self.gain is not None:   # 팩 보정: 전압 변화를 셀 이득으로 나눠 '평균 셀' 기준으로 맞춘다
            dv = dv / self.gain
        x = features(dv, v_prev, i, i - i_prev if self.use_current else 0.0, self.use_current)
        dv_hat = (x * self.coef[r]).sum(axis=-1)
        z = np.clip((dv - dv_hat) / self.std[r], -Z_CLIP, Z_CLIP)
        self.ewma_v = (1 - self.lam) * self.ewma_v + self.lam * z
        if self.lam_slow is not None:
            self.ewma_slow = (1 - self.lam_slow) * self.ewma_slow + self.lam_slow * z
        return self._out(n, True, dv_hat, z, r)


def score_run(model: dict, run: dict, calibration: dict | None = None) -> dict:
    """run 전체를 순서대로 update()에 넣은 결과 (T,4) 배열들. 학습·평가·모니터링용.
    calibration을 안 주면 run에 붙은 팩 보정(run["calibration"])을 쓴다."""
    sc = ResidualScorer(model, calibration if calibration is not None else run.get("calibration"))
    T, n = run["v"].shape
    out = {k: np.zeros((T, n)) for k in ("dv_hat", "z", "score", "score_v", "score_t")}
    out["alarm"] = np.zeros((T, n), dtype=bool)
    out["valid"] = np.zeros(T, dtype=bool)
    out["regime"] = np.full(T, -1)
    for k in range(T):
        o = sc.update({"t": run["t"][k], "v": run["v"][k], "i": run["i"][k], "temp": run["temp"][k],
                       "charge": run["charge"][k], "discharge": run["discharge"][k]})
        for key in ("dv_hat", "z", "score", "score_v", "score_t", "alarm"):
            out[key][k] = o[key]
        out["valid"][k] = o["valid"]
        out["regime"][k] = o["regime"]
    return out
