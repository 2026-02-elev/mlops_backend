"""⑥ 오토인코더 (서버). 정상 구간만으로 학습하고, 다시 만들어내지 못하는 구간을 검토용 의심 구간으로 낸다.

입력 창: 60초 × 채널
    셀별 (셀 - 다른 셀 평균) 전압 [mV], 창 시작 대비 변화로 바꿔 모양만 본다   4
    팩 평균 전압 변화 [mV/s]                                                    1
    충전·방전 명령                                                              2
    셀별 (셀 - 다른 셀 평균) 온도 [°C] (학습 데이터에 온도가 있을 때만)          4
모델: 창을 펼친 벡터 → 128 → 32 → 128 → 복원 (PyTorch, 서버에서만 실행)
임계값: 정상 val 창 복원 오차의 99.5 백분위 × 1.1
출력: 임계값을 넘는 창을 이어 붙인 구간 목록 (시작·끝·최대 오차·셀별 기여도)

라벨이 필요 없지만, 합성 데이터의 라벨로 탐지율과 AUROC를 같이 잰다 (학습에는 안 씀).
"""
import io

import numpy as np

from app.core import data_client, telemetry

WINDOW_S = 60
STRIDE_S = 5
HIDDEN, LATENT = 128, 32
MAX_EPOCHS = 300
PATIENCE = 30
QUANTILE = 99.5
MARGIN = 1.1
CHANNELS_BASE = ["dv_rel_1", "dv_rel_2", "dv_rel_3", "dv_rel_4", "dv_pack", "charge", "discharge"]
CHANNELS_TEMP = ["t_rel_1", "t_rel_2", "t_rel_3", "t_rel_4"]


def _relative(x):
    out = np.full_like(x, np.nan)
    for k in range(x.shape[1]):
        with np.errstate(all="ignore"):
            out[:, k] = x[:, k] - np.nanmean(np.delete(x, k, axis=1), axis=1)
    return out


def channels(run: dict, use_temp: bool) -> np.ndarray:
    """(T, C). 결측은 NaN으로 남긴다."""
    d = _relative(run["v"]) * 1000.0
    with np.errstate(all="ignore"):
        vp = np.nanmean(np.where(np.isnan(run["v"]).all(axis=1, keepdims=True), 0.0, run["v"]), axis=1) * 1000.0
    dvp = np.concatenate([[0.0], np.diff(vp)])
    cols = [d, dvp[:, None], run["charge"][:, None].astype(float), run["discharge"][:, None].astype(float)]
    if use_temp:
        cols.append(_relative(run["temp"]))
    return np.concatenate(cols, axis=1)


def windows(run: dict, use_temp: bool, stride: int = STRIDE_S, window_s: int = WINDOW_S,
            temp_from_start: bool = False):
    """(창 (N, W, C), 끝 인덱스 (N,), 라벨 (N,) = 창 마지막 min(30, W/2)초에 고장이 있었는지).
    그 구간에 애매한 시점(주입 직후 등)이 있으면 라벨 -1 (평가에서 뺀다).
    temp_from_start면 온도 채널도 창 시작 대비 변화로 바꾼다 (실측처럼 셀 간 온도 차가 오래 유지될 때)."""
    x = channels(run, use_temp)
    ok = telemetry.usable(run)
    tail = min(30, window_s // 2)
    amb = run.get("ambiguous")
    W, ends, labels = [], [], []
    for e in range(window_s - 1, len(x), stride):
        w = x[e - window_s + 1:e + 1].copy()
        if np.isnan(w[:, :4]).mean() > 0.2 or not ok[e - window_s + 1:e + 1].all():
            continue
        w[:, :4] = w[:, :4] - np.nanmean(w[:5, :4], axis=0)   # 창 시작 대비 변화
        if temp_from_start and use_temp:
            tc = slice(len(CHANNELS_BASE), len(CHANNELS_BASE) + 4)
            with np.errstate(all="ignore"):
                w[:, tc] = w[:, tc] - np.nanmean(w[:5, tc], axis=0)
        w = np.nan_to_num(w)
        W.append(w)
        ends.append(e)
        lab = run["label"]
        y = int(lab[max(0, e - tail + 1):e + 1].max()) if lab is not None else 0
        if y == 0 and amb is not None and amb[max(0, e - tail + 1):e + 1].any():
            y = -1
        labels.append(y)
    if not W:
        return np.zeros((0, window_s, x.shape[1])), np.zeros(0, int), np.zeros(0, int)
    return np.stack(W), np.array(ends), np.array(labels)


def _torch():
    try:
        import torch
    except ImportError as e:
        raise RuntimeError("⑥ 오토인코더에는 PyTorch가 필요함 (pip install -r requirements-train.txt)") from e
    return torch


def _net(torch, n_in):
    return torch.nn.Sequential(torch.nn.Linear(n_in, HIDDEN), torch.nn.ReLU(), torch.nn.Linear(HIDDEN, LATENT),
                               torch.nn.ReLU(), torch.nn.Linear(LATENT, HIDDEN), torch.nn.ReLU(),
                               torch.nn.Linear(HIDDEN, n_in))


class Detector:
    """저장된 ⑥ 모델(model.json + model.pt)로 창별 복원 오차를 계산한다."""

    def __init__(self, config: dict, state_bytes: bytes, device: str = "cpu"):
        torch = _torch()
        self.torch, self.cfg, self.device = torch, config, device
        self.window_s = int(config.get("window_s", WINDOW_S))
        n_in = self.window_s * len(config["channels"])
        self.net = _net(torch, n_in).to(device)
        self.net.load_state_dict(torch.load(io.BytesIO(state_bytes), map_location=device))
        self.net.eval()
        self.mean = np.asarray(config["norm_mean"])
        self.std = np.asarray(config["norm_std"])

    def errors(self, W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(창별 오차 (N,), 셀별 기여도 (N,4))."""
        if not len(W):
            return np.zeros(0), np.zeros((0, 4))
        x = ((W - self.mean) / self.std).reshape(len(W), -1).astype(np.float32)
        with self.torch.no_grad():
            r = self.net(self.torch.as_tensor(x, device=self.device)).cpu().numpy()
        sq = ((r - x) ** 2).reshape(W.shape)
        per_ch = sq.mean(axis=1)
        cell = per_ch[:, :4]
        if W.shape[2] > len(CHANNELS_BASE):
            cell = cell + per_ch[:, len(CHANNELS_BASE):len(CHANNELS_BASE) + 4]
        share = cell / np.maximum(cell.sum(axis=1, keepdims=True), 1e-12)
        return sq.reshape(len(W), -1).mean(axis=1), share

    def segments(self, run: dict, stride: int = STRIDE_S) -> list[dict]:
        W, ends, _ = windows(run, self.cfg["use_temp"], stride, self.window_s,
                             bool(self.cfg.get("temp_from_start", False)))
        err, share = self.errors(W)
        out, cur = [], None
        for e, er, sh in zip(ends, err, share):
            if er > self.cfg["threshold"]:
                k0 = e - self.window_s + 1
                t0, t1 = float(run["t"][k0]), float(run["t"][e])
                if cur and t0 <= cur["t_end"]:
                    cur["t_end"], cur["end_at"] = t1, telemetry.iso_at(run, e)
                    if er > cur["max_error"]:
                        cur["max_error"], cur["cell_share"] = float(er), sh
                else:
                    cur = {"run_id": run["run_id"], "t_start": t0, "t_end": t1,
                           "start_at": telemetry.iso_at(run, k0), "end_at": telemetry.iso_at(run, e),
                           "max_error": float(er), "cell_share": sh}
                    out.append(cur)
        for s in out:
            s["t_start"], s["t_end"] = round(s["t_start"], 3), round(s["t_end"], 3)
            s["max_error"] = round(s["max_error"], 4)
            s["suspect_cell"] = int(np.argmax(s["cell_share"])) + 1
            s["cell_share"] = np.round(np.asarray(s["cell_share"], dtype=float), 3).tolist()
        return out


def _auroc(neg, pos):
    if not len(neg) or not len(pos):
        return None
    allv = np.concatenate([neg, pos])
    ranks = allv.argsort().argsort() + 1.0
    return round(float((ranks[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos))), 4)


def train_on(runs: list[dict], seed: int = 0, log=None, window_s: int = WINDOW_S, stride_s: int = STRIDE_S,
             temp_from_start: bool = False) -> dict:
    torch = _torch()
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    by = {s: [r for r in runs if r["split"] == s] for s in ("train", "val", "test")}
    normal = {s: [r for r in rs if r["label"] is None or not r["label"].any()] for s, rs in by.items()}
    temps = np.concatenate([r["temp"] for r in normal["train"]]) if normal["train"] else np.zeros((0, 4))
    use_temp = bool(len(temps)) and float(np.mean(~np.isnan(temps))) > 0.5

    def stack(rs):
        parts = [windows(r, use_temp, stride_s, window_s, temp_from_start) for r in rs]
        if not parts:
            return np.zeros((0, window_s, len(CHANNELS_BASE) + 4 * use_temp)), np.zeros(0, int)
        return np.concatenate([p[0] for p in parts]), np.concatenate([p[2] for p in parts])

    Wtr, _ = stack(normal["train"])
    Wva, _ = stack(normal["val"])
    if len(Wtr) < 20:
        raise ValueError(f"정상 학습 창이 부족함 ({len(Wtr)}개)")
    if len(Wva) < 10:   # val 정상 창이 너무 적으면 학습 창으로 조기 종료·임계값을 정한다
        Wva = Wtr
    mean = Wtr.mean(axis=(0, 1))
    std = np.where(Wtr.std(axis=(0, 1)) > 1e-6, Wtr.std(axis=(0, 1)), 1.0)

    def flat(W):
        return torch.as_tensor(((W - mean) / std).reshape(len(W), -1), dtype=torch.float32, device=device)

    xtr, xva = flat(Wtr), flat(Wva)
    net = _net(torch, xtr.shape[1]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    best, best_state, since = np.inf, None, 0
    for epoch in range(MAX_EPOCHS):
        net.train()
        perm = torch.randperm(len(xtr), device=device)
        for b in range(0, len(xtr), 256):
            idx = perm[b:b + 256]
            opt.zero_grad()
            torch.mean((net(xtr[idx]) - xtr[idx]) ** 2).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(torch.mean((net(xva) - xva) ** 2))
        if v < best - 1e-6:
            best, since = v, 0
            best_state = {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}
        else:
            since += 1
            if since >= PATIENCE:
                break
        if log and epoch % 50 == 0:
            log(f"epoch {epoch} val_loss {v:.5f}")
    buf = io.BytesIO()
    torch.save(best_state, buf)
    state_bytes = buf.getvalue()
    config = {"type": "mlp_autoencoder", "window_s": window_s, "stride_s": stride_s, "use_temp": use_temp,
              "temp_from_start": bool(temp_from_start),
              "channels": CHANNELS_BASE + (CHANNELS_TEMP if use_temp else []),
              "hidden": HIDDEN, "latent": LATENT, "norm_mean": mean.round(6).tolist(), "norm_std": std.round(6).tolist(),
              "threshold": None}
    det = Detector(config, state_bytes)
    val_err, _ = det.errors(Wva)
    config["threshold"] = round(float(np.percentile(val_err, QUANTILE) * MARGIN), 6)
    det.cfg["threshold"] = config["threshold"]

    def evaluate(rs):
        if not rs:
            return None
        W, lab = stack(rs)
        err, _ = det.errors(W)
        alarm = err > config["threshold"]
        out = {"windows": int(len(W)), "auroc": _auroc(err[lab == 0], err[lab > 0]),
               "false_positive_rate": round(float(alarm[lab == 0].mean()), 4) if (lab == 0).any() else None}
        for c, name in enumerate(telemetry.CLASSES[1:], start=1):
            out[f"recall_{name}"] = round(float(alarm[lab == c].mean()), 3) if (lab == c).any() else None
        return out

    val, test = evaluate(by["val"]), evaluate(by["test"])
    metrics = {"val_auroc": val["auroc"] if val else None, "val": val, "test": test,
               "threshold": config["threshold"], "train_windows": int(len(Wtr)),
               "train_info": {"device": device, "epochs": epoch + 1, "best_val_loss": round(best, 6)}}
    return {"model": config, "metrics": metrics,
            "input_spec": {"window_s": window_s, "channels": config["channels"], "record": "normalized_sample_v1"},
            "data_range": {"runs": len(runs), "normal_train_runs": len(normal["train"]),
                           "sources": sorted({r["source"] for r in runs})},
            "extra_files": {"model.pt": state_bytes}}


def train(params: dict) -> dict:
    runs = data_client.load_runs(params.get("pack_id", "pack-01"), params.get("start"), params.get("end"))
    return train_on(runs)
