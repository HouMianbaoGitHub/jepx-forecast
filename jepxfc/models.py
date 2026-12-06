# -*- coding: utf-8 -*-
"""特徴量とモデル（Transformer / LEAR / Naive）。研究用コード research/ と同じ定義。"""
import json, os
import numpy as np, pandas as pd, torch, torch.nn as nn
from .data import NA, S, ROOT

LOOK = 28
MODELS = os.path.join(ROOT, "models")
N_CAL = 12


def calendar(dates, holidays):
    dates = pd.DatetimeIndex(dates)
    dow = dates.dayofweek.values; doy = 2 * np.pi * dates.dayofyear.values / 365.25
    return np.column_stack([np.eye(7)[dow], [d in holidays for d in dates],
                            (dates.month == 8) & (dates.day >= 13) & (dates.day <= 16),
                            ((dates.month == 12) & (dates.day >= 29)) | ((dates.month == 1) & (dates.day <= 3)),
                            np.sin(doy), np.cos(doy)]).astype(float)


class Stats:
    """正規化パラメータ（学習期間から計算し、models/stats.json に保存）。"""
    def __init__(self, **kw): self.__dict__.update(kw)

    @classmethod
    def fit(cls, AP, V, W):
        return cls(pm=float(AP.mean()), ps=float(AP.std()), vm=float(V.mean()), vs=float(V.std()),
                   wm=W.mean(axis=(0, 1, 3)).tolist(), ws=W.std(axis=(0, 1, 3)).tolist())

    def wnorm(self, W):
        return (W - np.array(self.wm)[None, None, :, None]) / np.array(self.ws)[None, None, :, None]

    def save(self, path): json.dump(self.__dict__, open(path, "w"), indent=1)

    @classmethod
    def load(cls, path): return cls(**json.load(open(path)))


# ---------------------------------------------------------------- Transformer
def tokens(AP, SP, V, WN, CAL, st):
    """(天, 区域, F)：価格48 + システム48 + 約定量48 + 気象72 + 全国日射24 + 予測対象フラグ1 + カレンダー12"""
    D = AP.shape[0]
    sc = lambda x: np.arcsinh((x - st.pm) / st.ps)
    parts = [sc(AP), np.repeat(sc(SP)[:, None], NA, 1), np.repeat(((V - st.vm) / st.vs)[:, None], NA, 1),
             WN.reshape(D, NA, 72), np.repeat(WN[:, :, 1].mean(1)[:, None], NA, 1),
             np.zeros((D, NA, 1)), np.repeat(CAL[:, None], NA, 1)]
    return torch.from_numpy(np.concatenate(parts, -1).astype(np.float32))


def future_tokens(TOK):
    F = TOK.clone(); F[:, :, :3 * S] = 0; F[:, :, -N_CAL - 1] = 1; return F


def make_batch(HIST, FUT, days, areas):
    d = torch.as_tensor(np.asarray(days)); a = torch.as_tensor(np.asarray(areas))
    hist = HIST[d[:, None] + torch.arange(-LOOK, 0)[None, :], a[:, None]]
    return torch.cat([hist, FUT[d, a][:, None]], 1), a


class DayTransformer(nn.Module):
    def __init__(s, nf, d=64, heads=4, layers=2, drop=0.1):
        super().__init__()
        s.inp = nn.Linear(nf, d); s.area = nn.Embedding(NA, d)
        s.pos = nn.Parameter(torch.randn(1, LOOK + 1, d) * 0.02)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True,
                                                                 norm_first=True, ), layers,
                                      enable_nested_tensor=False)
        s.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, S))

    def forward(s, x, a):
        return s.out(s.enc(s.inp(x) + s.pos + s.area(a)[:, None])[:, -1])


def train_transformer(HIST, FUT, AP, st, tr_days, va_days, seed, log=print, max_epochs=80, patience=10, bs=512):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    pair = lambda days: [x.ravel() for x in np.meshgrid(days, np.arange(NA), indexing="ij")]
    trD, trA = pair(tr_days); vaD, vaA = pair(va_days)
    tgt = lambda D_, A_: torch.from_numpy(((AP[D_, A_] - st.pm) / st.ps).astype(np.float32))
    Xva, Ava = make_batch(HIST, FUT, vaD, vaA); Yva = tgt(vaD, vaA)
    net = DayTransformer(HIST.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    lossf = nn.L1Loss(); best, state, bad = 1e9, None, 0
    for ep in range(max_epochs):
        net.train(); perm = rng.permutation(len(trD))
        for i in range(0, len(perm), bs):
            j = perm[i:i + bs]; x, a = make_batch(HIST, FUT, trD[j], trA[j])
            opt.zero_grad(); l = lossf(net(x, a), tgt(trD[j], trA[j])); l.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        net.eval()
        with torch.no_grad(): v = lossf(net(Xva, Ava), Yva).item() * st.ps
        sched.step(v); log(f"  seed {seed} epoch {ep + 1:2d} val MAE {v:.3f}")
        if v < best - 1e-4: best, bad, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    return state, best


def predict_transformer(states, HIST, FUT, day, st):
    """day: 予測対象日のインデックス。複数 seed の平均を返す (NA, 48)。"""
    x, a = make_batch(HIST, FUT, np.full(NA, day), np.arange(NA))
    preds = []
    for state in states:
        net = DayTransformer(HIST.shape[-1]); net.load_state_dict(state); net.eval()
        with torch.no_grad(): preds.append(net(x, a).numpy() * st.ps + st.pm)
    return np.mean(preds, 0)


# ---------------------------------------------------------------- LEAR
def lear_x(AP, SP, V, CAL, WN, a, d):
    return np.concatenate([AP[d - 1, a], AP[d - 2, a], AP[d - 3, a], AP[d - 7, a], SP[d - 1], V[d - 1], CAL[d],
                           WN[d, a].ravel(), WN[d, :, 1].mean(0)])


def train_lear(AP, SP, V, CAL, WN, days, log=print):
    from sklearn.linear_model import LassoLarsIC
    P = {k: [] for k in ["mu", "sd", "ym", "ys", "coef", "icpt"]}
    for a in range(NA):
        X = np.array([lear_x(AP, SP, V, CAL, WN, a, d) for d in days])
        mu, sd = X.mean(0), X.std(0) + 1e-9; Y = AP[days, a]; ym, ys = Y.mean(), Y.std()
        Z, Zy = np.arcsinh((X - mu) / sd), np.arcsinh((Y - ym) / ys)
        co, ic = [], []
        for s in range(S):
            m = LassoLarsIC(criterion="bic", max_iter=1000).fit(Z, Zy[:, s]); co.append(m.coef_); ic.append(m.intercept_)
        for k, v in zip(P, [mu, sd, ym, ys, np.array(co), np.array(ic)]): P[k].append(v)
        log(f"  LEAR {a + 1}/{NA}")
    return {k: np.array(v) for k, v in P.items()}


def predict_lear(P, AP, SP, V, CAL, WN, d):
    out = np.zeros((NA, S))
    for a in range(NA):
        z = np.arcsinh((lear_x(AP, SP, V, CAL, WN, a, d) - P["mu"][a]) / P["sd"][a])
        out[a] = np.sinh(P["coef"][a] @ z + P["icpt"][a]) * P["ys"][a] + P["ym"][a]
    return out


def predict_naive(AP, dates, d):
    """月・土・日は前週同日、それ以外は前日の同時刻。"""
    return AP[d - 7] if pd.Timestamp(dates[d]).dayofweek in (0, 5, 6) else AP[d - 1]
