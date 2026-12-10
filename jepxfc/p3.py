# -*- coding: utf-8 -*-
"""P3：構造の異なる Transformer 6 本の等重み平均（研究 E60、research/xp/run_xp_tf.py と同じ定義）。

  base : 日トークン Transformer（d64, 2 層, 過去 28 日）
  nb   : base + 隣接エリア（連系線でつながるエリア）の平均価格・平均気象
  skip : 出力 = 前日同コマ価格（変換後尺度）+ Transformer の補正
  h1–h3: ハイパーパラメータ探索（E02、テスト期間より前の検証期間）で得た構造（過去 14 日）
共通：目標は asinh 変換（ytr = 1）、気象は人口・設備容量加重（wweather）、学習時の予測対象日の気象は前日発表の予報。"""
import json, os
import numpy as np, torch, torch.nn as nn
from .data import NA, S

LOOK = 28                      # 学習の開始位置（研究の xpdata.LOOK）。各メンバーの参照日数は look。
NB = [[1], [0, 2], [1, 3], [2, 4, 5], [3, 5], [3, 4, 6, 7], [5, 7, 8], [5, 6], [6]]
DEF = dict(look=28, d=64, layers=2, heads=4, ff=2, drop=0.1, lr=1e-3, wd=1e-3, bs=512, nb=False, skip=False)
MEMBERS = {
    "base": {},
    "nb": dict(nb=True),
    "skip": dict(skip=True),
    "h1": dict(look=14, d=192, layers=2, heads=4, ff=4, drop=0.156, lr=0.0024, wd=3.7e-5, bs=256),
    "h2": dict(look=14, d=128, layers=4, heads=4, ff=2, drop=0.216, lr=0.0027, wd=4.5e-5, bs=512),
    "h3": dict(look=14, d=96, layers=2, heads=4, ff=2, drop=0.138, lr=0.0014, wd=1.3e-5, bs=512),
}
cfg = lambda m: {**DEF, **MEMBERS[m]}


class Stats:
    """正規化パラメータ（学習期間から計算）。"""
    def __init__(self, **kw): self.__dict__.update(kw)

    @classmethod
    def fit(cls, AP, V, W, tr):
        e = tr[-1] + 1
        return cls(pm=float(AP[:e].mean()), ps=float(AP[:e].std()), vm=float(V[:e].mean()), vs=float(V[:e].std()),
                   wm=np.nanmean(W[tr], axis=(0, 1, 3)).tolist(), ws=np.nanstd(W[tr], axis=(0, 1, 3)).tolist())

    def wnorm(self, W):
        return np.nan_to_num((W - np.array(self.wm)[None, None, :, None]) / np.array(self.ws)[None, None, :, None])

    def save(self, path): json.dump(self.__dict__, open(path, "w"), indent=1)

    @classmethod
    def load(cls, path): return cls(**json.load(open(path)))


def tokens(AP, SP, V, W, WT, CAL, st, nb=False):
    """(天, エリア, F) の履歴トークン TOK と予測対象トークン FUT。W = 実況、WT = 予測対象日として使う気象（予報）。"""
    D = AP.shape[0]; sc = lambda x: np.arcsinh((x - st.pm) / st.ps)
    WN, WTN = st.wnorm(W).reshape(D, NA, 72), st.wnorm(WT).reshape(D, NA, 72)
    parts = [sc(AP), np.repeat(sc(SP)[:, None], NA, 1), np.repeat(((V - st.vm) / st.vs)[:, None], NA, 1),
             WN, np.repeat(WN.reshape(D, NA, 3, 24)[:, :, 1].mean(1)[:, None], NA, 1)]
    nbp = None
    if nb:
        nbp = sum(p.shape[-1] for p in parts); A_ = sc(AP)
        parts += [np.stack([A_[:, n].mean(1) for n in NB], 1), np.stack([WN[:, n].mean(1) for n in NB], 1)]
    parts += [np.zeros((D, NA, 1)), np.repeat(CAL[:, None], NA, 1)]
    TOK = torch.from_numpy(np.concatenate(parts, -1).astype(np.float32))
    FUT = TOK.clone(); FUT[:, :, :3 * S] = 0; FUT[:, :, -CAL.shape[1] - 1] = 1
    FUT[:, :, 3 * S:3 * S + 72] = torch.from_numpy(WTN.astype(np.float32))
    FUT[:, :, 3 * S + 72:3 * S + 96] = torch.from_numpy(np.repeat(WTN.reshape(D, NA, 3, 24)[:, :, 1].mean(1)[:, None], NA, 1).astype(np.float32))
    if nbp is not None:
        FUT[:, :, nbp:nbp + S] = 0
        FUT[:, :, nbp + S:nbp + S + 72] = torch.from_numpy(np.stack([WTN[:, n].mean(1) for n in NB], 1).astype(np.float32))
    return TOK, FUT


def target(AP, st):
    """変換後の目標 asinh((AP − pm) / ps)（ytr = 1）。"""
    return torch.from_numpy(np.arcsinh((AP - st.pm) / st.ps).astype(np.float32))


class DayTransformer(nn.Module):
    def __init__(s, nf, c):
        super().__init__()
        s.inp = nn.Linear(nf, c["d"]); s.area = nn.Embedding(NA, c["d"]); s.pos = nn.Parameter(torch.randn(1, c["look"] + 1, c["d"]) * 0.02)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(c["d"], c["heads"], c["ff"] * c["d"], c["drop"], batch_first=True,
                                                                 norm_first=True), c["layers"], enable_nested_tensor=False)
        s.out = nn.Sequential(nn.LayerNorm(c["d"]), nn.Linear(c["d"], S))

    def forward(s, x, a, prev=None):
        y = s.out(s.enc(s.inp(x) + s.pos + s.area(a)[:, None])[:, -1])
        return y if prev is None else y + prev


def _batch(TOK, FUT, Y, d, a, c):
    h = TOK[d[:, None] + torch.arange(-c["look"], 0)[None, :], a[:, None]]
    x = torch.cat([h, FUT[d, a][:, None]], 1)
    return x, (Y[d - 1, a] if c["skip"] else None)


def train(member, TOK, FUT, Y, st, tr, va, seed=0, max_ep=80, log=print):
    """研究 run_xp_tf.run と同じ学習：AdamW、ReduceLROnPlateau、検証 MAE（元の尺度）で早期終了（10 エポック）。"""
    c = cfg(member); torch.manual_seed(seed); g = torch.Generator(); g.manual_seed(seed)
    pair = lambda days: [torch.as_tensor(x.ravel()) for x in np.meshgrid(days, np.arange(NA), indexing="ij")]
    trD, trA = pair(tr); vaD, vaA = pair(va)
    net = DayTransformer(TOK.shape[-1], c)
    opt = torch.optim.AdamW(net.parameters(), lr=c["lr"], weight_decay=c["wd"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    xv, pv = _batch(TOK, FUT, Y, vaD, vaA, c); yv = np.sinh(Y[vaD, vaA].numpy())
    best, state, bad = 1e9, None, 0
    for ep in range(max_ep):
        net.train(); perm = torch.randperm(len(trD), generator=g)
        for i in range(0, len(perm), c["bs"]):
            j = perm[i:i + c["bs"]]; x, p = _batch(TOK, FUT, Y, trD[j], trA[j], c)
            opt.zero_grad(); l = (net(x, trA[j], p) - Y[trD[j], trA[j]]).abs().mean(); l.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        net.eval()
        with torch.no_grad(): v = float(np.abs(np.sinh(net(xv, vaA, pv).numpy()) - yv).mean()) * st.ps
        sched.step(v)
        if v < best - 1e-4: best, bad, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 10: break
        if log and (ep + 1) % 5 == 0: log(f"  {member} epoch {ep + 1:2d} val MAE {v:.3f} (best {best:.3f})")
    return state, best


def available(models_dir):
    return os.path.exists(os.path.join(models_dir, "p3_stats.json")) and \
        all(os.path.exists(os.path.join(models_dir, f"p3_{m}.pt")) for m in MEMBERS)


def forecast(models_dir, AP, SP, V, W, WT, CAL):
    """最終日（予測対象日、価格は 0 埋め）を 6 本で予測し、(平均, {メンバー: 予測}) を返す。"""
    st = Stats.load(os.path.join(models_dir, "p3_stats.json")); d = AP.shape[0] - 1; Y = target(AP, st); out = {}
    for nb in (False, True):
        TOK, FUT = tokens(AP, SP, V, W, WT, CAL, st, nb=nb)
        for m in MEMBERS:
            if cfg(m)["nb"] == nb:
                state = torch.load(os.path.join(models_dir, f"p3_{m}.pt"), map_location="cpu")
                out[m] = predict(m, state, TOK, FUT, Y, st, [d])[0]
    return np.mean([out[m] for m in MEMBERS], 0), out


def predict(member, state, TOK, FUT, Y, st, days):
    """days の各日（予測対象）について (len(days), NA, S) の価格を返す。"""
    c = cfg(member); net = DayTransformer(TOK.shape[-1], c); net.load_state_dict(state); net.eval()
    D_, A_ = [torch.as_tensor(x.ravel()) for x in np.meshgrid(np.asarray(days), np.arange(NA), indexing="ij")]
    with torch.no_grad():
        x, p = _batch(TOK, FUT, Y, D_, A_, c); z = net(x, A_, p).numpy()
    return (np.sinh(z) * st.ps + st.pm).reshape(len(days), NA, S)
