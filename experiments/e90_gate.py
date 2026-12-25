# -*- coding: utf-8 -*-
"""E90：按情况切换/混合"专家"修正层（用户想法：低价用低价加权模型、高价用高价加权模型）。bigmem 同环境，bias+floor 后。
专家：base = 现行 full；low = e87_lw1（低价加权 1）；high = e87_hl05（高价 0.5 + 低价 0.5）。
A 理论上限（oracle）：按实绩所在区间选专家（事后才知道，不可实现，只表示最多能好多少）。
B 硬切换：按 base 预测相对当日预测均值 r 分区（r<0.5 用 low，r≥1.5 用 high，否则 base）。
C 学习权重：按 r 的 10 个分位箱，每箱在 3 个专家的单纯形网格（步长 0.1）上选 MAE 最小的权重；只用测试年之前的年份拟合（扩展窗），逐年外推。
python e90_gate.py [年份]"""
import sys, itertools, numpy as np
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
from dm_hac import dm_from_diff
FS = sys.argv[1].split(",") if len(sys.argv) > 1 else FOLDS
T = {"base": "yt1x5_dsensq_wa_p3", "low": "e87_lw1", "high": "e87_hl05"}
Y = {fe: B.AP[span(fe)] for fe in FS}
M = {fe: {k: ld_final_from_split(t)(fe) for k, t in T.items()} for fe in FS}
def rel(P): return P / np.maximum(P.mean(2, keepdims=True), 0.5)
W = [w for w in itertools.product(np.arange(0, 1.01, 0.1), repeat=2) if w[0] + w[1] <= 1.0001]   # (w_low, w_high)，base = 1 − 和
EDG = None
out = {k: [] for k in ("base", "oracle", "hard", "learn", "low", "high")}; Ys = []
for i, fe in enumerate(FS):
    y = Y[fe]; P = M[fe]; r = rel(P["base"]); mu = y.mean(2, keepdims=True)
    seg_lo, seg_hi = y < 0.5 * mu, y >= 1.5 * mu
    out["base"].append(P["base"]); out["low"].append(P["low"]); out["high"].append(P["high"])
    out["oracle"].append(np.where(seg_lo, P["low"], np.where(seg_hi, P["high"], P["base"])))
    out["hard"].append(np.where(r < 0.5, P["low"], np.where(r >= 1.5, P["high"], P["base"])))
    if i == 0: out["learn"].append(P["base"]); Ys.append(y); continue      # 第一年没有历史可学，用 base
    # 用之前所有年份拟合每个 r 箱的权重
    yp = np.concatenate([Y[f].ravel() for f in FS[:i]]); rp = np.concatenate([rel(M[f]["base"]).ravel() for f in FS[:i]])
    Ep = {k: np.concatenate([M[f][k].ravel() for f in FS[:i]]) for k in T}
    edges = np.quantile(rp, np.linspace(0, 1, 11)[1:-1]); bp = np.digitize(rp, edges); bt = np.digitize(r.ravel(), edges)
    pred = np.empty(r.size); wsel = []
    for b in range(10):
        m = bp == b
        best = min(W, key=lambda w: np.abs((1 - w[0] - w[1]) * Ep["base"][m] + w[0] * Ep["low"][m] + w[1] * Ep["high"][m] - yp[m]).mean())
        wsel.append(best); mt = bt == b
        pred[mt] = (1 - best[0] - best[1]) * P["base"].ravel()[mt] + best[0] * P["low"].ravel()[mt] + best[1] * P["high"].ravel()[mt]
    print(f"{fe} 学到的权重（r 箱从低到高，(low, high)）：", [(round(a, 1), round(b, 1)) for a, b in wsel])
    out["learn"].append(pred.reshape(r.shape)); Ys.append(y)
Yt = np.concatenate(Ys); n = len(Yt); mu = Yt.mean(2, keepdims=True); LO, HI = Yt < 0.5 * mu, Yt >= 1.5 * mu
R = np.abs(np.concatenate(out["base"]) - Yt)
skip = len(Y[FS[0]])   # learn 第一年 = base，另报"去掉第一年"的结果
for k, v in out.items():
    E = np.abs(np.concatenate(v) - Yt); d = (E - R).reshape(n, -1).mean(1)
    s = f"{k:7s} 全体 {E.mean():.4f}（{(E.mean() / R.mean() - 1) * 100:+.2f}%" + (f", p={dm_from_diff(d, 7)[1]:.3g}" if k != "base" else "") + f"）  低价 {E[LO].mean():.3f}  高价 {E[HI].mean():.3f}  中间 {E[~LO & ~HI].mean():.3f}"
    if k == "learn": s += f" | 去掉第一年：{(E[skip:].mean() / R[skip:].mean() - 1) * 100:+.2f}% p={dm_from_diff(d[skip:], 7)[1]:.3g}"
    print(s)
