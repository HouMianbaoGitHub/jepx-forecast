# -*- coding: utf-8 -*-
"""网站切换到 P3 时用的回测导出（测试年 2025-12-06〜2026-12-05，每 30 天重训的样本外预测）。
输出（网站仓库 docs/data/）：
  backtest_p3.json      ：各模型的 MAE（分区/总体）、RMSE、rMAE、nMAE；修正层的 pinball 与 90% 区间覆盖率；DM 检验
  backtest_daily.json   ："transformer" = P3 + 修正层 + 偏差修正 + 地板（v2.6，E102 的 p3nsd_site）；"p3b" = P3 + 偏差修正（v2.5），
                          "p3_raw" = 修正前 P3，旧 Transformer 为 "tf_old"。供「最近 7 天」「历史」「对比」页使用
  v2.6 起各年表的 P3 用去天气前视的 out_p3w（E97；2025/26 两年与 out_p3 相同）
  research/YYYY-MM.json ：研究模型（修正层 5/50/95% 分位数、DNN）的 30 分钟值，供「模型对比」页叠加
python site_export.py   （在 research/xp 下运行；本地轻量计算）"""
import glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
import numpy as np, pandas as pd
from jepxfc import data as dt

FE = "2026-12-05"; DOCS = os.path.join(ROOT, "docs", "data")
dates, AP, _, _ = dt.load_prices(); last = int(np.where(dates == pd.Timestamp(FE))[0][0])
T = np.arange(last - 364, last + 1); D = dates[T]; Y = AP[T]                     # (365, 9, 48)
os.chdir(HERE)
P3 = np.mean([np.load(f"out_p3w/{FE}_base_yt1x5_r30_s{s}.npy") for s in range(3)], 0)
OLD = np.mean([np.load(f"out_fc/{FE}_base_r30_s{s}.npy") for s in range(3)], 0)
LEAR = np.stack([np.load(f"out_lear_fc/{FE}_base_a{a}.npy") for a in range(9)], 1)
QB = np.load(f"out_split/stack_{FE}_yt1x5_dsensq_wa_Q.npy"); QB = np.sort(QB.reshape(365, 9, 48, 7), -1)
QS = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
dnn_files = [[f"out_dnn/{FE}_m{m}_a{a}.npy" for m in range(4)] for a in range(9)]
DNN = np.stack([np.mean([np.load(f) for f in fs], 0) for fs in dnn_files], 1) if all(os.path.exists(f) for fs in dnn_files for f in fs) else None
NV = np.stack([AP[i - 7] if dates[i].dayofweek in (0, 5, 6) else AP[i - 1] for i in T])
clip = lambda x: np.clip(x, 0.01, None)
def bias(P, Y, lam=0.5, n=7):                       # mk_final.py と同じ（網站 v2.5 の jepxfc/bias.py）
    Q = P.copy(); E = (Y - P).reshape(len(P), 9, 8, 6)
    for k in range(n, len(P)): Q[k] += lam * np.repeat(np.median(E[k - n:k], axis=(0, 3)), 6, -1)
    return Q
def bias_chain(fe, P):
    """テスト年の最初の 7 日も補正できるよう、前の fold の P3（同じく样本外）を前に付けて計算。"""
    l = int(np.where(dates == pd.Timestamp(fe))[0][0]); TT = np.arange(l - 364, l + 1)
    pf = f"out_p3w/{pd.Timestamp(fe) - pd.DateOffset(years=1):%Y-%m-%d}_base_yt1x5_r30_s0.npy"
    return bias_prev(TT, P, np.load(pf)[-7:] if os.path.exists(pf) else None)
def bias_prev(TT, P, Pp):
    if Pp is None: return bias(P, AP[TT])
    Tp = TT[0] - 7 + np.arange(7)
    return bias(np.concatenate([Pp, P]), AP[np.concatenate([Tp, TT])])[7:]
P3B = bias_chain(FE, P3)
def p3c(fe, tag="p3nsd_site"):
    """v2.6：P3 + 修正层（E102 p3nsd_site）+ 偏差修正（接前一 fold 的最后 7 天）+ 地板分类（out_fcsite，P ≥ 0.5 → 0.01）。"""
    f = f"out_split/stack_{fe}_{tag}.npy"
    if not os.path.exists(f): return None
    l = int(np.where(dates == pd.Timestamp(fe))[0][0]); TT = np.arange(l - 364, l + 1)
    P = np.load(f).reshape(-1, 9, 48); assert len(P) == 365
    fp = f"out_split/stack_{pd.Timestamp(fe) - pd.DateOffset(years=1):%Y-%m-%d}_{tag}.npy"
    Q = bias_prev(TT, P, np.load(fp).reshape(-1, 9, 48)[-7:] if os.path.exists(fp) else None)
    R = pd.read_csv(f"out_fcsite/capfloor_floor_{fe}.csv.gz"); j = R.i - R.i.min(); assert R.i.max() - R.i.min() == 364
    PF = np.zeros_like(Q); PF[j.values, R.a.values, R.slot.values] = R.Pf.values
    return np.where(PF >= 0.5, 0.01, Q)

from scipy.stats import norm
def dm(e1, e2):
    d = (np.abs(e1) - np.abs(e2)).mean((1, 2)); n = len(d); g = [np.mean((d[k:] - d.mean()) * (d[:n - k] - d.mean())) for k in range(2)]
    t = d.mean() / np.sqrt((g[0] + 2 * g[1]) / n); return round(float(t), 2), float(norm.cdf(t))
A, B = clip(p3c(FE, "p3nsdf_site")), clip(p3c(FE))
mae = lambda p, y: round(float(np.abs(y - p).mean()), 4)
print("2026 test: v2.7", mae(A, Y), " v2.6", mae(B, Y), " v2.5", mae(clip(P3B), Y), " P3", mae(clip(P3), Y), " naive", mae(NV, Y))
print("DM v2.7 vs v2.6", dm(Y - A, Y - B), " vs v2.5", dm(Y - A, Y - clip(P3B)))
print("by area", {a: (mae(A[:, i], Y[:, i]), mae(B[:, i], Y[:, i])) for i, a in enumerate(dt.AREAS)})
for fe in ["2023-12-05", "2024-12-05", "2025-12-05", "2026-12-05"]:
    l = int(np.where(dates == pd.Timestamp(fe))[0][0]); TT = np.arange(l - 364, l + 1); YY = AP[TT]
    a, b = clip(p3c(fe, "p3nsdf_site")), clip(p3c(fe)); print(fe, "v2.7", mae(a, YY), "v2.6", mae(b, YY), "DM", dm(YY - a, YY - b))
for nm, P in (("v2.7", A), ("v2.6", B)):
    for th in (30.0, 27.5):
        pr = P >= th; hi = Y >= 30
        print(nm, th, "precision", round(float((hi & pr).sum() / max(pr.sum(), 1)), 3), "recall", round(float((hi & pr).sum() / hi.sum()), 3))
