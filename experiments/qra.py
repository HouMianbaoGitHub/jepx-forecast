# -*- coding: utf-8 -*-
"""E61 QRA（Quantile Regression Averaging，Nowotarski & Weron 2015）：在已有模型的样本外点预测上做分位数回归，得到概率预测。
回归量（均为 D−1 可得的样本外点预测）：
  t   = P3（6 种结构 TF 等权平均，out_p3）
  l   = LEAR（out_lear_fc）
  n   = Naive（月・土・日 = 前周同日，其余 = 前日，与网站相同）
  d   = DNN（Lago 型，out_dnn；只有 2023–26 折 → 只能评 2024–26）
对每个 区域 × 时段 × 分位：y ~ 1 + 回归量，statsmodels QuantReg；每 --refit 天用最近 --win 天的样本外数据重估（只用 t 之前的数据）。
输出 out_qra/{fe}_qra_{var}_w{win}_Q.npy，形状 (365, 9, 48, 7)，分位 0.05 … 0.95。
python qra.py --vars t tl tln [--win 365] [--refit 30] [--jobs 9]"""
import argparse, os, warnings
import numpy as np, pandas as pd
from multiprocessing import Pool
os.environ.setdefault("XP_WHIST", "era5_weighted"); os.environ.setdefault("XP_WTGT", "fc_day1_weighted")   # 只为载入 Base；QRA 不用天气
from xpdata import Base

QS = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
FOLDS = ["2022-12-05", "2023-12-05", "2024-12-05", "2025-12-05", "2026-12-05"]
ap = argparse.ArgumentParser(); ap.add_argument("--vars", nargs="+", default=["t", "tl", "tln"])
ap.add_argument("--win", type=int, default=365); ap.add_argument("--refit", type=int, default=30)
ap.add_argument("--jobs", type=int, default=9); ap.add_argument("--out", default="out_qra")
ap.add_argument("--eval-from", default="", help="第一个评价折（默认：不含 DNN 为 2023 折，含 DNN 为 2024 折；DNN 2022 折已补，可设 2023-12-05）")
ap.add_argument("--dnn", default="out_dnn/{f}_m{m}_a{a}.npy", help="DNN 文件模式（4 个成员平均）")
args = ap.parse_args()


def load_all():
    B = Base(); dates = pd.DatetimeIndex(B.dates); pos = {d: i for i, d in enumerate(dates)}
    X = {k: np.full(B.AP.shape, np.nan) for k in "tld"}
    for f in FOLDS:
        i1 = pos[pd.Timestamp(f)]
        p = np.load(f"out_p3/{f}_base_yt1x5_r30_s0.npy"); X["t"][i1 - len(p) + 1:i1 + 1] = p
        for a in range(9):
            fn = f"out_lear_fc/{f}_base_a{a}.npy"
            if os.path.exists(fn): q = np.load(fn); X["l"][i1 - len(q) + 1:i1 + 1, a] = q
            ms = [args.dnn.format(f=f, m=m, a=a) for m in range(4)]
            if all(os.path.exists(m) for m in ms):
                q = np.mean([np.load(m) for m in ms], 0).reshape(-1, 48); X["d"][i1 - len(q) + 1:i1 + 1, a] = q
    n = np.full(B.AP.shape, np.nan)
    for i in range(7, len(dates)): n[i] = B.AP[i - 7] if dates[i].dayofweek in (0, 5, 6) else B.AP[i - 1]
    X["n"] = n
    return B, dates, pos, X


def fit_area(job):
    """一个区域、一个变体：返回 {fold: (365, 48, 7)}。"""
    import statsmodels.api as sm
    warnings.filterwarnings("ignore")
    a, var, Y, R, test_idx, folds_idx = job              # Y: (D, 48)；R: (D, 48, k)
    out = {}
    for f, (t0, t1) in folds_idx.items():
        Q = np.full((t1 - t0 + 1, 48, len(QS)), np.nan)
        for s0 in range(t0, t1 + 1, args.refit):
            s1 = min(s0 + args.refit, t1 + 1)
            cal = np.arange(s0 - args.win, s0)                # 只用 s0 之前的样本外数据
            for h in range(48):
                Xc = R[cal, h]; ok = np.isfinite(Xc).all(1) & np.isfinite(Y[cal, h])
                Xc = sm.add_constant(Xc[ok], has_constant="add"); yc = Y[cal, h][ok]
                Xt = sm.add_constant(R[s0:s1, h], has_constant="add")
                for k, q in enumerate(QS):
                    try: b = sm.QuantReg(yc, Xc).fit(q=q, max_iter=2000).params
                    except Exception: b = np.r_[0, np.ones(Xc.shape[1] - 1) / (Xc.shape[1] - 1)]
                    Q[s0 - t0:s1 - t0, h, k] = Xt @ b
        out[f] = np.sort(Q, -1)                               # 消除分位交叉
    return a, var, out


if __name__ == "__main__":
    B, dates, pos, X = load_all(); os.makedirs(args.out, exist_ok=True)
    first_eval = 1 if "d" not in "".join(args.vars) else 2   # 评价折：t/l/n 从 2023 折开始（2022 折只作校准）；含 DNN 从 2024 折
    if args.eval_from: first_eval = FOLDS.index(args.eval_from)
    folds_idx = {}
    for f in FOLDS[first_eval:]:
        i1 = pos[pd.Timestamp(f)]; folds_idx[f] = (i1 - 364, i1)
    jobs = []
    for var in args.vars:
        for a in range(9):
            R = np.stack([X[c][:, a] for c in var], -1)
            jobs.append((a, var, B.AP[:, a], R, None, folds_idx))
    res = {}
    with Pool(args.jobs) as pool:
        for a, var, out in pool.imap_unordered(fit_area, jobs):
            for f, Q in out.items(): res.setdefault((var, f), np.full((365, 9, 48, len(QS)), np.nan))[:, a] = Q
            print(f"done {var} area {a}", flush=True)
    for (var, f), Q in res.items():
        np.save(f"{args.out}/{f}_qra_{var}_w{args.win}{'_e' + args.eval_from[:4] if args.eval_from else ''}_Q.npy", Q.astype(np.float32))
    # 简要评价：pinball（×2，中位数 = MAE）、中位数 MAE、90% 覆盖、90% 区间宽
    rows = []
    for (var, f), Q in sorted(res.items()):
        i1 = pos[pd.Timestamp(f)]; Y = B.AP[i1 - 364:i1 + 1]
        e = Y[..., None] - Q; pb = 2 * np.mean(np.maximum(QS * e, (QS - 1) * e))
        rows.append(dict(var=var, fold=f, pinball=round(pb, 4), mae_med=round(float(np.abs(e[..., 3]).mean()), 4),
                         cov90=round(float(((Y >= Q[..., 0]) & (Y <= Q[..., 6])).mean()), 3),
                         w90=round(float((Q[..., 6] - Q[..., 0]).mean()), 3)))
    print(pd.DataFrame(rows).to_string(index=False))
