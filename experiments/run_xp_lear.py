# -*- coding: utf-8 -*-
"""LEAR 每日重新训练的滚动回测（Lago et al. 2021 的做法：4 个训练窗口 364/728/1092/1456 天取平均）。
一个进程负责一个 (fold, cfg, area)，便于在 AOBA 上 128 核并行。
python run_xp_lear.py --fold 2022-12-05 --cfg base|lag|lag_hjks|oracle --area 0..8 [--recal 1] [--out out_lear]
特征（预测第 d 天；发布时刻 = d-1 日 10:00 前）：
  价格 d-1,d-2,d-3,d-7（本区域 48×4）、系统价格 d-1、成交量 d-1、日历 d、天气 d（本区域 72 + 全国日射 24）
  lag      : + 需给实绩 d-2（本区域 6×24；d-1 日在发布时刻不完整）
  lag_hjks : lag + HJKS 已公告停机 d（本区域 4 + 全国 4）
  oracle   : 需给实绩 d（目标日实际）+ HJKS 全部停机 d（上限）
输出 out_lear/{fold}_{cfg}_a{area}.npy（365×48）"""
import argparse, os, time
import numpy as np
from sklearn.linear_model import LassoLarsIC
from xpdata import Base, Fold, NA, S, FVARS

ap = argparse.ArgumentParser()
ap.add_argument("--fold", required=True); ap.add_argument("--cfg", required=True); ap.add_argument("--area", type=int, required=True)
ap.add_argument("--recal", type=int, default=1, help="每隔几天重新训练一次（1 = 每天）")
ap.add_argument("--windows", type=int, nargs="+", default=[364, 728, 1092, 1456]); ap.add_argument("--out", default="out_lear")
ap.add_argument("--target", default="price", choices=["price","nat","dev"], help="E113：nat = 9 区平均（area 忽略）；dev = 区域 − 9 区平均")
args = ap.parse_args()
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.out); os.makedirs(OUT, exist_ok=True)
fn = os.path.join(OUT, f"{args.fold}_{args.cfg}_a{args.area}.npy" if args.target=="price" else f"{args.fold}_{args.cfg}_{args.target}{args.area}.npy")
if os.path.exists(fn): raise SystemExit("exists")
t0 = time.time(); B = Base(); Fd = Fold(B, args.fold); a = args.area; cfg = args.cfg
F = B.F  # 原始 MW；LEAR 内部会标准化

NAT = B.AP.mean(1); DEV = B.AP - NAT[:, None]
def x(d):
    if args.target == "nat":
        return np.nan_to_num(np.concatenate([NAT[d-1], NAT[d-2], NAT[d-3], NAT[d-7], B.SP[d-1], B.V[d-1], B.CAL[d], B.WT[d].mean(0).ravel(), B.WT[d, :, 1].mean(0)]))
    if args.target == "dev":
        return np.nan_to_num(np.concatenate([DEV[d-1, a], DEV[d-2, a], DEV[d-3, a], DEV[d-7, a], NAT[d-1], B.V[d-1], B.CAL[d], B.WT[d, a].ravel(), B.WT[d, :, 1].mean(0)]))
    f = [B.AP[d - 1, a], B.AP[d - 2, a], B.AP[d - 3, a], B.AP[d - 7, a], B.SP[d - 1], B.V[d - 1], B.CAL[d],
         B.WT[d, a].ravel(), B.WT[d, :, 1].mean(0)]          # 目标日天气 = 交易时可得（XP_WTGT）
    if cfg in ("lag", "lag_hjks"): f.append(F[d - 2, a].ravel())
    if cfg == "lag_hjks": f += [B.HJ_known[d, a], B.HJ_known[d].sum(0)]
    if cfg == "oracle": f += [F[d, a].ravel(), B.HJ_full[d, a], B.HJ_full[d].sum(0)]
    return np.nan_to_num(np.concatenate(f))

first = 7 + 2
X = np.zeros((B.D, len(x(first)))); X[first:Fd.test[-1] + 1] = np.array([x(d) for d in range(first, Fd.test[-1] + 1)])
Y = {"price": B.AP[:, a], "nat": NAT, "dev": DEV[:, a]}[args.target]
pred = np.zeros((len(Fd.test), S)); models = {}
for i, d in enumerate(Fd.test):
    if i % args.recal == 0:
        models = {}
        for w in args.windows:
            idx = np.arange(max(first, d - w), d)           # 只用 d 之前的日子（d-1 的价格在发布时刻已知）
            if len(idx) <= X.shape[1]:                      # LassoLarsIC(aic) 需要 样本数 > 特征数，否则 sklearn 报错 → 跳过该窗口
                if i == 0: print(f"skip window {w}: {len(idx)} samples <= {X.shape[1]} features", flush=True)
                continue
            Xw, Yw = X[idx], Y[idx]
            mu, sd = Xw.mean(0), Xw.std(0) + 1e-9; ym, ys = Yw.mean(), Yw.std() + 1e-9
            Z, Zy = np.arcsinh((Xw - mu) / sd), np.arcsinh((Yw - ym) / ys)
            coefs = []
            for s in range(S):
                try: m = LassoLarsIC(criterion="aic", max_iter=500).fit(Z, Zy[:, s])
                except ValueError as e:                     # sklearn LARS 偶发数值退化（broadcast shape 错误）→ 加 1e-8 量级扰动重拟合
                    print(f"WARN day {i} w {w} slot {s}: {e}; refit with jitter", flush=True)
                    Zj = Z + np.random.default_rng(s).normal(0, 1e-8, Z.shape)
                    m = LassoLarsIC(criterion="aic", max_iter=500).fit(Zj, Zy[:, s])
                coefs.append((m.coef_, m.intercept_))
            models[w] = (mu, sd, ym, ys, coefs)
    z_d = X[d]; ps = []
    for w, (mu, sd, ym, ys, coefs) in models.items():
        z = np.arcsinh((z_d - mu) / sd)
        ps.append([np.sinh(c @ z + b) * ys + ym for c, b in coefs])
    pred[i] = np.mean(ps, 0)
    if i % 30 == 0: print(f"{args.fold} {cfg} a{a} day {i}/{len(Fd.test)} {time.time() - t0:.0f}s", flush=True)
np.save(fn, pred.astype(np.float32))
print(f"DONE {fn} MAE {np.abs(Y[Fd.test] - pred).mean():.3f} {time.time() - t0:.0f}s", flush=True)
