# -*- coding: utf-8 -*-
"""跨年份滚动回测汇总：精度 + 决策价值 + 组合（集成）。
读取 out/{fold}_{cfg}_s{seed}.npy（Transformer）、out_lear/{fold}_{cfg}_a{area}.npy（LEAR）、
以及可选的其他模型 out_other/{fold}_{name}.npy（365×9×48）。
指标：
  MAE / rMAE(对 Naive) / RMSE / 白天 MAE / 尖峰日 MAE
  排序：每天每区域预测最便宜 8 个时段（4 小时）与实际的重合率
  决策价值：1 MW / 4 MWh 电池，按预测选最便宜 8 个时段充电、最贵 8 个时段放电（效率 85%），
            用实际价格结算，报告占"完美预见"收益的百分比
组合：对每个 fold，用前一个 fold 的测试期误差拟合非负权重（不看未来），再应用到本 fold。"""
import glob, os, sys
import numpy as np, pandas as pd
from scipy.optimize import nnls
from xpdata import Base, Fold, NA, S, AREAS

HERE = os.path.dirname(os.path.abspath(__file__))
B = Base()
FOLDS = ["2022-12-05", "2023-12-05", "2024-12-05", "2025-12-05", "2026-12-05"]
ETA, K = 0.85, 8


def naive(Fd):
    out = []
    for d in Fd.test:
        lag = 7 if B.dow[d] in (0, 5, 6) else 1
        out.append(B.AP[d - lag])
    return np.array(out)


def load_models(fe):
    M = {"Naive": naive(Fold(B, fe))}
    for cfg in ["base", "lag", "lag_hjks", "oracle"]:
        fs = sorted(glob.glob(os.path.join(HERE, "out", f"{fe}_{cfg}_s*.npy")))
        if fs: M[f"TF_{cfg}"] = np.mean([np.load(f) for f in fs], 0)
        fr = sorted(glob.glob(os.path.join(HERE, "out", f"{fe}_{cfg}_r30_s*.npy")))
        if fr: M[f"TF_{cfg}_月重训"] = np.mean([np.load(f) for f in fr], 0)
        fl = [os.path.join(HERE, "out_lear", f"{fe}_{cfg}_a{a}.npy") for a in range(NA)]
        if all(os.path.exists(f) for f in fl): M[f"LEAR_{cfg}"] = np.stack([np.load(f) for f in fl], 1)
    for f in sorted(glob.glob(os.path.join(HERE, "out_other", f"{fe}_*.npy"))):
        M[os.path.basename(f)[len(fe) + 1:-4]] = np.load(f)
    return M


def battery(P, Y):
    """按预测 P 选充放电时段，用实际 Y 结算。返回 (实现收益, 完美预见收益)，按日×区域求和。"""
    o = np.argsort(P, -1); ch, dis = o[..., :K], o[..., -K:]
    real = np.take_along_axis(Y, dis, -1).sum(-1) - np.take_along_axis(Y, ch, -1).sum(-1) / ETA
    oy = np.argsort(Y, -1)
    best = np.take_along_axis(Y, oy[..., -K:], -1).sum(-1) - np.take_along_axis(Y, oy[..., :K], -1).sum(-1) / ETA
    return real.sum(), best.sum()


def metrics(P, Y, nv):
    e = np.abs(Y - P); dm = Y.mean((1, 2)); spike = dm >= np.quantile(dm, 0.9)
    cheap_p = np.argsort(P, -1)[..., :K]; cheap_y = np.argsort(Y, -1)[..., :K]
    ov = np.mean([len(np.intersect1d(a, b)) / K for a, b in zip(cheap_p.reshape(-1, K), cheap_y.reshape(-1, K))])
    r, b = battery(P, Y)
    return {"MAE": e.mean(), "rMAE": e.mean() / np.abs(Y - nv).mean(), "RMSE": np.sqrt(((Y - P) ** 2).mean()),
            "白天8-17h": e[:, :, 16:34].mean(), "尖峰日(前10%)": e[spike].mean(), "低价4h重合": ov, "电池收益%": 100 * r / b}


def combine(prevM, prevY, M, names):
    X = np.stack([prevM[n].ravel() for n in names], 1); w, _ = nnls(X, prevY.ravel()); w = w / w.sum()
    return sum(wi * M[n] for wi, n in zip(w, names)), dict(zip(names, np.round(w, 2)))


rows, prev = [], None
for fe in FOLDS:
    M = load_models(fe)
    if len(M) == 1: continue
    Fd = Fold(B, fe); Y = B.AP[Fd.test]; nv = M["Naive"]
    # 组合：只用可实际获得的模型（不含 oracle），权重来自上一个 fold
    if prev is not None:
        names = [n for n in M if n != "Naive" and "oracle" not in n and n in prev[0]]
        if len(names) >= 2:
            M["组合(上一年权重)"], w = combine(prev[0], prev[1], M, names); print(fe, "组合权重", w)
    M["简单平均(TF+LEAR)"] = None
    tf = [n for n in M if n.startswith("TF_") and "oracle" not in n and M[n] is not None]
    le = [n for n in M if n.startswith("LEAR_") and "oracle" not in n and M[n] is not None]
    if tf and le: M["简单平均(TF+LEAR)"] = (M[max(tf)] + M[max(le)]) / 2
    else: M.pop("简单平均(TF+LEAR)")
    for n, P in M.items(): rows.append({"fold": fe, "均价": Y.mean(), "model": n, **metrics(P, Y, nv)})
    prev = (M, Y)

R = pd.DataFrame(rows); pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
print(R.round(3).to_string(index=False))
print("\n各模型跨 fold 平均（只算所有 fold 都有的模型）")
cnt = R.groupby("model")["fold"].nunique(); full = cnt[cnt == cnt.max()].index
print(R[R.model.isin(full)].groupby("model").mean(numeric_only=True).sort_values("MAE").round(3).to_string())
R.to_csv(os.path.join(HERE, "xp_metrics.csv"), index=False, encoding="utf-8-sig")
