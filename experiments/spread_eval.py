# -*- coding: utf-8 -*-
"""区域价差的评价（正式指标）。对每个模型、每个测试年：
  整体价差 MAE   = mean |(y_a − 9 区平均) − (p_a − 9 区平均)|
  每对区域：时段价差 MAE、日均价差 MAE、方向正确率（实际 |价差| > 0.5 円 的时段）、
           大价差（|实际| > 5 円）时预测幅度 / 实际幅度、分断检出 AUC（用 |预测价差| 区分 |实际价差| > 0.5 円）
自动读取存在的预测文件。输出 out_fc/spread_eval.csv 与打印表。"""
import os, glob
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from xpdata import Base, Fold, AREAS

B = Base(); ix = {a: k for k, a in enumerate(AREAS)}
PAIRS = [("Hokkaido", "Tohoku"), ("Tohoku", "Tokyo"), ("Tokyo", "Chubu"), ("Chubu", "Kansai"), ("Hokuriku", "Kansai"),
         ("Kansai", "Chugoku"), ("Kansai", "Shikoku"), ("Chugoku", "Kyushu"), ("Tokyo", "Kansai"), ("Tokyo", "Shikoku")]


def avg(pattern):
    fs = sorted(glob.glob(pattern)); return np.mean([np.load(f) for f in fs], 0) if len(fs) >= 1 else None


def models(fe, Y):
    Fd = Fold(B, fe); M = {"照搬昨天": B.AP[Fd.test - 1], "TF（每月重训）": avg(f"out_fc/{fe}_base_r30_s?.npy")}
    for tag, name in [("area_r30", "区域注意力"), ("area_sp1_r30", "区域注意力+价差损失"), ("area_sp1_ic_r30", "区域注意力+价差损失+连系线"),
                      ("area_graph_r30", "电网结构注意力"), ("area_graph_sp1_r30", "电网结构注意力+价差损失")]:
        p = avg(f"out_area/{fe}_{tag}_s?.npy")
        if p is not None and p.shape == Y.shape: M[name] = p
    if fe == "2026-12-05":
        for f, name in [("out_split/stack_2026-12-05_fundsplit_r30r30.npy", "TF+修正层"), ("out_split/stack_2026-12-05_fundsplit_ic.npy", "TF+修正层+连系线")]:
            if os.path.exists(f): M[name] = np.load(f).reshape(Y.shape)
    return {k: v for k, v in M.items() if v is not None}


rows = []
for fe in ["2025-12-05", "2026-12-05"]:
    Fd = Fold(B, fe); Y = B.AP[Fd.test]; dev = lambda z: z - z.mean(1, keepdims=True)
    for n, P in models(fe, Y).items():
        r = dict(fold=fe, model=n, pair="整体", MAE=np.abs(Y - P).mean(), spread_MAE=np.abs(dev(Y) - dev(P)).mean())
        rows.append(r)
        for a, b in PAIRS:
            s = Y[:, ix[a]] - Y[:, ix[b]]; sp = P[:, ix[a]] - P[:, ix[b]]; nz = np.abs(s) > 0.5; big = np.abs(s) > 5
            rows.append(dict(fold=fe, model=n, pair=f"{a}-{b}", slot_MAE=np.abs(s - sp).mean(), day_MAE=np.abs(s.mean(1) - sp.mean(1)).mean(),
                             dir_acc=(np.sign(sp[nz]) == np.sign(s[nz])).mean() if nz.any() else np.nan,
                             big_ratio=np.abs(sp[big]).mean() / np.abs(s[big]).mean() if big.any() else np.nan,
                             split_auc=roc_auc_score(nz.ravel(), np.abs(sp).ravel()) if 0 < nz.mean() < 1 else np.nan,
                             share_split=nz.mean(), share_big=big.mean()))
D = pd.DataFrame(rows); D.to_csv("out_fc/spread_eval.csv", index=False); pd.set_option("display.width", 250)
for fe in D.fold.unique():
    d = D[D.fold == fe]
    print(f"\n==== 测试年 {fe}")
    print(d[d.pair == "整体"][["model", "MAE", "spread_MAE"]].round(3).to_string(index=False))
    p = d[d.pair != "整体"]
    for col, lab in [("day_MAE", "日均价差 MAE（円）"), ("dir_acc", "方向正确率"), ("big_ratio", "大价差（>5円）幅度：预测/实际"), ("split_auc", "分断检出 AUC")]:
        print(f"\n-- {lab}"); print(p.pivot(index="pair", columns="model", values=col).round(3).to_string())
