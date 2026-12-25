# -*- coding: utf-8 -*-
"""总表（E41）：所有可比方法在同一评估口径下的区域价格误差。
口径：9 区域 × 48 时段，按测试年（fold 结束日 12-05，评价其前 365 天）。
指标：各年 MAE；2025–26 与 2023–26 合并的 MAE / RMSE / rMAE（相对周同期 naive）/ ≥30 円时段 MAE；
HAC DM（Newey–West，滞后 7 天，按日损失差）对主线 final（yt1x5_dsensq + bias + floor）。
缺某一年的方法在合并列中留空（不混算不同期间）。
python master_table.py  → runs/master_table.csv + runs/master_table.md"""
import os, numpy as np, pandas as pd
from xpdata import Base
from dm_hac import dm
B = Base(); pos = {d: i for i, d in enumerate(pd.DatetimeIndex(B.dates))}
FOLDS = ["2023-12-05", "2024-12-05", "2025-12-05", "2026-12-05"]

def span(fe, nd=None):
    i1 = pos[pd.Timestamp(fe)]; nd = nd or 365
    return np.arange(i1 - nd + 1, i1 + 1)

def ld_split(tag):  return lambda fe: np.load(f"out_split/stack_{fe}_{tag}.npy").reshape(-1, 9, 48)
def ld_final(tag):  return lambda fe: np.load(f"out_final/{fe}_{tag}_bias_floor.npy")
def ld_vst(name):   return lambda fe: np.load(f"out_vst/{fe}_base_{name}.npy")
def ld_bench(name): return lambda fe: np.load(f"out_bench/{fe}_{name}.npy")
def ld_lear(kind):  return lambda fe: np.stack([np.load(f"out_lear_fc/{fe}_{kind}_a{a}.npy") for a in range(9)], 1)
def ld_naive(lag):  return lambda fe: B.AP[span(fe) - lag]
def ld_ens(fe):
    YT = np.load(f"out_vst/{fe}_base_yt1x5_r30_s0.npy")
    G = lambda sg, ng: np.mean([np.concatenate([np.load(f"out_sg/{fe}_base_sg{sg}_r30_g{g}_s{s}.npy") for g in range(ng)], -1) for s in range(3)], 0)
    return (YT + G(8, 6) + G(1, 48)) / 3
def ld_final_from_split(tag, floordir=None):          # bias + floor 现算（mk_final 同一函数），用于 out_final 中没有的 tag
    src = open("mk_final.py", encoding="utf-8").read().split("for tag in")[0].split("B = Base()")[1].split("\n", 1)[1]
    g = {"np": np, "pd": pd, "B": B, "pos": pos}; exec(src, g)
    if floordir is None: floordir = os.environ.get("XP_FLOORDIR", "out_fc")   # E97b 全修正版：XP_FLOORDIR=out_fcw
    def f(fe):
        t = span(fe); P = np.load(f"out_split/stack_{fe}_{tag}.npy").reshape(-1, 9, 48); Q = g["bias"](P, B.AP[t])
        PF = np.zeros_like(Q); R = pd.read_csv(f"{floordir}/capfloor_floor_{fe}.csv.gz"); k = R.i.map({d: j for j, d in enumerate(t)})
        m = k.notna(); PF[k[m].astype(int).values, R.a[m].values, R.slot[m].values] = R.Pf[m].values
        return np.where(PF >= 0.5, 0.01, Q)
    return f

ROWS = [  # (组, 名称, loader)
    ("基准", "Naive 前日同时段", ld_naive(1)),
    ("基准", "Naive 前周同时段", ld_naive(7)),
    ("统计", "LEAR（区域别，修正天气）", ld_lear("base")),
    ("统计", "LEAR + HJKS 停机滞后", ld_lear("lag_hjks")),
]
for m, nm in [("lstm", "LSTM"), ("lstm_r30", "LSTM 月重训"), ("gru", "GRU"), ("gru_r30", "GRU 月重训"), ("bilstm", "BiLSTM"),
              ("cnnlstm_r30", "CNN-LSTM 月重训"), ("s2s_att", "Seq2Seq+Attention"), ("dnn_r30", "DNN（Lago 式）月重训"),
              ("nf_NHITS", "NHITS"), ("nf_NBEATSx", "NBEATSx"), ("nf_PatchTST", "PatchTST"), ("nf_TFT", "TFT"),
              ("nf_iTransformer", "iTransformer"), ("nf_TSMixerx", "TSMixerx"),
              ("chronos2_cov", "Chronos-2（协变量）"), ("moirai2_cov", "Moirai-2（协变量，非商用）"), ("timesfm25", "TimesFM 2.5")]:
    ROWS.append(("深度/基础模型", nm, ld_bench(m)))
ROWS += [
    ("本研究 TF", "TF 单种子（asinh，月重训）", ld_vst("yt1_r30_s0")),
    ("本研究 TF", "TF 5 种子平均", ld_vst("yt1x5_r30_s0")),
    ("本研究 TF", "TF 5 种子 + 分时段 sg8 + sg1 等权", ld_ens),
]
for k, nm in [("dprice", "去区域价格历史"), ("dwx", "去全部天气"), ("dwxf", "去目标日天气预报"), ("dcal", "去日历"), ("dsp", "去系统价历史"), ("dvol", "去成交量")]:
    ROWS.append(("TF 输入消融（3 种子，对 TF 3 种子）", nm, (lambda k: lambda fe: np.mean([np.load(f"out_abl/{fe}_base_yt1_{k}_r30_s{s}.npy") for s in range(3)], 0))(k)))
ROWS += [
    ("修正层（未偏差修正）", "修正层 delta（TF 3 种子）", ld_split("yt1_delta")),
    ("修正层（未偏差修正）", "修正层 + 敏感度（TF 3 种子；消融基线）", ld_split("yt1_dsens")),
    ("修正层（未偏差修正）", "修正层 + 敏感度（TF 5 种子；主线）", ld_split("yt1x5_dsensq")),
    ("修正层消融（对 3 种子基线）", "− 基本面特征", ld_split("abl_nofund")),
    ("修正层消融（对 3 种子基线）", "− 分断特征", ld_split("abl_nosplit")),
    ("修正层消融（对 3 种子基线）", "− 竞价曲线特征", ld_split("abl_nocurve")),
    ("修正层消融（对 3 种子基线）", "− 供给/备用率特征", ld_split("abl_nosup")),
    ("修正层消融（对 3 种子基线）", "− delta 目标", ld_split("abl_nodelta")),
    ("最终（+偏差修正+地板）", "yt1_delta", ld_final("yt1_delta")),
    ("最终（+偏差修正+地板）", "yt1x5_dsensq（主线）", ld_final("yt1x5_dsensq")),
    ("最终（+偏差修正+地板）", "yt1x5_dsensq + 结构特征 v2 (sc2)", ld_final_from_split("yt1x5_dsensqsc2")),
    ("最终（+偏差修正+地板）", "ens_dsensq（集成 TF 输入）", ld_final_from_split("ens_dsensq")),
]
MAIN = "yt1x5_dsensq（主线）"
ROWS.insert([r[1] for r in ROWS].index("去区域价格历史"), ("TF 输入消融（3 种子，对 TF 3 种子）", "TF 3 种子平均（消融基线）",
            lambda fe: np.mean([np.load(f"out_vst/{fe}_base_yt1_r30_s{s}.npy") for s in range(3)], 0)))
def REF(grp, nm):   # DM 对照对象：消融对各自基线，修正层对未偏差修正的主线，其余对 final 主线
    if grp.startswith("TF 输入消融"): return "TF 3 种子平均（消融基线）"
    if grp.startswith("修正层消融"): return "修正层 + 敏感度（TF 3 种子；消融基线）"
    if grp.startswith("修正层（"): return "修正层 + 敏感度（TF 5 种子；主线）"
    return MAIN

def load(fn, fe):
    try:
        P = np.asarray(fn(fe), float)
        if P.shape != (len(span(fe)), 9, 48) or not np.isfinite(P).all(): return None
        return P
    except Exception: return None

Y = {fe: B.AP[span(fe)] for fe in FOLDS}
PR = {nm: {fe: load(fn, fe) for fe in FOLDS} for _, nm, fn in ROWS}
NV7 = {fe: PR["Naive 前周同时段"][fe] for fe in FOLDS}

def pooled(nm, ref, fes):
    if any(PR[nm][fe] is None for fe in fes): return None
    P = np.concatenate([PR[nm][fe] for fe in fes]); T = np.concatenate([Y[fe] for fe in fes])
    N = np.concatenate([NV7[fe] for fe in fes]); e = np.abs(P - T); hi = T >= 30
    r = dict(MAE=e.mean(), RMSE=np.sqrt(((P - T) ** 2).mean()), rMAE=e.mean() / np.abs(N - T).mean(), MAE30=e[hi].mean())
    if nm != ref and all(PR[ref][fe] is not None for fe in fes):
        M = np.concatenate([PR[ref][fe] for fe in fes]); z, p, mu = dm(M, P, T); r.update(DMz=z, DMp=p)
    return r

out = []
for grp, nm, _ in ROWS:
    row = {"组": grp, "方法": nm, "DM对照": REF(grp, nm)}
    for fe in FOLDS:
        row[fe[:4]] = np.abs(PR[nm][fe] - Y[fe]).mean() if PR[nm][fe] is not None else np.nan
    for lab, fes in [("25-26", FOLDS[2:]), ("23-26", FOLDS)]:
        r = pooled(nm, REF(grp, nm), fes) or {}
        for k in ["MAE", "RMSE", "rMAE", "MAE30", "DMz", "DMp"]: row[f"{k}_{lab}"] = r.get(k, np.nan)
    out.append(row)
T = pd.DataFrame(out); T.to_csv("runs/master_table.csv", index=False, encoding="utf-8-sig")
f = lambda v, d=3: "—" if pd.isna(v) else f"{v:.{d}f}"
L = ["| 组 | 方法 | 2023 | 2024 | 2025 | 2026 | MAE 25–26 | rMAE 25–26 | ≥30円 25–26 | DM p 25–26 | MAE 23–26 | rMAE 23–26 | DM p 23–26 |", "|" + "---|" * 13]
for _, r in T.iterrows():
    L.append(f"| {r['组']} | {r['方法']} | {f(r['2023'])} | {f(r['2024'])} | {f(r['2025'])} | {f(r['2026'])} | {f(r['MAE_25-26'])} | {f(r['rMAE_25-26'])} | {f(r['MAE30_25-26'],2)} | {f(r['DMp_25-26'])} | {f(r['MAE_23-26'])} | {f(r['rMAE_23-26'])} | {f(r['DMp_23-26'])} |")
open("runs/master_table.md", "w", encoding="utf-8").write(
    "# 总表 E41（区域价格，円/kWh）\n\n口径：9 区域 × 48 时段；rMAE 相对前周同时段 naive；DM 为 HAC（滞后 7 天），对照对象见“组”：消融对各自基线，修正层对未偏差修正的主线，其余对 final 主线；p<0.05 表示差异显著。\n\n" + "\n".join(L) + "\n")
print("\n".join(L))
