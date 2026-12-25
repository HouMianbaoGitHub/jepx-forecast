# -*- coding: utf-8 -*-
"""网站切换到 P3 时用的回测导出（测试年 2025-12-06〜2026-12-05，每 30 天重训的样本外预测）。
输出（网站仓库 docs/data/）：
  backtest_p3.json      ：各模型的 MAE（分区/总体）、RMSE、rMAE、nMAE；修正层的 pinball 与 90% 区间覆盖率；DM 检验
  backtest_daily.json   ："transformer" = P3 + 修正层（含基本面特征，v2.7，E103 的 p3nsdf_site）+ 偏差修正 + 地板；"p3b" = P3 + 偏差修正（v2.5），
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
def p3c(fe, tag="p3nsdf_site"):
    """v2.7：P3 + 修正层（E103 p3nsdf_site，含基本面特征；v2.6 用 E102 p3nsd_site）+ 偏差修正（接前一 fold 的最后 7 天）+ 地板分类（out_fcsite，P ≥ 0.5 → 0.01）。"""
    f = f"out_split/stack_{fe}_{tag}.npy"
    if not os.path.exists(f): return None
    l = int(np.where(dates == pd.Timestamp(fe))[0][0]); TT = np.arange(l - 364, l + 1)
    P = np.load(f).reshape(-1, 9, 48); assert len(P) == 365
    fp = f"out_split/stack_{pd.Timestamp(fe) - pd.DateOffset(years=1):%Y-%m-%d}_{tag}.npy"
    Q = bias_prev(TT, P, np.load(fp).reshape(-1, 9, 48)[-7:] if os.path.exists(fp) else None)
    R = pd.read_csv(f"out_fcsite/capfloor_floor_{fe}.csv.gz"); j = R.i - R.i.min(); assert R.i.max() - R.i.min() == 364
    PF = np.zeros_like(Q); PF[j.values, R.a.values, R.slot.values] = R.Pf.values
    return np.where(PF >= 0.5, 0.01, Q)
P3C = p3c(FE)
M = {"p3c": clip(P3C), "p3c26": clip(p3c(FE, "p3nsd_site")), "p3b": clip(P3B), "p3": clip(P3), "stack": clip(QB[..., 3]), "dnn": None if DNN is None else clip(DNN), "tf_old": clip(OLD), "lear": clip(LEAR), "naive": NV}
PM = float(Y.mean()); nv_mae = float(np.abs(Y - NV).mean())

def dm(e1, e2):
    """Diebold–Mariano（绝对误差，按日平均后的序列，单侧：e1 更好）。"""
    from scipy.stats import norm
    d = (np.abs(e1) - np.abs(e2)).mean((1, 2)); n = len(d); g = [np.mean((d[k:] - d.mean()) * (d[:n - k] - d.mean())) for k in range(2)]
    t = d.mean() / np.sqrt((g[0] + 2 * g[1]) / n); return round(float(t), 2), float(norm.cdf(t))

rows = {}
for k, p in M.items():
    if p is None: continue
    e = Y - p
    rows[k] = {**{a: round(float(np.abs(e[:, i]).mean()), 4) for i, a in enumerate(dt.AREAS)},
               "MAE": round(float(np.abs(e).mean()), 4), "RMSE": round(float(np.sqrt((e ** 2).mean())), 4),
               "rMAE": round(float(np.abs(e).mean()) / nv_mae, 4), "nMAE": round(100 * float(np.abs(e).mean()) / PM, 2)}
e = Y[..., None] - QB
qinfo = {"pinball2": round(float(2 * np.mean(np.maximum(QS * e, (QS - 1) * e))), 4),
         "cov90": round(float(((Y >= QB[..., 0]) & (Y <= QB[..., 6])).mean()), 4),
         "w90": round(float((QB[..., 6] - QB[..., 0]).mean()), 3)}
tests = {f"{a}_vs_{b}": dm(Y - M[a], Y - M[b]) for a, b in [("p3c", "p3c26"), ("p3c26", "p3b"), ("p3c", "p3b"), ("p3c", "p3"), ("p3b", "p3"), ("p3", "lear"), ("p3", "tf_old"), ("stack", "p3")] if M[a] is not None}
out = {"test_start": str(D[0].date()), "test_end": FE, "mean_price": round(PM, 3), "protocol": "rolling, refit every 30 days (LEAR: daily)",
       "rows": rows, "quantile": qinfo, "dm": tests}

# 各テスト年の MAE（研究の 5 fold；修正層は 2023 から，DNN の 2022 は超参数调参期间 → 偏乐观）
years = []
for fe in ["2022-12-05", "2023-12-05", "2024-12-05", "2025-12-05", "2026-12-05"]:
    l = int(np.where(dates == pd.Timestamp(fe))[0][0]); TT = np.arange(l - 364, l + 1); YY = AP[TT]
    nv = np.stack([AP[i - 7] if dates[i].dayofweek in (0, 5, 6) else AP[i - 1] for i in TT])
    mae = lambda p: round(float(np.abs(YY - np.clip(p, 0.01, None)).mean()), 3)
    p3y = np.load(f"out_p3w/{fe}_base_yt1x5_r30_s0.npy"); pc = p3c(fe)
    r = {"fold_end": fe, "start": str(dates[TT[0]].date()), "naive": mae(nv), "p3c": None if pc is None else mae(pc), "p3c26": None if p3c(fe, "p3nsd_site") is None else mae(p3c(fe, "p3nsd_site")), "p3b": mae(bias_chain(fe, p3y)),
         "p3": mae(p3y),
         "tf_old": mae(np.mean([np.load(f"out_fc/{fe}_base_r30_s{s}.npy") for s in range(3)], 0)),
         "lear": mae(np.stack([np.load(f"out_lear_fc/{fe}_base_a{a}.npy") for a in range(9)], 1)),
         "dnn": mae(np.stack([np.mean([np.load(f"out_dnn/{fe}_m{m}_a{a}.npy") for m in range(4)], 0) for a in range(9)], 1))}
    fq = f"out_split/stack_{fe}_yt1x5_dsensq_wa_Q.npy"
    r["stack"] = mae(np.sort(np.load(fq).reshape(365, 9, 48, 7), -1)[..., 3]) if os.path.exists(fq) else None
    r["mean_price"] = round(float(YY.mean()), 2); years.append(r)
out["years"] = years; out["years_note"] = {"dnn_tuned_on": "2022-12-05"}
al = {}
for k in ("p3c", "p3c26", "p3b", "p3"):
    for lv, th in (("high", 30.0), ("watch", 27.5)):
        pr = M[k] >= th; hi = Y >= 30
        al[f"{k}_{lv}"] = {"precision": round(float((hi & pr).sum() / max(pr.sum(), 1)), 3), "recall": round(float((hi & pr).sum() / hi.sum()), 3)}
out["alert"] = al; print("alert", al)
json.dump(out, open(os.path.join(DOCS, "backtest_p3.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps({k: (v["MAE"], v["rMAE"]) for k, v in rows.items()}), qinfo, tests)

# backtest_daily.json：主模型改为 P3
p = os.path.join(DOCS, "backtest_daily.json"); bd = json.load(open(p, encoding="utf-8"))
r2 = lambda v: [round(float(x), 2) for x in v]
for j, d in enumerate(D):
    k = str(d.date()); day = bd["days"].setdefault(k, {})
    if "tf_old" not in day: day["tf_old"] = day.get("transformer") or {a: r2(OLD[j, i]) for i, a in enumerate(dt.AREAS)}
    day["transformer"] = {a: r2(M["p3c"][j, i]) for i, a in enumerate(dt.AREAS)}
    day["p3b"] = {a: r2(M["p3b"][j, i]) for i, a in enumerate(dt.AREAS)}
    day["p3_raw"] = {a: r2(M["p3"][j, i]) for i, a in enumerate(dt.AREAS)}
    day["lear"] = {a: r2(M["lear"][j, i]) for i, a in enumerate(dt.AREAS)}
bd["note"] = "out-of-sample backtest, refit every 30 days; transformer = P3 (6-structure ensemble) + XGBoost correction layer (bid-curve steepness, OCCTO reserve margin, HJKS outages, weather changes) + rolling bias correction (7-day median by area x 3-h block, x0.5) + floor classifier; from v2.7 the correction layer also uses fundamental-model features (merit-order dispatch price, margin, net load etc.), p3b = P3 + bias correction only (v2.5), p3_raw = P3 before any correction, tf_old = previous single-structure Transformer (fixed model), lear = daily recalibrated LEAR"
json.dump(bd, open(p, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))

# research/YYYY-MM.json：修正层分位数与 DNN
R = os.path.join(DOCS, "research"); os.makedirs(R, exist_ok=True)
for f in glob.glob(os.path.join(R, "*.json")): os.remove(f)
months = {}
for j, d in enumerate(D):
    m = months.setdefault(str(d)[:7], {"month": str(d)[:7], "dates": [], "areas": {a: {"q05": [], "q50": [], "q95": [], "dnn": []} for a in dt.AREAS}})
    m["dates"].append(str(d.date()))
    for i, a in enumerate(dt.AREAS):
        A = m["areas"][a]; A["q05"] += r2(clip(QB[j, i, :, 0])); A["q50"] += r2(M["stack"][j, i]); A["q95"] += r2(clip(QB[j, i, :, 6]))
        A["dnn"] += r2(M["dnn"][j, i]) if DNN is not None else []
for k, m in months.items():
    json.dump(m, open(os.path.join(R, f"{k}.json"), "w", encoding="utf-8"), separators=(",", ":"))
json.dump({"months": sorted(months), "first": str(D[0].date()), "last": FE, "dnn": DNN is not None},
          open(os.path.join(R, "index.json"), "w", encoding="utf-8"))
print("research months", len(months), "dnn", DNN is not None)
