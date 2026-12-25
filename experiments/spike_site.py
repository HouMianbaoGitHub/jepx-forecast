# -*- coding: utf-8 -*-
"""网站用高价预警模型（≥30 円/kWh 的概率）：特征只用生产环境每天早上必有的数据（jepxfc/spike.py，研究与网站共用）。
训练样本：5 个测试年的样本外 TF 预测（每月重训版，3 个种子平均），2021-12-06〜2026-12-05。
评价：2025、2026 两个测试年，每 30 天扩展窗口重训（严格样本外）；指标 AUC、Brier、BSS（对气候学）、可靠性、预警命中率/捕捉率。
最后用全部样本训练最终模型 → models/spike_xgb.json、models/spike_meta.json（拷到网站仓库）。
python spike_site.py"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.dirname(HERE), os.path.dirname(os.path.dirname(HERE))): sys.path.insert(0, p)   # 找 jepxfc（GPU 上 jepx_work/，本地仓库根目录）
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import roc_auc_score
from xpdata import Base, Fold
from jepxfc import spike
from runlog import record

B = Base(); dates = pd.DatetimeIndex(B.dates); months = dates.month.values
FOLDS = ["2022-12-05", "2023-12-05", "2024-12-05", "2025-12-05", "2026-12-05"]
SRC = os.environ.get("XP_SPIKE_SRC", "tf")          # tf：旧 Transformer（out_fc）；p3：6 構造アンサンブル（out_p3）
PAT = {"tf": "out_fc/{f}_base_r30_s{s}.npy", "p3": "out_p3/{f}_base_yt1x5_r30_s{s}.npy"}[SRC]
TF = np.full(B.AP.shape, np.nan)
for f in FOLDS:
    TF[Fold(B, f).test] = np.mean([np.load(PAT.format(f=f, s=s)) for s in range(3)], 0)
days = [d for d in range(B.D) if np.isfinite(TF[d]).all() and d >= 28]
X = np.concatenate([spike.features(B.AP, B.CAL, months, TF[d], d) for d in days])
y = np.concatenate([(B.AP[d] >= spike.THR).ravel() for d in days]).astype(int)
dd = np.repeat(dates[days].values, 9 * 48); dd = pd.DatetimeIndex(dd)
print(f"样本 {len(y)} 行（{dates[days[0]].date()}〜{dates[days[-1]].date()}），高价率 {y.mean():.3%}", flush=True)
P = dict(n_estimators=400, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
         tree_method="hist", n_jobs=16, objective="binary:logistic")
A = X[:, 0].astype(int); Sl = X[:, 1].astype(int); Mo = X[:, spike.NAMES.index("month")].astype(int)
res = {}
for fe in ["2025-12-05", "2026-12-05"]:
    TE = pd.Timestamp(fe); TS = TE - pd.Timedelta(days=364)
    p = np.full(len(y), np.nan); clim = np.full(len(y), np.nan)
    for t0 in pd.date_range(TS, TE, freq="30D"):
        tr = dd < t0; te = (dd >= t0) & (dd < t0 + pd.Timedelta(days=30)) & (dd <= TE)
        p[te] = xgb.XGBClassifier(**P).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        h = tr & (dd >= t0 - pd.Timedelta(days=1095))                   # 气候学：最近 3 年同区、同时段、同月的频率
        f = pd.Series(y[h]).groupby([A[h], Sl[h], Mo[h]]).mean()
        clim[te] = f.reindex(pd.MultiIndex.from_arrays([A[te], Sl[te], Mo[te]])).fillna(y[h].mean()).values
    m = (dd >= TS) & (dd <= TE); yt, pt, ct = y[m], p[m], clim[m]
    br = np.mean((pt - yt) ** 2); bc = np.mean((ct - yt) ** 2)
    r = dict(rate=float(yt.mean()), auc=float(roc_auc_score(yt, pt)), brier=float(br), bss=float(1 - br / bc), auc_clim=float(roc_auc_score(yt, ct)))
    for c in (0.2, 0.3, 0.5, 0.7):
        al = pt >= c; tp = (al & (yt == 1)).sum()
        r[f"alert{c}"] = dict(n=int(al.sum()), precision=float(tp / max(al.sum(), 1)), recall=float(tp / max(yt.sum(), 1)))
    bins = pd.cut(pt, [0, .05, .1, .2, .3, .5, .7, 1.0], include_lowest=True)
    r["reliability"] = [dict(bin=str(k), n=int(len(g)), mean_p=round(float(g.p.mean()), 3), freq=round(float(g.y.mean()), 3))
                        for k, g in pd.DataFrame({"p": pt, "y": yt}).groupby(bins, observed=True)]
    res[fe] = r
    print(f"\n== 测试年 {fe}：高价率 {r['rate']:.2%}  AUC {r['auc']:.3f}（气候学 {r['auc_clim']:.3f}）  Brier {br:.4f}  BSS {r['bss']:+.3f}", flush=True)
    for c in (0.2, 0.3, 0.5, 0.7):
        a_ = r[f"alert{c}"]; print(f"   阈值 {c}：预警 {a_['n']} 次，命中率 {a_['precision']:.2f}，捕捉率 {a_['recall']:.2f}")
    print("   可靠性：" + "；".join(f"{x['bin']} n={x['n']} 预测 {x['mean_p']:.2f} 实际 {x['freq']:.2f}" for x in r["reliability"]))
    np.save(f"out_fc/spike_site_{SRC}_{fe}.npy", np.stack([pt, yt]).astype(np.float32))

# 最终模型：全部样本
os.makedirs("out_spike", exist_ok=True)
final = xgb.XGBClassifier(**P).fit(X, y); final.save_model("out_spike/spike_xgb.json")
meta = dict(created=time.strftime("%Y-%m-%d %H:%M"), threshold_jpy=spike.THR, features=spike.NAMES,
            train_from=str(dd.min().date()), train_to=str(dd.max().date()), n_rows=int(len(y)), base_rate=float(y.mean()),
            alert_levels={"high": 0.5, "watch": 0.2}, eval=res, xgboost=xgb.__version__,
            note={"tf": "Transformer 出力（月次再学習・3 seed 平均）のアウトオブサンプル予測で学習。",
                      "p3": "P3（構造の異なる Transformer 6 本の平均、月次再学習）のアウトオブサンプル予測で学習。"}[SRC])
json.dump(meta, open("out_spike/spike_meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
ri = np.random.default_rng(0).choice(len(y), 2000, replace=False)       # 本番の自己検証用（jepxfc.spike.load）
np.savez("out_spike/spike_check.npz", X=X[ri], p=final.predict_proba(X[ri])[:, 1], xgb=xgb.__version__)
record("out_spike/spike_xgb.json", {}, eval_auc_2026=res["2026-12-05"]["auc"], eval_bss_2026=res["2026-12-05"]["bss"])
print("\n最终模型已保存 out_spike/spike_xgb.json", flush=True)
