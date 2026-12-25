# -*- coding: utf-8 -*-
"""Evaluate the EPF benchmark suite.
Reads out_bench/{fold}_{method}.npy (365,9,48) and per-area parts out_bench/parts/{fold}_{method}_a{a}.npy (365,48)
(+ _val for the validation window), Transformer predictions out_fc/{fold}_base[_r30]_s{0,1,2}.npy (seed mean),
LEAR from xp/out_lear_fc/{fold}_base_a{a}.npy (coordinator's AOBA run; included if present).
Per method x fold: MAE, rMAE vs d-1 persistence (per area, then averaged), high-price-slot MAE (actual >= 1.5 x that
day's area mean), floor-price-slot MAE (actual <= 0.01), DM test vs the Transformer (monthly refit): daily loss
differential of the mean absolute error over 9x48, Newey-West HAC variance, two-sided p.
Combinations (members chosen on the validation window only, models trained on Fd.tr):
  combo_top3val : mean of the 3 best non-naive methods by validation MAE
  qra_top5val   : Quantile Regression Averaging (median, per area, intercept + weights) over the 5 best methods,
                  fitted on their validation-window forecasts only, applied to the test forecasts.
FY2025 blog table: 2025-04-01..2026-03-31, rMAE averaged over 10 series (9 areas + system price proxy = 9-area mean).
python evaluate_bench.py [--tf-dir ../out_fc]"""
import argparse, glob, os, json, re
import numpy as np, pandas as pd
from scipy import stats
from bench_common import *

ap = argparse.ArgumentParser(); ap.add_argument("--tf-dir", default=os.path.join(XP, "out_fc"))
ap.add_argument("--lear-dir", default=os.path.join(XP, "out_lear_fc")); args = ap.parse_args()
B = Base(); dates = pd.DatetimeIndex(B.dates)
PARTS = os.path.join(OUT, "parts")

# method -> (family, exog used Y/N, training / refit setting)
X1, ONCE, R30 = "Y", "train once (Fd.tr, early stop/HP on Fd.va)", "refit every 30 test days"
META = {
    "naive_d1": ("naive", "N", "d-1 persistence"), "naive_d7": ("naive", "N", "d-7"), "naive_site": ("naive", "N", "Mon/Sat/Sun d-7 else d-1"),
    "lear_rc7": ("linear", X1, "LEAR, 4 windows, recalibrated weekly (AOBA)"),
    "lear_hjks_rc7": ("linear", X1, "LEAR + lagged HJKS supply features, recalibrated weekly (AOBA)"),
    "lear_rc1": ("linear", X1, "LEAR, 4 windows, recalibrated daily (Lago protocol, AOBA)"),
    "lear_hjks_rc1": ("linear", X1, "LEAR + lagged HJKS supply features, recalibrated daily (AOBA)"),
    "ridge": ("linear", X1, ONCE), "ridge_r30": ("linear", X1, R30), "enet": ("linear", X1, ONCE), "enet_r30": ("linear", X1, R30),
    "arx": ("statistical", X1, ONCE), "arx_r30": ("statistical", X1, R30),
    "arimax_slot": ("statistical", X1, "fit once on 3y before Fd.va, applied forward daily"),
    "ets_slot": ("statistical", "N", "fit once on 3y before Fd.va, applied forward daily"),
    "mstl": ("statistical", "N", "refit every origin, 8-week context"), "tbats": ("statistical", "N", "refit every origin, 4-week context"),
    "prophet": ("statistical", X1, "refit every 30 days on previous 2y"),
    "lgbm": ("tree", X1, ONCE), "lgbm_r30": ("tree", X1, R30), "xgb": ("tree", X1, ONCE), "xgb_r30": ("tree", X1, R30),
    "rf": ("tree", X1, ONCE), "rf_r30": ("tree", X1, R30), "et": ("tree", X1, ONCE), "hgb": ("tree", X1, ONCE),
    "catboost": ("tree", X1, ONCE), "svr_rbf": ("kernel/neighbour", X1, ONCE), "svr_lin": ("kernel/neighbour", X1, ONCE),
    "knn": ("kernel/neighbour", X1, ONCE), "knn_r30": ("kernel/neighbour", X1, R30),
    "elm": ("MLP", X1, ONCE), "elm_r30": ("MLP", X1, R30), "dnn": ("MLP", X1, ONCE), "dnn_r30": ("MLP", X1, R30),
    "gru": ("RNN-CNN", X1, ONCE), "lstm": ("RNN-CNN", X1, ONCE), "bilstm": ("RNN-CNN", X1, ONCE), "cnnlstm": ("RNN-CNN", X1, ONCE),
    "s2s_att": ("RNN-CNN", X1, ONCE), "vmdlstm": ("decomposition hybrid", X1, ONCE + "; causal per-origin VMD"),
    "ceemdanlstm": ("decomposition hybrid", X1, ONCE + "; causal per-origin CEEMDAN"),
    "chronos2": ("foundation", "N", "zero-shot, ctx 8192 (170 d)"), "chronos2_cov": ("foundation", X1, "zero-shot + covariates, ctx 8192"),
    "timesfm25": ("foundation", "N", "zero-shot, ctx 16128 (336 d)"), "chronosbolt": ("foundation", "N", "zero-shot, ctx 2048"),
    "ttm": ("foundation", "N", "zero-shot, ctx 1536"), "moirai2": ("foundation", "N", "zero-shot (CC-BY-NC, research only)"),
    "moirai_cov": ("foundation", X1, "zero-shot + covariates (CC-BY-NC, research only)"),
    "llm_noctx": ("LLM", "N", "Qwen2.5-7B-Instruct zero-shot, fold 2026 only"), "llm_ctx": ("LLM", X1, "Qwen2.5-7B-Instruct + text context, fold 2026 only"),
    "TF_project_norefit": ("Transformer (project)", X1, ONCE), "TF_project_r30": ("Transformer (project)", X1, R30),
    "combo_top3val": ("combination", "-", "mean of top-3 by val MAE"), "qra_top5val": ("combination", "-", "QRA on top-5, fit on val"),
}
NF_FAM = {"NHITS": "MLP", "NBEATSx": "MLP", "TiDE": "MLP", "TSMixerx": "MLP", "DLinear": "linear", "NLinear": "linear",
          "TFT": "Transformer-family", "PatchTST": "Transformer-family", "iTransformer": "Transformer-family",
          "Informer": "Transformer-family", "Autoformer": "Transformer-family", "FEDformer": "Transformer-family",
          "VanillaTransformer": "Transformer-family", "TimesNet": "CNN", "TCN": "RNN-CNN", "DeepAR": "RNN-CNN", "TimeLLM": "LLM"}
NF_NOEXOG = {"PatchTST", "DLinear", "NLinear", "TimeLLM"}


def meta(m):
    if m.startswith("nf_"):
        k = m[3:]; return NF_FAM.get(k, "?"), "N" if k in NF_NOEXOG else X1, "neuralforecast, " + ONCE
    return META.get(m, ("?", "?", "?"))


def times():
    """approximate compute time per (fold, method) in seconds: logged 'sec' or summed over area processes."""
    T = {}
    for f in glob.glob(os.path.join(OUT, "log_bench*.jsonl")):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            if "sec" in r: T[(r["fold"], r["method"])] = r["sec"]
    for fn in glob.glob(os.path.join(PARTS, "stat_time.jsonl")):
        for l in open(fn):
            r = json.loads(l); k = (r["fold"], r["model"]); T[k] = T.get(k, 0) + r["sec"]
    # per-area processes (trees, classic): "DONE <model> <fold> a<k> <sec>s" log lines, summed over areas;
    # the time covers the train-once grid and, where run, the r30 refits
    for fn in glob.glob(os.path.join(OUT, "logs_*", "*.txt")):
        for l in open(fn, encoding="utf-8", errors="ignore"):
            m_ = re.match(r"^DONE (\S+) (\d{4}-\d\d-\d\d) a\d (\d+)s", l)
            if m_:
                for k in [(m_.group(2), m_.group(1)), (m_.group(2), m_.group(1) + "_r30")]: T[k] = T.get(k, 0) + float(m_.group(3))
    return T


def load_parts(fe):
    M, V = {}, {}
    names = {re.sub(r"_a\d(_val)?\.npy$", "", os.path.basename(f))[len(fe) + 1:] for f in glob.glob(os.path.join(PARTS, f"{fe}_*_a?.npy"))}
    for n in names:
        fl = [os.path.join(PARTS, f"{fe}_{n}_a{a}.npy") for a in range(NA)]
        if all(os.path.exists(f) for f in fl): M[n] = np.stack([np.load(f) for f in fl], 1)
        fv = [os.path.join(PARTS, f"{fe}_{n}_a{a}_val.npy") for a in range(NA)]
        if all(os.path.exists(f) for f in fv): V[n] = np.stack([np.load(f) for f in fv], 1)
    return M, V


def qra(members, V, M, Fd):
    from sklearn.linear_model import QuantileRegressor
    out = np.zeros_like(M[members[0]]); Yv = B.AP[Fd.va]
    for a in range(NA):
        Xv = np.stack([V[n][:, a].ravel() for n in members], 1); Xt = np.stack([M[n][:, a].ravel() for n in members], 1)
        q = QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs").fit(Xv, Yv[:, a].ravel())
        out[:, a] = q.predict(Xt).reshape(-1, S)
    return out


LLM = {}


def load(fe):
    Fd = Fold(B, fe); M = dict(naive_preds(B, Fd.test)); V = dict(naive_preds(B, Fd.va))
    for f in sorted(glob.glob(os.path.join(OUT, f"{fe}_*.npy"))):
        n = os.path.basename(f)[len(fe) + 1:-4]
        if n.endswith("_val"): V[n[:-4]] = np.load(f); continue
        if n.startswith("llm_"): LLM.setdefault(fe, {})[n] = np.load(f); continue   # subsample of days -> separate table
        M[n] = np.load(f)
    pm, pv = load_parts(fe); M.update(pm); V.update(pv)
    for tag, pat in [("TF_project_norefit", "base_s"), ("TF_project_r30", "base_r30_s")]:
        fs = [os.path.join(args.tf_dir, f"{fe}_{pat}{s}.npy") for s in range(3)]
        if all(os.path.exists(f) for f in fs): M[tag] = np.mean([np.load(f) for f in fs], 0)
    for tag, d_, v in [("lear_rc7", args.lear_dir, "base"), ("lear_hjks_rc7", args.lear_dir, "lag_hjks"),
                       ("lear_rc1", os.path.join(XP, "out_lear_d1"), "base"), ("lear_hjks_rc1", os.path.join(XP, "out_lear_d1"), "lag_hjks")]:
        fl = [os.path.join(d_, f"{fe}_{v}_a{a}.npy") for a in range(NA)]
        if all(os.path.exists(f) for f in fl):
            P = np.stack([np.load(f) for f in fl], 1).astype(float)
            bad = ~np.isfinite(P)
            if bad.any(): P[bad] = B.AP[Fd.test - 1][bad]; print(f"[{fe}] {tag}: {int(bad.sum())} non-finite values -> d-1 price")
            M[tag] = P
    Yv = B.AP[Fd.va]
    vm = {n: np.abs(p - Yv).mean() for n, p in V.items() if not n.startswith("naive") and n in M and p.shape[0] == len(Fd.va)}
    rank = sorted(vm, key=vm.get)
    if len(rank) >= 3: M["combo_top3val"] = np.mean([M[n] for n in rank[:3]], 0)
    if len(rank) >= 5: M["qra_top5val"] = qra(rank[:5], V, M, Fd)
    return Fd, M, vm, rank


def dm(e1, e2, lag=None):
    """e*: (T,...) absolute errors. loss differential per day = mean(e1) - mean(e2). returns (stat, p two-sided)."""
    d = e1.reshape(len(e1), -1).mean(1) - e2.reshape(len(e2), -1).mean(1); T = len(d)
    lag = lag if lag is not None else int(np.floor(4 * (T / 100) ** (2 / 9)))
    u = d - d.mean(); g = [u @ u / T] + [u[k:] @ u[:-k] / T for k in range(1, lag + 1)]
    var = g[0] + 2 * sum((1 - k / (lag + 1)) * g[k] for k in range(1, lag + 1))
    st = d.mean() / np.sqrt(var / T); return st, 2 * (1 - stats.norm.cdf(abs(st)))


TT = times(); rows, combos, ALL = [], {}, {}
for fe in FOLDS:
    Fd, M, vm, rank = load(fe); combos[fe] = (rank[:5], {k: round(vm[k], 3) for k in rank})
    Y = B.AP[Fd.test]; pers = B.AP[Fd.test - 1]; ALL[fe] = M
    hi = Y >= 1.5 * Y.mean(2, keepdims=True); lo = Y <= 0.01
    ref = M.get("TF_project_r30")
    for n, P in M.items():
        e = np.abs(Y - P); fam, ex, st_ = meta(n)
        r = dict(fold=fe, method=n, family=fam, exog=ex, MAE=e.mean(),
                 rMAE=np.mean([e[:, a].mean() / np.abs(Y[:, a] - pers[:, a]).mean() for a in range(NA)]),
                 MAE_high=e[hi].mean(), MAE_floor=e[lo].mean() if lo.any() else np.nan, val_MAE=vm.get(n, np.nan))
        if ref is not None and n != "TF_project_r30":
            s, p = dm(e, np.abs(Y - ref)); r["DM_stat"] = s; r["DM_p"] = p
        r["compute_min"] = TT.get((fe, n), np.nan) / 60; r["setting"] = st_
        rows.append(r)
    print(f"[{fe}] high-price slots {int(hi.sum())}, floor-price slots {int(lo.sum())}")
R = pd.DataFrame(rows)
pd.set_option("display.width", 300); pd.set_option("display.max_rows", 500); pd.set_option("display.max_colwidth", 60)
for fe in FOLDS:
    print(f"\n=== fold {fe} (test {dates[Fold(B, fe).test[0]].date()}..{fe}) ===   DM_stat > 0: method worse than TF_project_r30")
    print(R[R.fold == fe].drop(columns="fold").sort_values("MAE").round(3).to_string(index=False))
    print("top-5 by validation MAE (combination members):", combos[fe][0])
R.to_csv(os.path.join(OUT, "bench_metrics.csv"), index=False)

# ---------- FY2025 blog format ----------
ix = np.where((dates >= "2025-04-01") & (dates <= "2026-03-31"))[0]
Y, SP = B.AP[ix], B.SP[ix]
mae = lambda y, p: np.mean(np.abs(y - p))
pers = [mae(Y[:, a], B.AP[ix - 1, a]) for a in range(NA)]; pers_sp = mae(SP, B.SP[ix - 1])
names = [n for n in ALL[FOLDS[0]] if n in ALL[FOLDS[1]]]
brows = []
for n in names:
    P = np.full(B.AP.shape, np.nan)
    for fe in FOLDS:
        Fd = Fold(B, fe); P[Fd.test] = ALL[fe][n]
    P = P[ix]
    sp_pred = B.SP[ix - 1] if n == "naive_d1" else B.SP[ix - 7] if n == "naive_d7" else P.mean(1)
    rr = [mae(Y[:, a], P[:, a]) / pers[a] for a in range(NA)] + [mae(SP, sp_pred) / pers_sp]
    brows.append(dict(method=n, family=meta(n)[0], exog=meta(n)[1], rMAE_10series=np.mean(rr), n_beat_persistence=int(sum(x < 1 for x in rr)),
                      MAE_9area=np.mean([mae(Y[:, a], P[:, a]) for a in range(NA)]), MAE_system=mae(SP, sp_pred)))
BR = pd.DataFrame(brows).sort_values("rMAE_10series")
print(f"\n=== FY2025 (2025-04-01..2026-03-31, {len(ix)} days), blog format ===")
print(BR.round(3).to_string(index=False))
print("Blog reference (zero-shot, price only): Chronos-2 0.822, TimesFM 2.5 0.826, Granite TTM 0.934, LightGBM 1.090, "
      "ElasticNet 1.096, MSTL 1.118, weekly naive 1.229")
BR.to_csv(os.path.join(OUT, "bench_fy2025.csv"), index=False)

# ---------- LLM ablation (random subsample of test days, fold 2026-12-05) ----------
for fe, L in LLM.items():
    Fd = Fold(B, fe); M = ALL[fe]; Y = B.AP[Fd.test]; pers = B.AP[Fd.test - 1]
    dn = np.all([~np.isnan(P[:, 0, 0]) for P in L.values()], 0)
    Yd = Y[dn]; hi = Yd >= 1.5 * Yd.mean(2, keepdims=True); lo = Yd <= 0.01
    info = {}
    for l in open(os.path.join(OUT, "log_bench.jsonl"), encoding="utf-8"):
        j = json.loads(l)
        if j.get("fold") == fe and j.get("method", "").startswith("llm_"): info[j["method"]] = j
    lrows = []
    for n, P in list(L.items()) + [(k, M[k]) for k in ["naive_d1", "naive_d7", "chronos2", "chronos2_cov", "lear_rc7", "lear_rc1", "TF_project_norefit", "TF_project_r30"] if k in M]:
        e = np.abs(Yd - P[dn])
        lrows.append(dict(method=n, MAE=e.mean(), rMAE=np.mean([e[:, a].mean() / np.abs(Yd[:, a] - pers[dn][:, a]).mean() for a in range(NA)]),
                          MAE_high=e[hi].mean(), MAE_floor=e[lo].mean() if lo.any() else np.nan,
                          fail_rate=info.get(n, {}).get("fail_rate", np.nan), sample_fail_rate=info.get(n, {}).get("sample_fail_rate", np.nan)))
    LR = pd.DataFrame(lrows)
    print(f"\n=== LLM ablation, fold {fe}: {int(dn.sum())} random test days x 9 areas (high-price slots {int(hi.sum())}, floor slots {int(lo.sum())}) ===")
    print(LR.round(3).to_string(index=False))
    LR.to_csv(os.path.join(OUT, f"bench_llm_{fe}.csv"), index=False)
