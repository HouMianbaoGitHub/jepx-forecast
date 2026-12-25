# -*- coding: utf-8 -*-
"""Classical / linear ML benchmarks, one process per (model, fold, area). Features = run_xp_lear.py base x(d) (396)
unless stated. Linear / kernel / neighbour models use LEAR's preprocessing: z = asinh((x - mean)/std) on inputs and
target (training-window stats), predictions mapped back with sinh. Light HP grid chosen on Fd.va (val MAE).
  ridge    : Ridge, multi-output 48, alpha grid                                      (+ ridge_r30)
  enet     : ElasticNet (sklearn, independent per slot, shared alpha/l1_ratio) grid   (+ enet_r30)
  arx      : expert ARX per slot (Weron/Ziel style): asinh price of same slot d-1, d-2, d-7, d-1 min/max/mean,
             system price d-1 same slot, target-day forecast temperature/irradiance/wind at the slot's hour +
             national irradiance, 7 dow dummies + holiday; OLS (ridge 1e-6)              (+ arx_r30)
  svr_rbf  : SVR RBF per slot, C grid {1, 10}, epsilon 0.05 (z units), gamma 'scale'
  svr_lin  : LinearSVR per slot, C grid {0.01, 0.1}
  knn      : KNeighborsRegressor multi-output on z features, k grid {5,10,20,40}, distance weights
  et       : ExtraTrees multi-output (raw features), 300 trees, max_features .33, min_samples_leaf grid {1,5}
  hgb      : sklearn HistGradientBoosting per slot, absolute_error, lr .05, max_iter 2000, internal early stopping
             (10% random split of the training window), max_leaf_nodes grid {15, 63}
  catboost : CatBoost MultiRMSE (48 outputs) on z target, depth grid {6, 8}, lr .05, 3000 it, early stop on Fd.va
  elm      : extreme learning machine: random tanh layer (n_hidden grid {500, 2000}) + ridge, mean of 5 seeds (+ elm_r30)
python run_classic.py --model ridge --fold 2025-12-05 --area 0 [--threads 4]"""
import argparse, os, time, json
from bench_common import *

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--fold", required=True); ap.add_argument("--area", type=int, required=True)
ap.add_argument("--threads", type=int, default=4)
args = ap.parse_args(); MDL, a = args.model, args.area
PARTS = os.path.join(OUT, "parts"); os.makedirs(PARTS, exist_ok=True)
t0 = time.time(); B = Base(); Y = B.AP[:, a]
REFIT = MDL in ("ridge", "enet", "arx", "elm", "knn")

if MDL == "arx":
    _, WT = fill_weather(B); D = B.D
    X3 = np.zeros((D, S, 16))
    for d in range(9, D):
        p1 = B.AP[d - 1, a]
        for s in range(S):
            h = s // 2
            X3[d, s] = [B.AP[d - 1, a, s], B.AP[d - 2, a, s], B.AP[d - 7, a, s], p1.min(), p1.max(), p1.mean(), B.SP[d - 1, s],
                        WT[d, a, 0, h], WT[d, a, 1, h], WT[d, a, 2, h], WT[d, :, 1, h].mean(), *B.CAL[d, [7]], 0, 0, 0, 0]
    DOW = B.CAL[:, :7]
    X = None
else:
    X = lear_X(B)[:, a]


def zfit(Xtr):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    return lambda Z: np.arcsinh((Z - mu) / sd)


GRIDS = {"ridge": [dict(alpha=x) for x in [0.1, 1, 10, 100, 1000]],
         "enet": [dict(alpha=al, l1_ratio=l1) for al in [1e-3, 1e-2, 1e-1] for l1 in [0.1, 0.5, 0.9]],
         "arx": [dict()], "svr_rbf": [dict(C=1), dict(C=10)], "svr_lin": [dict(C=0.01), dict(C=0.1)],
         "knn": [dict(n_neighbors=k) for k in [5, 10, 20, 40]], "et": [dict(min_samples_leaf=1), dict(min_samples_leaf=5)],
         "hgb": [dict(max_leaf_nodes=15), dict(max_leaf_nodes=63)], "catboost": [dict(depth=6), dict(depth=8)],
         "elm": [dict(n_hidden=500), dict(n_hidden=2000)]}


def fit_predict(hp, tr, va, pred):
    """returns val_pred (len(va),48), pred (len(pred),48)"""
    ym, ys = Y[tr].mean(), Y[tr].std() + 1e-9
    zy = lambda y: np.arcsinh((y - ym) / ys); iy = lambda z: np.sinh(z) * ys + ym
    if MDL == "arx":
        from sklearn.linear_model import Ridge
        pv, pp = np.zeros((len(va), S)), np.zeros((len(pred), S))
        for s in range(S):
            F = lambda dd: np.column_stack([X3[dd, s, :12], DOW[dd]])
            Ft = F(tr); mu, sd = Ft.mean(0), Ft.std(0) + 1e-6
            zz = lambda dd: np.column_stack([np.arcsinh((F(dd)[:, :11] - mu[:11]) / sd[:11]), F(dd)[:, 11:]])
            m = Ridge(alpha=1e-6).fit(zz(tr), zy(Y[tr, s]))
            pv[:, s], pp[:, s] = iy(m.predict(zz(va))), iy(m.predict(zz(pred)))
        return pv, pp
    if MDL in ("et",):
        from sklearn.ensemble import ExtraTreesRegressor
        m = ExtraTreesRegressor(n_estimators=300, max_features=0.33, n_jobs=args.threads, random_state=0, **hp).fit(X[tr], Y[tr])
        return m.predict(X[va]), m.predict(X[pred])
    z = zfit(X[tr]); Ztr, Zva, Zp, Ytr = z(X[tr]), z(X[va]), z(X[pred]), zy(Y[tr])
    if MDL == "ridge":
        from sklearn.linear_model import Ridge
        m = Ridge(**hp).fit(Ztr, Ytr)
    elif MDL == "enet":
        from sklearn.linear_model import ElasticNet
        m = ElasticNet(max_iter=5000, tol=1e-3, **hp).fit(Ztr, Ytr)
    elif MDL == "knn":
        from sklearn.neighbors import KNeighborsRegressor
        m = KNeighborsRegressor(weights="distance", n_jobs=args.threads, **hp).fit(Ztr, Ytr)
    elif MDL == "catboost":
        from catboost import CatBoostRegressor
        m = CatBoostRegressor(loss_function="MultiRMSE", iterations=3000, learning_rate=0.05, thread_count=args.threads,
                              verbose=False, random_seed=0, od_type="Iter", od_wait=100, **hp)
        m.fit(Ztr, Ytr, eval_set=(Zva, zy(Y[va])), use_best_model=True)
    elif MDL == "elm":
        from sklearn.linear_model import Ridge
        pv, pp = [], []
        for seed in range(5):
            rng = np.random.default_rng(seed); Wr = rng.normal(0, 1 / np.sqrt(Ztr.shape[1]), (Ztr.shape[1], hp["n_hidden"]))
            br = rng.normal(0, 1, hp["n_hidden"]); H = lambda Z: np.tanh(Z @ Wr + br)
            r = Ridge(alpha=1.0).fit(H(Ztr), Ytr); pv.append(r.predict(H(Zva))); pp.append(r.predict(H(Zp)))
        return iy(np.mean(pv, 0)), iy(np.mean(pp, 0))
    else:   # per-slot models
        pv, pp = np.zeros((len(va), S)), np.zeros((len(pred), S))
        for s in range(S):
            if MDL == "svr_rbf":
                from sklearn.svm import SVR
                m = SVR(kernel="rbf", epsilon=0.05, gamma="scale", cache_size=2000, **hp).fit(Ztr, Ytr[:, s])
            elif MDL == "svr_lin":
                from sklearn.svm import LinearSVR
                m = LinearSVR(epsilon=0.0, max_iter=20000, dual="auto", random_state=0, **hp).fit(Ztr, Ytr[:, s])
            elif MDL == "hgb":
                from sklearn.ensemble import HistGradientBoostingRegressor
                m = HistGradientBoostingRegressor(loss="absolute_error", learning_rate=0.05, max_iter=2000, early_stopping=True,
                                                  validation_fraction=0.1, n_iter_no_change=50, random_state=0, **hp).fit(X[tr], Y[tr, s])
                pv[:, s], pp[:, s] = m.predict(X[va]), m.predict(X[pred]); continue
            pv[:, s], pp[:, s] = iy(m.predict(Zva)), iy(m.predict(Zp))
        return pv, pp
    return iy(m.predict(Zva)), iy(m.predict(Zp))


Fd = Fold(B, args.fold); best = None
for hp in GRIDS[MDL]:
    pv, pp = fit_predict(hp, Fd.tr, Fd.va, Fd.test); v = np.abs(pv - Y[Fd.va]).mean()
    print(f"{MDL} {args.fold} a{a} {hp} val {v:.3f} test {np.abs(pp - Y[Fd.test]).mean():.3f} {time.time()-t0:.0f}s", flush=True)
    if best is None or v < best[0]: best = (v, hp, pv, pp)
v, hp, pv, pp = best
np.save(os.path.join(PARTS, f"{args.fold}_{MDL}_a{a}.npy"), pp.astype(np.float32))
np.save(os.path.join(PARTS, f"{args.fold}_{MDL}_a{a}_val.npy"), pv.astype(np.float32))
t1 = time.time() - t0
if REFIT:
    out = []
    for i0, i1 in refit_chunks(30):
        F2 = Fold(B, args.fold); F2.shift(i0)
        _, p = fit_predict(hp, F2.tr, F2.va, F2.test[: i1 - i0]); out.append(p)
    pr = np.concatenate(out); np.save(os.path.join(PARTS, f"{args.fold}_{MDL}_r30_a{a}.npy"), pr.astype(np.float32))
    print(f"r30 test {np.abs(pr - Y[Fd.test]).mean():.3f}", flush=True)
with open(os.path.join(PARTS, "hp.jsonl"), "a") as f:
    f.write(json.dumps(dict(fold=args.fold, model=MDL, area=a, hp=hp, val=float(v), sec_once=t1, sec_total=time.time() - t0)) + "\n")
print(f"DONE {MDL} {args.fold} a{a} {time.time()-t0:.0f}s", flush=True)
