# -*- coding: utf-8 -*-
"""Tree benchmarks: LightGBM / XGBoost (one model per area x slot, direct 48 outputs) and Random Forest
(one multi-output model per area). Features = run_xp_lear.py base x(d) (396 dims, raw units).
Light HP choice on the validation window (per area), then:
  {model}      : trained once on Fd.tr (early stopping on Fd.va), predicts the 365 test days
  {model}_r30  : refit every 30 test days on all days before the chunk (last 120 = early-stopping val)
python run_trees.py --model lgbm|xgb|rf --fold 2025-12-05 --area 0 [--threads 2]
writes out_bench/parts/{fold}_{model}[_r30]_a{area}.npy (+ _val)"""
import argparse, os, time, json
from bench_common import *

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--fold", required=True); ap.add_argument("--area", type=int, required=True)
ap.add_argument("--threads", type=int, default=2); ap.add_argument("--no-refit", action="store_true")
ap.add_argument("--r30-only", default=None, help="JSON of the HPs chosen in the train-once run: skip the grid, only do the 30-day refits")
args = ap.parse_args()
if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"SKIP_{args.model}")): raise SystemExit(f"skip {args.model} (runs elsewhere)")
PARTS = os.path.join(OUT, "parts"); os.makedirs(PARTS, exist_ok=True)
t0 = time.time(); B = Base(); X = lear_X(B); a = args.area; Y = B.AP[:, a]

GRID = {"lgbm": [dict(num_leaves=15), dict(num_leaves=63)],
        "xgb": [dict(max_depth=4), dict(max_depth=8)],
        "rf": [dict(min_samples_leaf=1), dict(min_samples_leaf=5)]}[args.model]


def fit_predict(hp, tr, va, pred_days):
    """returns (val_pred (len(va),48), pred (len(pred_days),48), info)"""
    Xtr, Xva, Xp = X[tr, a], X[va, a], X[pred_days, a]
    if args.model == "rf":
        from sklearn.ensemble import RandomForestRegressor
        m = RandomForestRegressor(n_estimators=300, max_features=0.33, n_jobs=args.threads, random_state=0, **hp).fit(Xtr, Y[tr])
        return m.predict(Xva), m.predict(Xp), {}
    pv, pp, its = np.zeros((len(va), S)), np.zeros((len(pred_days), S)), []
    for s in range(S):
        if args.model == "lgbm":
            import lightgbm as lgb
            m = lgb.LGBMRegressor(objective="l1", n_estimators=3000, learning_rate=0.03, min_child_samples=20, subsample=0.8,
                                  subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, n_jobs=args.threads, verbose=-1, **hp)
            m.fit(Xtr, Y[tr, s], eval_set=[(Xva, Y[va, s])], eval_metric="l1",
                  callbacks=[lgb.early_stopping(100, verbose=False)])
            its.append(m.best_iteration_)
        else:
            import xgboost as xgb
            m = xgb.XGBRegressor(objective="reg:absoluteerror", n_estimators=3000, learning_rate=0.03, subsample=0.8,
                                 colsample_bytree=0.5, min_child_weight=5, tree_method="hist", n_jobs=args.threads,
                                 early_stopping_rounds=100, eval_metric="mae", **hp)
            m.fit(Xtr, Y[tr, s], eval_set=[(Xva, Y[va, s])], verbose=False)
            its.append(m.best_iteration)
        pv[:, s], pp[:, s] = m.predict(Xva), m.predict(Xp)
    return pv, pp, {"mean_best_iter": float(np.mean(its))}


Fd = Fold(B, args.fold)
best = None
for hp in ([] if args.r30_only else GRID):
    pv, pp, info = fit_predict(hp, Fd.tr, Fd.va, Fd.test)
    v = np.abs(pv - Y[Fd.va]).mean()
    print(f"{args.model} {args.fold} a{a} {hp} val {v:.3f} test {np.abs(pp - Y[Fd.test]).mean():.3f} {info} {time.time()-t0:.0f}s", flush=True)
    if best is None or v < best[0]: best = (v, hp, pv, pp)
if args.r30_only:
    hp = json.loads(args.r30_only)
else:
    v, hp, pv, pp = best
    np.save(os.path.join(PARTS, f"{args.fold}_{args.model}_a{a}.npy"), pp.astype(np.float32))
    np.save(os.path.join(PARTS, f"{args.fold}_{args.model}_a{a}_val.npy"), pv.astype(np.float32))
    with open(os.path.join(PARTS, "hp.jsonl"), "a") as f:
        f.write(json.dumps(dict(fold=args.fold, model=args.model, area=a, hp=hp, val=v, sec=time.time() - t0)) + "\n")

if not args.no_refit:
    out = []
    for i0, i1 in refit_chunks(30):
        F2 = Fold(B, args.fold); F2.shift(i0)
        _, p, _ = fit_predict(hp, F2.tr, F2.va, F2.test[: i1 - i0]); out.append(p)
    pr = np.concatenate(out)
    np.save(os.path.join(PARTS, f"{args.fold}_{args.model}_r30_a{a}.npy"), pr.astype(np.float32))
    print(f"r30 test {np.abs(pr - Y[Fd.test]).mean():.3f}", flush=True)
print(f"DONE {args.model} {args.fold} a{a} {time.time()-t0:.0f}s", flush=True)
