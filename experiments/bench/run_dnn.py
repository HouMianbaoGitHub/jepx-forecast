# -*- coding: utf-8 -*-
"""DNN benchmark in the style of epftoolbox (Lago et al. 2021): MLP with 2 hidden layers, inputs = LEAR base features
x(d) of the area (396; asinh of standardised values, train-period stats) + area one-hot (9), 48 outputs; one global
model for all 9 areas. Optuna (TPE) search on the validation window only, then 3 seeds averaged.
  dnn     : trained once on Fd.tr (early stopping on Fd.va)
  dnn_r30 : best HPs, refit every 30 test days (train = all before chunk, last 120 days = early-stopping val)
python run_dnn.py --fold 2025-12-05 [--trials 40]"""
import argparse, time
import torch, torch.nn as nn
from bench_common import *
from bench_torch import *

ap = argparse.ArgumentParser(); ap.add_argument("--fold", required=True); ap.add_argument("--trials", type=int, default=20)
ap.add_argument("--hp", default="", help="JSON of best HPs: skip search and the train-once model, run dnn_r30 only")
args = ap.parse_args(); fe = args.fold
t0 = time.time(); B = Base(); X = lear_X(B); Fd = Fold(B, fe); pm, ps = Fd.pm, Fd.ps
mu, sd = X[Fd.tr].mean((0)), X[Fd.tr].std((0)) + 1e-6          # per (area, feature)
Xz = torch.as_tensor(np.arcsinh((X - mu) / sd), dtype=torch.float32, device=dev)
Yz = torch.as_tensor(np.arcsinh((B.AP - pm) / ps), dtype=torch.float32, device=dev)
EYE = torch.eye(9, device=dev)
bf = lambda d, a: (torch.cat([Xz[d, a], EYE[a]], 1),)
ACT = {"relu": nn.ReLU, "elu": nn.ELU, "tanh": nn.Tanh}


def make(p):
    A = ACT[p["act"]]
    return nn.Sequential(nn.Dropout(p["in_drop"]), nn.Linear(Xz.shape[-1] + 9, p["h1"]), A(), nn.Dropout(p["drop"]),
                         nn.Linear(p["h1"], p["h2"]), A(), nn.Dropout(p["drop"]), nn.Linear(p["h2"], S))


def objective(trial):
    p = dict(h1=trial.suggest_int("h1", 64, 1024, log=True), h2=trial.suggest_int("h2", 32, 512, log=True),
             act=trial.suggest_categorical("act", list(ACT)), drop=trial.suggest_float("drop", 0.0, 0.5),
             in_drop=trial.suggest_float("in_drop", 0.0, 0.3), lr=trial.suggest_float("lr", 1e-4, 3e-3, log=True),
             wd=trial.suggest_float("wd", 1e-6, 1e-2, log=True), bs=trial.suggest_categorical("bs", [128, 256, 512]))
    _, v = fit(make(p), bf, Yz, Fd.tr, Fd.va, pm, ps, lr=p["lr"], wd=p["wd"], bs=p["bs"], seed=0)
    print(f"trial {trial.number} val {v:.3f} {p} {time.time()-t0:.0f}s", flush=True)
    return v


import json
if args.hp:
    p = json.loads(args.hp)
else:
  import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)
  st = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0)); st.optimize(objective, n_trials=args.trials)
  p = {**st.best_params}; print("best", p, st.best_value, f"{time.time()-t0:.0f}s", flush=True)

  pt, pv, vs = [], [], []
  for s in range(3):
      net, v = fit(make(p), bf, Yz, Fd.tr, Fd.va, pm, ps, lr=p["lr"], wd=p["wd"], bs=p["bs"], seed=s)
      pt.append(predict_days(net, bf, Fd.test, pm, ps)); pv.append(predict_days(net, bf, Fd.va, pm, ps)); vs.append(v)
  save(fe, "dnn", np.mean(pt, 0), np.mean(pv, 0), dict(hp=p, val=float(np.mean(vs)), test_mae=float(np.abs(np.mean(pt, 0) - B.AP[Fd.test]).mean())))

parts = []
for i0, i1 in refit_chunks(30):
    F2 = Fold(B, fe); F2.shift(i0); ps_ = []
    for s in range(3):
        net, _ = fit(make(p), bf, Yz, F2.tr, F2.va, pm, ps, lr=p["lr"], wd=p["wd"], bs=p["bs"], seed=s)
        ps_.append(predict_days(net, bf, F2.test[: i1 - i0], pm, ps))
    parts.append(np.mean(ps_, 0))
P = np.concatenate(parts)
save(fe, "dnn_r30", P, None, dict(hp=p, test_mae=float(np.abs(P - B.AP[Fd.test]).mean()), sec=time.time() - t0))
