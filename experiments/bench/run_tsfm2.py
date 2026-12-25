# -*- coding: utf-8 -*-
"""Foundation models that need a separate venv (venv_bench2: uni2ts + granite-tsfm).
  ttm         : IBM Granite TinyTimeMixer r2 (Apache-2.0), zero-shot univariate, context 1536 half-hours (32 days), h=48
  moirai2     : Salesforce Moirai-2.0-R-small (CC-BY-NC-4.0 -> research benchmark only, never production), zero-shot
                univariate, context 3360 (70 days), median of the quantile head
  moirai2_cov : same + covariates: known-future feat_dynamic_real over context+horizon = area temperature / irradiance /
                wind + national irradiance (history B.W actual, target day B.WT day-before forecast; hourly values
                repeated per half-hour), dow sin/cos, holiday, time-of-day sin/cos; past-only = system price, volume
One forecast of 48 steps per (day, area) from the day's 00:00 origin; validation (120 d) and test (365 d) per fold.
python run_tsfm2.py --model ttm"""
import argparse, time
import torch
from bench_common import *

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--bs", type=int, default=72)
args = ap.parse_args(); M = args.model
t0 = time.time(); B = Base(); W, WT = fill_weather(B)
hh = lambda x: np.repeat(x, 2, -1).ravel()

if M == "ttm":
    from tsfm_public.toolkit.get_model import get_model
    CTX = 1536
    net = get_model("ibm-granite/granite-timeseries-ttm-r2", context_length=CTX, prediction_length=S).to("cuda").eval()
else:
    from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module
    CTX = 3360; cov = M == "moirai2_cov"
    net = Moirai2Forecast(module=Moirai2Module.from_pretrained("Salesforce/moirai-2.0-R-small"), prediction_length=S, context_length=CTX,
                          target_dim=1, feat_dynamic_real_dim=9 if cov else 0, past_feat_dynamic_real_dim=2 if cov else 0).to("cuda").eval()
    ql = list(getattr(net.module, "quantile_levels", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])); QI = ql.index(0.5) if 0.5 in ql else len(ql) // 2
    print("quantile levels", ql, "median index", QI, flush=True)
ndays = CTX // S


def covs(d, a):
    dd = np.arange(d - ndays, d + 1)                       # context days + target day
    Wd = np.concatenate([W[d - ndays:d], WT[d:d + 1]])      # history actual, target-day forecast
    dow = np.repeat(B.dow[dd], S) * 2 * np.pi / 7; tod = np.tile(np.arange(S), len(dd)) * 2 * np.pi / S
    f = np.stack([hh(Wd[:, a, 0]), hh(Wd[:, a, 1]), hh(Wd[:, a, 2]), hh(Wd[:, :, 1].mean(1)), np.sin(dow), np.cos(dow),
                  np.repeat(B.CAL[dd, 7], S), np.sin(tod), np.cos(tod)], 1)
    f = (f - f[:-S].mean(0)) / (f[:-S].std(0) + 1e-6)
    pf = np.stack([B.SP[d - ndays:d].ravel(), B.V[d - ndays:d].ravel()], 1); pf = (pf - pf.mean(0)) / (pf.std(0) + 1e-6)
    return f.astype(np.float32), pf.astype(np.float32)


def forecast(days):
    res = np.zeros((len(days), NA, S)); jobs = [(i, d, a) for i, d in enumerate(days) for a in range(NA)]
    for k in range(0, len(jobs), args.bs):
        jb = jobs[k:k + args.bs]
        ys = [B.AP[d - ndays:d, a].ravel().astype(np.float32) for _, d, a in jb]
        with torch.no_grad():
            if M == "ttm":
                x = torch.tensor(np.stack(ys))[:, :, None].cuda()
                p = net(past_values=x).prediction_outputs[:, :S, 0].cpu().numpy()
            else:
                if cov:   # Moirai2Forecast.predict() pads every input to context_length -> call forward() directly
                    cc = [covs(d, a) for _, d, a in jb]; dv = "cuda"
                    pt = torch.tensor(np.stack(ys))[:, :, None].to(dv)
                    fr = torch.tensor(np.stack([c[0] for c in cc])).to(dv); pfr = torch.tensor(np.stack([c[1] for c in cc])).to(dv)
                    q = net(past_target=pt, past_observed_target=torch.ones_like(pt, dtype=torch.bool),
                            past_is_pad=torch.zeros(pt.shape[:2], dtype=torch.bool, device=dv),
                            feat_dynamic_real=fr, observed_feat_dynamic_real=torch.ones_like(fr, dtype=torch.bool),
                            past_feat_dynamic_real=pfr, past_observed_feat_dynamic_real=torch.ones_like(pfr, dtype=torch.bool))
                    p = q[:, QI, :S].reshape(len(jb), S).float().cpu().numpy()
                else:
                    q = net.predict(past_target=[y[:, None] for y in ys])
                    p = np.asarray(q)[:, QI, :S].reshape(len(jb), S)
        for j, (i, d, a) in enumerate(jb): res[i, a] = p[j]
        if (k // args.bs) % 20 == 0: print(M, k, len(jobs), f"{time.time()-t0:.0f}s", flush=True)
    return res


for fe in FOLDS:
    if exists(fe, M): continue
    Fd = Fold(B, fe); V = forecast(Fd.va); P = forecast(Fd.test)
    save(fe, M, P, V, dict(ctx=CTX, test_mae=float(np.abs(P - B.AP[Fd.test]).mean()), val_mae=float(np.abs(V - B.AP[Fd.va]).mean()),
                           sec=time.time() - t0))
