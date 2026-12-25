# -*- coding: utf-8 -*-
"""Time-series foundation models, one forecast of 48 half-hourly steps per (day, area) from that day's 00:00 origin.
  chronos2      : Chronos-2 (amazon/chronos-2), zero-shot univariate, context = last min(365 d, model max) of the area price
  chronos2_cov  : Chronos-2 with covariates: past-only = system price, volume; known-future = area temperature /
                  irradiance / wind + national irradiance (history = B.W actual, target day = B.WT day-before forecast,
                  hourly values repeated per half-hour) + calendar (dow sin/cos, holiday, time-of-day sin/cos)
  timesfm25     : TimesFM 2.5 200M (google/timesfm-2.5-200m-pytorch), zero-shot univariate
  chronosbolt   : Chronos-Bolt base, zero-shot univariate
Point forecast = median. Writes test (365 days) and validation (120 days) predictions.
python run_tsfm.py --model chronos2 [--ctx-days 365]"""
import argparse, time
import torch
from bench_common import *

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--ctx-days", type=int, default=365)
ap.add_argument("--bs", type=int, default=64)
args = ap.parse_args(); M = args.model
t0 = time.time(); B = Base(); W, WT = fill_weather(B)
CTX = args.ctx_days * S
Yhh = B.AP.transpose(0, 1, 2)          # (D,9,48)
series = [B.AP[:, a].ravel() for a in range(NA)]     # half-hourly, index = d*48+s


if M.startswith("chronos2"):
    from chronos import Chronos2Pipeline
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda")
    CTX = min(CTX, 8192); print("chronos2 context", CTX, getattr(pipe, "model_context_length", None), flush=True)
elif M == "chronosbolt":
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-base", device_map="cuda", torch_dtype=torch.float32)
    CTX = min(CTX, 2048)
elif M == "timesfm25":
    import timesfm
    CTX = min(CTX, 16384 - 256)
    tfm = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    tfm.compile(timesfm.ForecastConfig(max_context=CTX, max_horizon=256, normalize_inputs=True, use_continuous_quantile_head=True,
                                       force_flip_invariance=True, infer_is_positive=True, fix_quantile_crossing=True))

ndays = CTX // S
cal_dow = lambda dd: np.repeat(B.dow[dd], S) * 2 * np.pi / 7
tod = lambda n: np.tile(np.arange(S), n) * 2 * np.pi / S
hh = lambda x: np.repeat(x, 2, -1).ravel()


def inputs_for(days):
    out = []
    for d in days:
        lo = max(0, d - ndays); dd = np.arange(lo, d)
        for a in range(NA):
            y = B.AP[lo:d, a].ravel()
            if M != "chronos2_cov": out.append(y); continue
            past = {"sp": B.SP[lo:d].ravel(), "vol": B.V[lo:d].ravel(),
                    "temp": hh(W[lo:d, a, 0]), "irr": hh(W[lo:d, a, 1]), "wind": hh(W[lo:d, a, 2]), "nat_irr": hh(W[lo:d, :, 1].mean(1)),
                    "dow_s": np.sin(cal_dow(dd)), "dow_c": np.cos(cal_dow(dd)), "hol": np.repeat(B.CAL[lo:d, 7], S),
                    "tod_s": np.sin(tod(len(dd))), "tod_c": np.cos(tod(len(dd)))}
            fut = {"temp": hh(WT[d, a, 0]), "irr": hh(WT[d, a, 1]), "wind": hh(WT[d, a, 2]), "nat_irr": hh(WT[d, :, 1].mean(0)),
                   "dow_s": np.sin(cal_dow([d])), "dow_c": np.cos(cal_dow([d])), "hol": np.repeat(B.CAL[[d], 7], S),
                   "tod_s": np.sin(tod(1)), "tod_c": np.cos(tod(1))}
            out.append({"target": y, "past_covariates": past, "future_covariates": fut})
    return out


def forecast(days):
    res = np.zeros((len(days), NA, S)); step = max(1, args.bs // NA)
    for i in range(0, len(days), step):
        dd = days[i:i + step]; inp = inputs_for(dd)
        if M.startswith("chronos2"):
            q, mean = pipe.predict_quantiles(inp, prediction_length=S, quantile_levels=[0.5], batch_size=args.bs)
            p = np.stack([x[..., 0].float().cpu().numpy().reshape(-1)[:S] for x in q])
        elif M == "chronosbolt":
            q, mean = pipe.predict_quantiles([torch.tensor(x) for x in inp], prediction_length=S, quantile_levels=[0.5])
            p = q[..., 0].cpu().numpy()
        else:
            p, _ = tfm.forecast(horizon=S, inputs=inp); p = np.asarray(p)[:, :S]
        res[i:i + len(dd)] = p.reshape(len(dd), NA, S)
        if i % (step * 20) == 0: print(M, i, len(days), f"{time.time()-t0:.0f}s", flush=True)
    return res


for fe in FOLDS:
    if exists(fe, M): continue
    Fd = Fold(B, fe)
    V = forecast(Fd.va); P = forecast(Fd.test)
    save(fe, M, P, V, dict(ctx=CTX, test_mae=float(np.abs(P - B.AP[Fd.test]).mean()), val_mae=float(np.abs(V - B.AP[Fd.va]).mean()),
                           sec=time.time() - t0))
