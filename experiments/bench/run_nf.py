# -*- coding: utf-8 -*-
"""Nixtla neuralforecast benchmarks. 9 half-hourly series (one per area), h = 48 from each day's 00:00 origin
(last observation = d-1 23:30, known at issue time). Trained once per fold: training data = everything before the
test period, early stopping on the last 120 days before the test period (val_size), then cross_validation with
n_windows=365, step_size=48, refit=False so every test day is forecast from its own origin.
futr_exog (if the model supports it): area temperature / irradiance / wind (target-day day-before forecast B.WT,
hourly values repeated per half-hour; the same column carries B.WT for past days, which is also known at issue time)
+ national-mean irradiance + calendar (dow sin/cos, holiday, Obon, New Year, day-of-year sin/cos, time-of-day sin/cos).
hist_exog (if supported): system price and volume.
python run_nf.py --fold 2025-12-05 --model NHITS [--max-steps 2000]"""
import argparse, time, inspect
import pandas as pd, torch
from bench_common import *

ap = argparse.ArgumentParser(); ap.add_argument("--fold", required=True); ap.add_argument("--model", required=True)
ap.add_argument("--max-steps", type=int, default=1500); ap.add_argument("--input-days", type=int, default=7)
ap.add_argument("--max-minutes", type=int, default=30); ap.add_argument("--no-exog", action="store_true")
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--scaler", default="robust")
args = ap.parse_args(); fe, name = args.fold, args.model
torch.set_float32_matmul_precision("high")
from neuralforecast import NeuralForecast
from neuralforecast.losses.pytorch import MAE
import neuralforecast.models as nfm

t0 = time.time(); B = Base(); Fd = Fold(B, fe); D = B.D
_, WT = fill_weather(B)
ts = (B.dates.repeat(S) + pd.to_timedelta(np.tile(np.arange(S) * 30, D), unit="min"))
cal = np.repeat(B.CAL, S, 0); tod = np.tile(np.arange(S), D) * 2 * np.pi / S; dow = np.repeat(B.dow, S) * 2 * np.pi / 7
hh = lambda x: np.repeat(x, 2, -1).ravel()           # (D,24) -> half-hourly
FUTR = ["temp", "irr", "wind", "nat_irr", "dow_s", "dow_c", "hol", "obon", "ny", "doy_s", "doy_c", "tod_s", "tod_c"]
HIST = ["sp", "vol"]
frames = []
for a, ar in enumerate(AREAS):
    frames.append(pd.DataFrame({"unique_id": ar, "ds": ts, "y": B.AP[:, a].ravel(),
                                "temp": hh(WT[:, a, 0]), "irr": hh(WT[:, a, 1]), "wind": hh(WT[:, a, 2]), "nat_irr": hh(WT[:, :, 1].mean(1)),
                                "dow_s": np.sin(dow), "dow_c": np.cos(dow), "hol": cal[:, 7], "obon": cal[:, 8], "ny": cal[:, 9],
                                "doy_s": cal[:, 10], "doy_c": cal[:, 11], "tod_s": np.sin(tod), "tod_c": np.cos(tod),
                                "sp": B.SP.ravel(), "vol": B.V.ravel()}))
df = pd.concat(frames, ignore_index=True)
end = pd.Timestamp(fe) + pd.Timedelta(hours=23, minutes=30)
df = df[df.ds <= end].reset_index(drop=True)

cls = getattr(nfm, name)
fut_ok = getattr(cls, "EXOGENOUS_FUTR", False) and not args.no_exog
hist_ok = getattr(cls, "EXOGENOUS_HIST", False) and not args.no_exog
from neuralforecast.losses.pytorch import DistributionLoss
LOSS = DistributionLoss(distribution="StudentT", level=[]) if name == "DeepAR" else MAE()
kw = dict(h=S, input_size=args.input_days * S, loss=LOSS, valid_loss=MAE(), max_steps=args.max_steps,
          val_check_steps=100, early_stop_patience_steps=5, learning_rate=args.lr, scaler_type=args.scaler, random_seed=1,
          max_time=f"00:00:{args.max_minutes:02d}:00", enable_progress_bar=False, logger=False, enable_checkpointing=False)
if fut_ok: kw["futr_exog_list"] = FUTR
if hist_ok: kw["hist_exog_list"] = HIST
params = inspect.signature(cls.__init__).parameters
if "n_series" in params: kw["n_series"] = NA
EXTRA = {"TFT": dict(hidden_size=64, n_head=4), "PatchTST": dict(hidden_size=128, n_heads=8, patch_len=24, stride=12),
         "TimesNet": dict(hidden_size=32, conv_hidden_size=32, top_k=3), "iTransformer": dict(hidden_size=128, n_heads=8),
         "VanillaTransformer": dict(hidden_size=128), "Informer": dict(hidden_size=128), "Autoformer": dict(hidden_size=128),
         "FEDformer": dict(hidden_size=128, modes=32), "TiDE": dict(hidden_size=256, decoder_output_dim=16),
         "NHITS": dict(), "NBEATSx": dict(), "TCN": dict(encoder_hidden_size=128, context_size=48, decoder_hidden_size=128),
         "DeepAR": dict(lstm_hidden_size=128, lstm_n_layers=2), "TSMixerx": dict(n_block=2, ff_dim=64),
         "DLinear": dict(moving_avg_window=49), "NLinear": dict(),
         "TimeLLM": dict(llm="openai-community/gpt2", d_llm=768, llm_num_hidden_layers=6, d_model=32, d_ff=128, patch_len=24, stride=12,
                         prompt_prefix="The dataset contains half-hourly day-ahead electricity prices (JPY/kWh) of one area of the Japan Electric Power Exchange.",
                         windows_batch_size=32, inference_windows_batch_size=64, batch_size=9)}
for k in ["windows_batch_size"]:
    if k in params: kw[k] = 256
if "inference_windows_batch_size" in params: kw["inference_windows_batch_size"] = 512   # default -1 = all windows at once (DeepAR asked for 175 GiB)
kw.update({k: v for k, v in EXTRA.get(name, {}).items() if k in params})
kw = {k: v for k, v in kw.items() if k in params or k in ("max_time", "enable_progress_bar", "logger", "enable_checkpointing")}
print(name, fe, "futr" if fut_ok else "-", "hist" if hist_ok else "-", {k: v for k, v in kw.items() if k not in ("loss", "valid_loss")}, flush=True)
model = cls(**kw)
nf = NeuralForecast(models=[model], freq="30min")
cols = ["unique_id", "ds", "y"] + (FUTR if fut_ok else []) + (HIST if hist_ok else [])
cv = nf.cross_validation(df=df[cols], n_windows=N_TEST, step_size=S, val_size=N_VAL * S, refit=False)
print("cv done", f"{time.time()-t0:.0f}s", flush=True)
cands = [c for c in cv.columns if c.startswith(name)]
col = f"{name}-median" if f"{name}-median" in cands else name if name in cands else cands[0]
print("prediction column", col, "of", cands, flush=True)


def to_arr(fr, days):
    out = np.zeros((len(days), NA, S))
    for a, ar in enumerate(AREAS):
        f = fr[fr.unique_id == ar].sort_values("ds")
        out[:, a] = f[col].values.reshape(len(days), S)
    return out


P = to_arr(cv, Fd.test)
y_chk = to_arr(cv.assign(**{col: cv["y"]}), Fd.test); assert np.allclose(y_chk, B.AP[Fd.test]), "day alignment"
# validation-window predictions (for choosing the combination): fitted model, one origin per validation day
vp = []
for d in Fd.va:
    t_start = B.dates[d]
    hist = df[(df.ds < t_start) & (df.ds >= t_start - pd.Timedelta(days=args.input_days + 3))][cols]
    futr = df[(df.ds >= t_start) & (df.ds < t_start + pd.Timedelta(days=1))][["unique_id", "ds"] + (FUTR if fut_ok else [])]
    p = nf.predict(df=hist, futr_df=futr if fut_ok else None)
    vp.append(to_arr(p.reset_index() if "unique_id" not in p.columns else p, [d])[0])
V = np.array(vp)
save(fe, f"nf_{name}", P, V, dict(futr=fut_ok, hist=hist_ok, test_mae=float(np.abs(P - B.AP[Fd.test]).mean()),
                                   val_mae=float(np.abs(V - B.AP[Fd.va]).mean()), sec=time.time() - t0))
