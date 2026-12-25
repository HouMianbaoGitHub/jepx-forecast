# -*- coding: utf-8 -*-
"""LLMTime-style zero-shot forecasting with a local open-weights instruct LLM (Qwen2.5-7B-Instruct, Apache-2.0),
HF transformers generate, bf16, no external services. Fold 2026-12-05 only (365 test days x 9 areas).
Prompt: the area's last 7 days of half-hourly prices (d-7..d-1, known at issue time), rounded to 0.1 JPY/kWh and
written as integers in 0.1-yen units (LLMTime-style digit formatting without decimal points), one day per line.
  noctx : prices only
  ctx   : prices + one-line text context: day type of the target day (weekday / Saturday / Sunday / holiday / Obon /
          New Year), national mean daytime irradiance and area mean temperature of the target-day forecast (B.WT)
          compared with the previous day (B.W, actual).
5 samples (temperature 0.7, top_p 0.9); each sample parsed as the first 48 integers; per-slot median of the valid
samples; if no sample parses -> fall back to d-1 prices (failure counted).
python run_llm.py --mode noctx|ctx [--model Qwen/Qwen2.5-7B-Instruct] [--bs 6]"""
import argparse, os, re, time, json
import torch
from bench_common import *

ap = argparse.ArgumentParser(); ap.add_argument("--mode", required=True); ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
ap.add_argument("--bs", type=int, default=6); ap.add_argument("--samples", type=int, default=5); ap.add_argument("--fold", default="2026-12-05")
ap.add_argument("--limit", type=int, default=0, help="test mode: only this many prompts, nothing saved")
ap.add_argument("--quant", default="bf16", help="bf16 | 8bit | 4bit (bitsandbytes; to share the GPU with other jobs)")
ap.add_argument("--days", type=int, default=0, help="only this many random test days (same random order in both modes); others stay NaN")
ap.add_argument("--mem-frac", type=float, default=0.38, help="torch.cuda.set_per_process_memory_fraction cap")
args = ap.parse_args(); fe = args.fold
torch.cuda.set_per_process_memory_fraction(args.mem_frac, 0)
from transformers import AutoTokenizer, AutoModelForCausalLM
t0 = time.time(); B = Base(); W, WT = fill_weather(B); Fd = Fold(B, fe)
tok = AutoTokenizer.from_pretrained(args.model); tok.padding_side = "left"
qkw = {}
if args.quant != "bf16":
    from transformers import BitsAndBytesConfig
    qkw["quantization_config"] = (BitsAndBytesConfig(load_in_8bit=True) if args.quant == "8bit" else
                                  BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16))
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda", use_kernels=False, **qkw); model.eval()   # no hub kernels (need triton, absent on Windows)
print("model loaded", f"{time.time()-t0:.0f}s", flush=True)
EN = ["Hokkaido", "Tohoku", "Tokyo", "Chubu", "Hokuriku", "Kansai", "Chugoku", "Shikoku", "Kyushu"]


def daytype(d):
    c = B.CAL[d]
    if c[9]: return "a New Year holiday"
    if c[8]: return "an Obon holiday"
    if c[7]: return "a national holiday"
    return ["a Monday", "a Tuesday", "a Wednesday", "a Thursday", "a Friday", "a Saturday", "a Sunday"][B.dow[d]]


def prompt(d, a):
    lines = [",".join(str(int(round(v * 10))) for v in B.AP[k, a]) for k in range(d - 7, d)]
    txt = (f"Below are half-hourly day-ahead electricity prices of the {EN[a]} area (JEPX), in units of 0.1 JPY/kWh, "
           f"48 values per day (00:00-23:30), for the last 7 days, oldest first, one day per line.\n" + "\n".join(lines) + "\n")
    if args.mode == "ctx":
        irr_t, irr_p = WT[d, :, 1, 6:18].mean(), W[d - 1, :, 1, 6:18].mean()
        tmp_t, tmp_p = WT[d, a, 0].mean(), W[d - 1, a, 0].mean()
        txt += (f"Context: tomorrow is {daytype(d)}. Forecast national mean daytime solar irradiance tomorrow {irr_t:.0f} W/m2 "
                f"(today {irr_p:.0f} W/m2); forecast mean temperature in {EN[a]} tomorrow {tmp_t:.1f} C (today {tmp_p:.1f} C).\n")
    txt += "Continue the sequence: output exactly 48 comma-separated integers for tomorrow, and nothing else."
    msgs = [{"role": "system", "content": "You are a careful time-series forecasting assistant."}, {"role": "user", "content": txt}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def parse(s):
    v = [int(x) for x in re.findall(r"-?\d+", s)]
    return np.array(v[:S], float) / 10 if len(v) >= S else None


PART = os.path.join(OUT, f"{fe}_llm_{args.mode}_partial.npz")
P = np.full((N_TEST, NA, S), np.nan); nvalid = np.zeros((N_TEST, NA), int)
if os.path.exists(PART):
    z = np.load(PART); P, nvalid = z["P"], z["nvalid"]
ORDER = np.random.RandomState(0).permutation(N_TEST)   # random day order: a partial run is a random subsample of test days
if args.days: ORDER = ORDER[:args.days]
jobs = [(i, a) for i in ORDER for a in range(NA) if np.isnan(P[i, a, 0])]
print(len(jobs), "prompts to do", flush=True)
if args.limit:
    jobs = jobs[:args.limit]; PART = PART.replace("_partial", "_test")
for k in range(0, len(jobs), args.bs):
    jb = jobs[k:k + args.bs]
    enc = tok([prompt(Fd.test[i], a) for i, a in jb], return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        out = model.generate(**enc, do_sample=True, temperature=0.7, top_p=0.9, max_new_tokens=300,
                             num_return_sequences=args.samples, pad_token_id=tok.eos_token_id)
    txts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    for j, (i, a) in enumerate(jb):
        ok = [p for p in (parse(t) for t in txts[j * args.samples:(j + 1) * args.samples]) if p is not None]
        nvalid[i, a] = len(ok)
        P[i, a] = np.median(ok, 0) if ok else B.AP[Fd.test[i] - 1, a]
    if (k // args.bs) % 20 == 0 or args.limit:
        np.savez(PART, P=P, nvalid=nvalid)
        done = ~np.isnan(P[:, :, 0])
        print(f"{k + len(jb)}/{len(jobs)} {time.time()-t0:.0f}s  MAE so far {np.nanmean(np.abs(P - B.AP[Fd.test])[done]):.3f}  "
              f"fail {(nvalid[done] == 0).mean():.3f}", flush=True)
np.savez(PART, P=P, nvalid=nvalid)
if args.limit:
    done = ~np.isnan(P[:, :, 0]); print("TEST", f"{time.time()-t0:.0f}s", "MAE", np.abs(P - B.AP[Fd.test])[done].mean(), "nvalid", nvalid[done]); raise SystemExit
dn = ~np.isnan(P[:, 0, 0]); nv = nvalid[dn]
save(fe, f"llm_{args.mode}", P, None, dict(model=args.model, quant=args.quant, samples=args.samples, n_days=int(dn.sum()),
                                         fail_rate=float((nv == 0).mean()), sample_fail_rate=float(1 - nv.mean() / args.samples),
                                         test_mae=float(np.abs(P - B.AP[Fd.test])[dn].mean()), sec=time.time() - t0))
