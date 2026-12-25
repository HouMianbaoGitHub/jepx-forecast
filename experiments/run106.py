# -*- coding: utf-8 -*-
"""E106 / E107 队列（bigmem，低优先级，NW 个并行）。已有输出则跳过，可重启。python run106.py"""
import os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
NW, NJ = int(os.environ.get("NW", 4)), os.environ.get("NJ", "8")
LPO = "price_fund,headroom_MW,net_import_MW,scarcity_MW,vre_curt_MW,dev"
G = {"price": "price_fund,dev", "bal": "margin,headroom_MW,netload_MW", "trade": "net_import_MW", "tail": "scarcity_MW,vre_curt_MW"}
ALL = "price_fund,dev,margin,headroom_MW,netload_MW,net_import_MW,scarcity_MW,vre_curt_MW"
drop = lambda g: ",".join(c for c in ALL.split(",") if c not in G[g].split(","))
F = lambda cols: ["--fund", "--fund-cols", cols]
ARMS = [("b0", []), ("v27", ["--fund"]), ("b1", ["--fund-fc"]), ("b2", ["--fund-fc"] + F("thermal_av_MW,margin,netload_MW")),
        ("b3", ["--fund-fc"] + F("thermal_av_MW,margin,netload_MW," + LPO))]
ARMS += [("or_" + t, ["--fund", "--fund-src", "x_" + t]) for t in ("allpost", "load", "fixed", "mc", "icfl", "avail")]
ARMS += [("on_" + g, F(G[g])) for g in G] + [("no_" + g, F(drop(g))) for g in G]
jobs = [(n, x, e, s) for n, x in ARMS for s in (0, 1, 2) for e in ("2026-12-05", "2025-12-05")]
def run(j):
    n, x, e, s = j; tag = f"e106_{n}_x{s}"; out = f"out_split/stack_{e}_{tag}.npy"
    if os.path.exists(out): return
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONWARNINGS="ignore", XP_TFDIR="out_fc", XP_WHIST="era5_weighted",
               XP_WTGT="fc_day1_weighted", XP_NJOBS=NJ, XP_XSEED=str(s))
    t = time.time()
    with open(f"out_split/{tag}_{e[:4]}.log", "w", encoding="utf-8") as f:
        rc = subprocess.run([sys.executable, "-u", "struct/stack_split_q.py", "--no-tq", "--no-curve", *x, "--delta", "--sens", "p3w",
             "--start", "2021-12-06", "--eval", e, "--tfpat", "out_p3w/{f}_base_yt1x5_r30_s{s}.npy", "--winavg", "180,365,730", "--tag", tag],
             env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    print(time.strftime("%H:%M:%S"), tag, e[:4], "rc", rc, f"{time.time()-t:.0f}s", flush=True)
if __name__ == "__main__":
    print(len(jobs), "jobs", flush=True)
    with ThreadPoolExecutor(NW) as ex: list(ex.map(run, jobs))
    print("ALL DONE", flush=True)
