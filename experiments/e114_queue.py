# -*- coding: utf-8 -*-
"""E114 G：D−1 天气改用预报。python e114_queue.py（GPU，≤3 个 CUDA 进程）"""
import subprocess as sp, sys, os, time, datetime as dt
here=os.path.dirname(os.path.abspath(__file__)); os.makedirs(os.path.join(here,"logs114"),exist_ok=True); P=[]; J=[]
for f in ("2023-12-05","2024-12-05","2025-12-05","2026-12-05"):
    J.append((f,f"bench/run_rnn.py --fold {f} --model gru --refit 30")); J+=[(f,f"run_xp_tf.py --folds {f} --cfgs base --seeds {s} --device cuda --refit 30 --ytr 1 --out out_tf114") for s in (0,1,2)]
for i,(f,c) in enumerate(J):
    while sum(p.poll() is None for p in P)>=3: time.sleep(3)
    e=dict(os.environ,XP_D1FC="1",XP_WHIST="era5_weighted",XP_WTGT="fc_day1_weighted",XP_WFILL="clim",XP_BENCHOUT="out_bench114",PYTHONIOENCODING="utf-8",PYTHONWARNINGS="ignore")
    if "rnn" in c: e["XP_WFILL_FROM"]=(dt.date.fromisoformat(f)-dt.timedelta(days=364)).isoformat()
    a=c.split(); P.append(sp.Popen([sys.executable,os.path.join(here,a[0])]+a[1:],cwd=os.path.join(here,os.path.dirname(a[0])),env=e,stdout=open(os.path.join(here,"logs114",f"{i:02d}.log"),"w"),stderr=sp.STDOUT))
R=[p.wait() for p in P]; open(os.path.join(here,"logs114","DONE.txt"),"w").write(str(R))
