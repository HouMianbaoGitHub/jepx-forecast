# -*- coding: utf-8 -*-
"""E113 队列：python e113_queue.py lear 40 | rnn 3"""
import subprocess as sp, sys, os, time, datetime as dt
here=os.path.dirname(os.path.abspath(__file__)); kind,n=sys.argv[1],int(sys.argv[2]); os.makedirs(os.path.join(here,"logs113"),exist_ok=True)
F=["2023-12-05","2024-12-05","2025-12-05","2026-12-05"]; J=[]
if kind=="lear":
    for f in F:
        J.append((f,f"run_xp_lear.py --fold {f} --cfg base --area 0 --target nat --out out_lear113"))
        for t in ("price","dev"):
            for a in range(9): J.append((f,f"run_xp_lear.py --fold {f} --cfg base --area {a} --target {t} --out out_lear113"))
else:
    for f in F[:2]:
        for m in ("lstm","gru"): J.append((f,f"bench/run_rnn.py --fold {f} --model {m} --refit 30"))
P=[]
for i,(f,c) in enumerate(J):
    while sum(p.poll() is None for p in P)>=n: time.sleep(5)
    st=(dt.date.fromisoformat(f)-dt.timedelta(days=364)).isoformat()
    e=dict(os.environ,XP_WHIST="era5_weighted",XP_WTGT="fc_day1_weighted",XP_WFILL="clim",XP_WFILL_FROM=st,XP_BENCHOUT="out_bench113",PYTHONIOENCODING="utf-8",PYTHONWARNINGS="ignore")
    if kind=="lear": e.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    a=c.split(); P.append(sp.Popen([sys.executable,os.path.join(here,a[0])]+a[1:],cwd=os.path.join(here,os.path.dirname(a[0])) if kind=="rnn" else here,env=e,stdout=open(os.path.join(here,"logs113",f"{kind}_{i:02d}.log"),"w"),stderr=sp.STDOUT))
R=[p.wait() for p in P]; open(os.path.join(here,"logs113",f"{kind}_DONE.txt"),"w").write(str(R))
