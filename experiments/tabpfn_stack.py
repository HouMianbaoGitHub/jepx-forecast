# -*- coding: utf-8 -*-
"""TabPFN（3.5，本地 GPU）对照：与修正层同一张特征表（dump_stackX.py 导出），2026 测试年每 30 天重训。
TabPFN 一次只能看有限的训练行，因此按区域分开，用该区域最近 N 行作为上下文。
模型权重为非商业许可，仅作研究对照。python tabpfn_stack.py --n 20000"""
import argparse, time, numpy as np, pandas as pd
from tabpfn import TabPFNRegressor
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=20000); args = ap.parse_args()
Z = np.load("out_fc/stackX.npz", allow_pickle=False); X, y, a, d = Z["X"], Z["y"], Z["a"], pd.to_datetime(Z["d"])
TS, TE = pd.Timestamp("2025-12-06"), pd.Timestamp("2026-12-05")
pred = np.full(len(y), np.nan, np.float32); t0 = time.time()
for s in pd.date_range(TS, TE, freq="30D"):
    for k in range(9):
        tr = np.where((d < s) & (a == k) & np.isfinite(y))[0][-args.n:]
        te = np.where((d >= s) & (d < s + pd.Timedelta(days=30)) & (d <= TE) & (a == k))[0]
        if len(te) == 0: continue
        m = TabPFNRegressor(device="cuda", ignore_pretraining_limits=True).fit(X[tr], y[tr])
        pred[te] = m.predict(X[te], output_type="median")
    m_ = (d >= TS) & (d <= s + pd.Timedelta(days=29)) & (d <= TE) & np.isfinite(pred)
    print(s.date(), f"累计 MAE {np.abs(pred[m_] - y[m_]).mean():.3f}", f"{time.time() - t0:.0f}s", flush=True)
np.save(f"out_fc/tabpfn_stack_n{args.n}.npy", pred)
from runlog import record; record(f"out_fc/tabpfn_stack_n{args.n}.npy", args)
m_ = (d >= TS) & (d <= TE) & np.isfinite(y)
print(f"ALL DONE 2026 测试年 MAE {np.abs(pred[m_] - y[m_]).mean():.3f}", flush=True)
