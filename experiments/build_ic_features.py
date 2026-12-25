# -*- coding: utf-8 -*-
"""OCCTO 連系線「翌々日 策定」（D-2 約 15:00 公表 → D-1 10:00 の入札締切前に既知）から日次特徴量を作る。
対象：2016-06 から継続して公表されている 8 本（2026-03 に廃止・フェンス化された中部-関西・中部-北陸・北陸-関西は除外）。
各線 × 3 時間ブロック 8 個：順方向 空容量/運用容量、逆方向 空容量/運用容量、予想潮流/順方向運用容量；
各線の日次「作業」フラグ（運用容量決定要因に「作業」= 点検等で容量低下）。
python build_ic_features.py <interconnector.csv.gz>  →  data/occto/ic_features.csv.gz（date + 200 列）"""
import os, sys
import numpy as np, pandas as pd

LINES = ["Hokkaido-Honshu", "Tohoku-Tokyo", "Tokyo-Chubu_FC", "Hokuriku_fence", "Kansai-Chugoku",
         "Kansai-Shikoku", "Chugoku-Shikoku", "Chugoku-Kyushu"]
x = pd.read_csv(sys.argv[1], usecols=["datetime", "line", "direction", "capacity_MW", "free_capacity_MW", "flow_MW",
                                      "capacity_determinant", "vintage"], low_memory=False)
x = x[(x.vintage == "D-2_initial") & x.line.isin(LINES)].copy()
x["datetime"] = pd.to_datetime(x["datetime"]); x["date"] = x.datetime.dt.normalize(); x["blk"] = x.datetime.dt.hour // 3
x["dir"] = np.where(x.direction.str.startswith("forward"), "f", "r")
x["work"] = x.capacity_determinant.astype(str).str.contains("作業").astype(float)
x["free_ratio"] = (x.free_capacity_MW / x.capacity_MW.replace(0, np.nan)).clip(-1, 2)
cap_f = x[x.dir == "f"].groupby(["date", "line", "blk"]).capacity_MW.mean()
g = x.groupby(["date", "line", "blk", "dir"]).free_ratio.mean().unstack("dir")
flow = x[x.dir == "f"].groupby(["date", "line", "blk"]).flow_MW.mean() / cap_f.replace(0, np.nan)
blk = pd.concat({"free_f": g["f"], "free_r": g["r"], "flow": flow.clip(-2, 2)}, axis=1)
W = blk.unstack(["line", "blk"])
W.columns = [f"{v}|{l}|b{b}" for v, l, b in W.columns]
work = x.groupby(["date", "line"]).work.max().unstack("line"); work.columns = [f"work|{l}" for l in work.columns]
out = pd.concat([W, work], axis=1).sort_index()
cols = [f"{v}|{l}|b{b}" for l in LINES for v in ["free_f", "free_r", "flow"] for b in range(8)] + [f"work|{l}" for l in LINES]
out = out.reindex(columns=cols)
os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "occto"), exist_ok=True)
fn = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "occto", "ic_features.csv.gz")
out.to_csv(fn, float_format="%.4f")
print(fn, out.shape, out.index.min().date(), out.index.max().date(), "NaN share", float(out.isna().mean().mean()))
