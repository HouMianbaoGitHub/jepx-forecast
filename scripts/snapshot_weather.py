# -*- coding: utf-8 -*-
"""予報のスナップショットを cache/ に保存（daily-score の中で実行）。翌朝に予報 API が使えないときの予備。3 時間以内のものがあれば何もしない。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepxfc import data as dt, om, wweather as ww

for name, f in (("area", dt.weather_forecast), ("weighted", ww.latest_forecast)):
    a = om.snapshot_age_h(dt.CACHE, name)
    if a < 3: print(f"{name}: {a:.1f} 時間前のものがあるため省略"); continue
    df = f(past_days=48, forecast_days=4); om.save_snapshot(dt.CACHE, name, df)
    print(f"{name}: {df.index.min()} ～ {df.index.max()} を保存")
