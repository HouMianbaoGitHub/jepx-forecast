"""第一段階：エリア × 時間の 需要・太陽光（出力制御分を含む）・風力（同）の前日予測。

研究 research/xp/stage1.py（tag weighted_fc：履歴の気象 = ERA5 加重，対象日 = 前日予報 fc_day1 加重）と同じ特徴量。
モデルは research/xp/stage1_export.py が 2026-12-05 までの全期間で学習した 27 本（models/fund/s1_*.json）。
基本面モデルの需要は「第一段階」と OCCTO 翌々日（D-2）エリア需要予測の平均（研究 fund_exante_fc.py と同じ）。
"""
import json
import os

import numpy as np
import pandas as pd

AREAS = ["Hokkaido", "Tohoku", "Tokyo", "Chubu", "Hokuriku", "Kansai", "Chugoku", "Shikoku", "Kyushu"]
TG = ["demand", "solar_pot", "wind_pot"]


def tso_hourly(tso, dates):
    """TSO 30 分値 → (len(dates), 9, 3, 24) の時間平均（研究 xpdata._tso と同じ：欠損は 7 日前の値で埋める）。"""
    D = len(dates)
    out = np.full((D, len(AREAS), 3, 24), np.nan)
    pos = {d: i for i, d in enumerate(dates)}
    for a, ar in enumerate(AREAS):
        t = tso.get(ar)
        if t is None or not len(t):
            continue
        t = t.copy()
        z = lambda c: t[c].astype(float).fillna(0.0)
        t["solar_pot"] = z("solar") + z("solar_curtailed")
        t["wind_pot"] = z("wind") + z("wind_curtailed")
        h = t.set_index("datetime")[TG].astype(float).resample("h").mean()
        di = np.array([pos.get(x, -1) for x in h.index.normalize()])
        ok = di >= 0
        for k, v in enumerate(TG):
            out[di[ok], a, k, h.index.hour.values[ok]] = h[v].values[ok]
    for d in range(7, D):
        m = np.isnan(out[d])
        out[d][m] = out[d - 7][m]
    return out


def feats(Wh, Wt, Y, cal, d, a, t):
    """研究 stage1.feats の 1 日分。Wh = 履歴の気象（ERA5），Wt = 対象日の気象（予報），どちらも (D, 9, 3, 24)。"""
    hr = np.arange(24)
    T, G, V = Wt[d, a, 0], Wt[d, a, 1], Wt[d, a, 2]
    Tp1, Tp2 = np.nanmean(Wh[d - 1, a, 0]), np.nanmean(Wh[d - 2, a, 0])
    y = Y[:, a, t]
    lvl = np.nanmean(y[d - 8:d - 1], 0)
    wk = y[d - 7]
    g_past = Wh[d - 15:d - 1, a, 1]
    v_past = Wh[d - 15:d - 1, a, 2] ** 3
    eff_s = np.nansum(Y[d - 15:d - 1, a, 1]) / max(np.nansum(g_past), 1.0)
    eff_w = np.nansum(Y[d - 15:d - 1, a, 2]) / max(np.nansum(v_past), 1.0)
    return np.column_stack([
        hr, T, G, V, V ** 3, np.roll(T, 1), np.roll(G, 1), np.roll(G, -1),
        np.full(24, np.nanmean(T)), np.full(24, np.nanmax(T)), np.full(24, np.nanmin(T)),
        np.full(24, np.nansum(G)), np.full(24, np.nanmean(V)), np.full(24, Tp1), np.full(24, Tp2),
        lvl, wk, eff_s * G, eff_w * V ** 3, np.full(24, eff_s), np.full(24, eff_w),
        np.repeat(cal[d][None], 24, 0)]).astype(np.float32)


def load(models_dir):
    """models/fund/s1_{area}_{target}.ubj.gz（gzip した UBJ。JSON の約 1/5）。"""
    import gzip
    import xgboost as xgb
    meta = json.load(open(os.path.join(models_dir, "stage1_meta.json"), encoding="utf-8"))
    M = {}
    for a in AREAS:
        for t in TG:
            fn = os.path.join(models_dir, f"s1_{a}_{t}.ubj.gz")
            if os.path.exists(fn):
                b = xgb.Booster()
                b.load_model(bytearray(gzip.open(fn).read()))
                M[(a, t)] = b
    return M, meta


def predict(M, Wh, Wt, Y, cal, d, meta=None):
    """日 d の (9, 3, 24) 予測（MW）。学習時に分散がほぼ 0 だった組（風力のない地域など）は 0。"""
    import xgboost as xgb
    out = np.zeros((len(AREAS), 3, 24))
    for a, ar in enumerate(AREAS):
        for t, tg in enumerate(TG):
            if (ar, tg) not in M:
                continue
            bi = (meta or {}).get("best_iter", {}).get(f"{ar}_{tg}")      # 早期終了の最良反復まで（学習時の predict と同じ）
            p = M[(ar, tg)].predict(xgb.DMatrix(feats(Wh, Wt, Y, cal, d, a, t)),
                                    iteration_range=(0, bi + 1) if bi is not None else (0, 0))
            out[a, t] = np.clip(p, 0, None) if t > 0 else p
    return out


def exante_fc(pred, day, occto_dem=None):
    """(9, 3, 24) → 研究 exante_fc.parquet と同じ形の DataFrame（48 コマ，需要は OCCTO D-2 との平均）。
    occto_dem: (9, 48) MW または None。"""
    p48 = np.repeat(pred, 2, axis=-1)
    rows = []
    for a, ar in enumerate(AREAS):
        dem_s1 = p48[a, 0]
        occ = occto_dem[a] if occto_dem is not None else np.full(48, np.nan)
        dem = np.where(np.isfinite(occ), 0.5 * (dem_s1 + occ), dem_s1)
        rows.append(pd.DataFrame({"date": pd.Timestamp(day), "slot": np.arange(1, 49), "area": ar, "demand": dem,
                                  "solar_av": p48[a, 1], "wind_av": p48[a, 2], "demand_s1": dem_s1, "demand_occto": occ}))
    return pd.concat(rows, ignore_index=True)
