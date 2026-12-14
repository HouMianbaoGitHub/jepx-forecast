"""基本面モデル（9 エリアのメリットオーダー，1 日 × 48 コマの LP，PyPSA + HiGHS）の網站版。

研究 research/fund/scripts/04x_model_exante.py（tag exante）と同じ口径：
  --load fc --fixed lag --avail known --mc _x1205 --ic lag --floor lag --floor_q 0.02 --mc_scale 1.2 --mc_add 2.0
研究では OCCTO 機組実績（〜2026-07-30）と連系線潮流（〜2026-07-27）が凍結されているので，
小規模火力の残差・必須運転下限・連系線容量は静的表（static.pkl）から月で引く（研究の 2026-08 以降と同じ回退）。
HiGHS を使うのは利用者が承認した例外（Actions に Gurobi のライセンスがない）。
"""
import io
import os
import pickle
import time
import urllib.request

import numpy as np
import pandas as pd

AREAS = ["Hokkaido", "Tohoku", "Tokyo", "Chubu", "Hokuriku", "Kansai", "Chugoku", "Shikoku", "Kyushu"]
LINES = {"hokkaido_honshu": ("Hokkaido", "Tohoku"), "tohoku_tokyo": ("Tohoku", "Tokyo"), "tokyo_chubu": ("Tokyo", "Chubu"),
         "chubu_hokuriku": ("Chubu", "Hokuriku"), "chubu_kansai": ("Chubu", "Kansai"), "hokuriku_kansai": ("Hokuriku", "Kansai"),
         "kansai_chugoku": ("Kansai", "Chugoku"), "kansai_shikoku": ("Kansai", "Shikoku"),
         "chugoku_shikoku": ("Chugoku", "Shikoku"), "chugoku_kyushu": ("Chugoku", "Kyushu")}
FIXED_COLS = ["nuclear", "hydro", "geothermal", "biomass", "pumped", "battery", "other"]
FUEL_CODE = {"coal": 1, "lng": 2, "oil": 3}
FUV = ["price_fund", "margin", "headroom_MW", "netload_MW", "net_import_MW", "scarcity_MW", "vre_curt_MW"]
CUT_H = pd.Timedelta(hours=15, minutes=30)      # d >= 公表 + 15.5 h  <=>  公表 <= d-1 08:30
JP = {"北海道": "Hokkaido", "東北": "Tohoku", "東京": "Tokyo", "中部": "Chubu", "北陸": "Hokuriku", "関西": "Kansai",
      "中国": "Chugoku", "四国": "Shikoku", "九州": "Kyushu", "沖縄": "Okinawa"}
HFUEL = {"原子力": "nuclear", "火力（石炭）": "coal", "火力（ガス）": "lng", "火力（石油）": "oil", "水力": "hydro"}
FRED = {"PNGASJPUSDM": "lng", "PCOALAUUSDM": "coal", "POILBREUSDM": "oil", "EXJPUS": "fx"}


def load_static(path):
    with open(path, "rb") as f:
        return pickle.load(f)


# ------------------------------------------------------------------ HJKS（build_hjks.py と同じ定義）
def hjks_event_table(recs, open_end_cap="2099-12-31"):
    ev = pd.DataFrame(recs)
    num = lambda s: pd.to_numeric(s.astype(str).str.replace(",", "").str.strip(), errors="coerce")
    e = pd.DataFrame({"id": ev["id"].astype(int), "area": ev["area"].map(JP), "fuel": ev["format"].map(HFUEL).fillna("other"),
                      "unit_key": ev["plantcd"].astype(str) + "|" + ev["unitcd"].astype(str), "inst": num(ev["maxcapacity"]),
                      "cls": ev["maintemode"], "typ": ev["assortment"],
                      "down": num(ev["downcapacity"]) if "downcapacity" in ev else np.nan,
                      "start_dt": pd.to_datetime(ev["startdt"], errors="coerce"),
                      "eed": pd.to_datetime(ev["restartschdt"], errors="coerce"),
                      "upd": pd.to_datetime(ev["upddt"], errors="coerce")})
    der = e.cls.eq("出力低下")
    red = pd.Series(np.where(der, e.down, e.inst), index=e.index)
    red = red.where(red.notna() & (red > 0), e.inst)
    e["reduction_MW"] = np.minimum(red, e.inst.where(e.inst > 0, red)) / 1000.0
    e = e.sort_values("id")
    e["published_est_jst"] = e.upd[::-1].cummin()[::-1]
    e = e.sort_index()
    bad = e.start_dt.isna() | (e.start_dt > pd.Timestamp("2035-01-01"))
    e = e[~bad].copy()
    sd = e.start_dt.dt.normalize()
    open_end = e.eed.isna() | (e.eed > pd.Timestamp("2035-01-01"))
    end = e.eed.where(~open_end)
    end = end.where(end >= sd, sd)
    ok = e.assign(sd=sd).sort_values(["unit_key", "start_dt", "id"])
    nxt = ok.groupby("unit_key")["sd"].shift(-1)
    nxt = nxt.where(nxt > ok.sd)
    e["end"] = end.where(~open_end, (nxt - pd.Timedelta(days=1)).reindex(e.index).fillna(pd.Timestamp(open_end_cap)))
    # 研究 04x: 開始が正午前ならその日から，正午以降なら翌日から
    e["s"] = pd.to_datetime(np.where(e.start_dt.dt.hour < 12, sd, sd + pd.Timedelta("1D")))
    return e


def known_reduction(ev, days, key_col):
    """各 (日, key) の減少 MW。d-1 08:30 までに公表された事象だけ（事象の範囲は取得時点の版）。"""
    ev = ev.copy()
    ev["ks"] = (ev.published_est_jst + CUT_H).dt.ceil("D")
    ev["s_eff"] = ev[["s", "ks"]].max(axis=1)
    out = {}
    for k, grp in ev.groupby(key_col):
        red = np.zeros(len(days))
        for s, e, mw in zip(grp.s_eff, grp.end, grp.reduction_MW):
            sl = (days >= s) & (days <= e)
            red[sl] = np.maximum(red[sl], mw)
        out[k] = red
    return pd.DataFrame(out, index=days)


def nuclear_out(ev, days):
    """研究 04x の dnuc 用：各日 d の時点（d-1 08:30）で既知の原子力停止 MW を，対象 d と d-2 について。"""
    nev = ev[ev.fuel == "nuclear"]
    rows = []
    for d in days:
        cutoff = d - pd.Timedelta(days=1) + pd.Timedelta(hours=8, minutes=30)
        e = nev[nev.published_est_jst <= cutoff]
        for tgt, lab in ((d, "out_d"), (d - pd.Timedelta(days=2), "out_d2")):
            cov = e[(e.s <= tgt) & (e.end >= tgt)].groupby(["area", "unit_key"]).reduction_MW.max().groupby("area").sum()
            for ar, v in cov.items():
                rows.append((d, ar, lab, v))
    N = pd.DataFrame(rows, columns=["date", "area", "lab", "mw"])
    if not len(N):
        return pd.Series(0.0, index=pd.MultiIndex.from_product([days, AREAS], names=["date", "area"]))
    N = N.pivot_table(index=["date", "area"], columns="lab", values="mw", aggfunc="sum").fillna(0)
    for c in ("out_d", "out_d2"):
        if c not in N:
            N[c] = 0.0
    return (N.out_d - N.out_d2).rename("dnuc")


# ------------------------------------------------------------------ 燃料（FRED 月次，研究 02_prep.py と同じ換算）
def _fred(sid, tries=2, timeout=30):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (jepx-forecast research client)"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = e
            if k + 1 < tries:
                time.sleep(5)
    raise RuntimeError(f"FRED {sid}: {last}")


def _fuel_files(sid, cache_dir):
    """FRED 系列の保存先：Actions のキャッシュ（cache_dir）と非公開データリポジトリ（JEPX_DATA_DIR/fund/fred）。"""
    ds = [cache_dir] if cache_dir else []
    if os.environ.get("JEPX_DATA_DIR"):
        ds.append(os.path.join(os.environ["JEPX_DATA_DIR"], "fund", "fred"))
    return [os.path.join(d, f"fred_{sid}.csv") for d in ds]


def _fuel_read(b, sid):
    d = pd.read_csv(io.BytesIO(b))
    d.columns = ["month", sid]
    d["month"] = pd.to_datetime(d.month)
    d[sid] = pd.to_numeric(d[sid], errors="coerce")
    return d.set_index("month")[sid].dropna()


def fuel_monthly(cache_dir=None, tries=1, max_age_days=7, snapshot=None, timeout=20):
    """FRED の月次燃料価格。月 1 回しか更新されないので，7 日以内のキャッシュ（Actions のキャッシュ）があればそれを使う。
    取得できたら Actions のキャッシュと非公開データリポジトリ（JEPX_DATA_DIR/fund/fred）に保存する。
    取得に失敗したら残りの系列も含めて保存済みのうち最も新しい月まであるものを使い，それも無ければ static.pkl の燃料表（snapshot）を使う。"""
    fr, offline, src = [], False, []
    for sid in FRED:
        fns = _fuel_files(sid, cache_dir)
        fresh = fns and os.path.exists(fns[0]) and time.time() - os.path.getmtime(fns[0]) < max_age_days * 86400
        ser = None
        if fresh:
            ser = _fuel_read(open(fns[0], "rb").read(), sid); src.append("cache")
        elif not offline:
            try:
                b = _fred(sid, tries, timeout)
                ser = _fuel_read(b, sid); src.append("fred")
                for fn in fns:
                    os.makedirs(os.path.dirname(fn), exist_ok=True)
                    open(fn, "wb").write(b)
            except Exception as e:  # noqa: BLE001
                print(f"FRED の取得に失敗（{e}）。保存済みの値を使います", flush=True)
                offline = True
        if ser is None:
            have = [_fuel_read(open(fn, "rb").read(), sid) for fn in fns if os.path.exists(fn)]
            if have:
                ser = max(have, key=lambda x: (x.index.max(), len(x))); src.append("saved")
            elif snapshot is not None and sid in snapshot:
                ser = snapshot[sid].dropna(); src.append("snapshot")
            else:
                raise RuntimeError(f"FRED {sid}: 取得できず保存済みの値もありません")
        fr.append(ser.rename(sid))
    f = pd.concat(fr, axis=1)
    f = f.reindex(pd.date_range("2022-01-01", pd.Timestamp.now().to_period("M").start_time, freq="MS")).ffill()
    f["lng"] = f.PNGASJPUSDM * f.EXJPUS / 0.293071
    f["coal"] = f.PCOALAUUSDM * f.EXJPUS / 6.978
    f["oil"] = f.POILBREUSDM * f.EXJPUS / 1.70
    f.index.name = "month"
    f.attrs["source"] = ",".join(src)
    return f


def marginal_cost(ST, fuel, days):
    P = ST["mc_params"]
    mu = ST["mu"]
    mstart = days.to_period("M").start_time
    pub = (days - pd.Timedelta(days=10)).to_period("M").start_time - pd.DateOffset(months=1)
    mc = pd.DataFrame(np.nan, index=days, columns=mu.index)
    for lag in sorted(P.lag.unique()):
        src = pd.DatetimeIndex(np.minimum((mstart - pd.DateOffset(months=int(lag))).values, pub.values))
        for f in ["lng", "coal", "oil"]:
            us = [u for u in P.index[(P.lag == lag) & (P.fuel == f)] if u in mc.columns]
            if not us:
                continue
            fp = fuel[f].reindex(src).ffill().values
            r = P.loc[us]
            mc.loc[:, us] = (r.a.values[None, :] + r.b.values[None, :] * fp[:, None] / 1000 / r.efficiency.values[None, :]
                             + r.gamma.values[None, :])
    return mc.clip(lower=0.5)


# ------------------------------------------------------------------ 1 日分の入力
def month_lookup(df, m):
    if m in df.index:
        return df.loc[m]
    p = m - pd.DateOffset(years=1)
    if p in df.index:
        return df.loc[p]
    prev = df.index[df.index < m]
    return df.loc[prev[-1]] if len(prev) else df.iloc[0]


def tso_fixed_lag2(tso, day):
    """d-2 の固定出力（原子力・水力・地熱・バイオ・揚水・蓄電池・その他）by (slot, area)。欠けたら 7 日まで遡る。"""
    out = pd.DataFrame(np.nan, index=pd.RangeIndex(1, 49, name="slot"), columns=AREAS)
    nuc = out.copy()
    for a in AREAS:
        t = tso.get(a)
        if t is None or not len(t):
            continue
        t = t.copy()
        t["date"] = t.datetime.dt.normalize()
        t["slot"] = t.datetime.dt.hour * 2 + t.datetime.dt.minute // 30 + 1
        for c in ["geothermal", "other", "battery"]:
            t[c] = t[c].fillna(0)
        for back in range(2, 9):
            g = t[t.date == day - pd.Timedelta(days=back)].set_index("slot")
            if len(g) == 48:
                out[a] = g[FIXED_COLS].fillna(0).sum(axis=1).reindex(out.index).values
                nuc[a] = g["nuclear"].fillna(0).reindex(out.index).values
                break
    return out, nuc


def build_day(ST, day, exfc, tso, ev, mc):
    """day の LP 入力（demand, solar_av, wind_av, fixed: (48, 9)）と機組の可用量。"""
    day = pd.Timestamp(day)
    e = exfc[exfc.date == day]
    piv = lambda c: e.pivot(index="slot", columns="area", values=c).reindex(index=range(1, 49), columns=AREAS)
    demand, solar, wind = piv("demand"), piv("solar_av"), piv("wind_av")
    fx, nuc2 = tso_fixed_lag2(tso, day)
    dn = nuclear_out(ev, pd.DatetimeIndex([day]))
    dn = dn.xs(day, level="date") if len(dn) and day in dn.index.get_level_values(0) else pd.Series(dtype=float)
    adj = pd.DataFrame({a: np.maximum(nuc2[a] - dn.get(a, 0.0), 0) - nuc2[a] for a in AREAS})
    # 研究 04x: 残差火力は d-35..d-8 の平均（OCCTO 機組データがある場合）→ なければ前年同月同コマの平均
    prox = ST["prox"]
    res = pd.DataFrame({a: [prox.get((a, day.year - 1, day.month, s), np.nan) for s in range(1, 49)] for a in AREAS},
                       index=range(1, 49)).fillna(0)
    fixed = fx + adj.fillna(0).values + res.values
    # 機組可用量（d-1 08:30 までに公表された HJKS 事象）
    mu = ST["mu"]
    days = pd.DatetimeIndex([day])
    mf = mu[mu.fuel.isin(["lng", "coal", "oil"])]
    key2unit = mf.dropna(subset=["hjks_unit_key"]).groupby("hjks_unit_key").apply(lambda g: list(g.index)).to_dict()
    evu = ev[ev.unit_key.isin(key2unit) & (ev.end >= day) & (ev.s <= day)]
    red = known_reduction(evu, days, "unit_key")
    out = pd.Series(0.0, index=mf.index)
    for k in red.columns:
        for u in key2unit[k]:
            out[u] += red[k].iloc[0] / len(key2unit[k])
    av = (mf.cap_model - out).clip(lower=0)
    return dict(demand=demand, solar=solar, wind=wind, fixed=fixed, av=av, mc=mc.loc[day])


def solve_day(ST, day, I):
    """研究 04x solve_day と同じ LP。戻り値：48×9 行の DataFrame（FUV 列ほか）。"""
    import logging
    import warnings
    import pypsa
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    cfg = ST["cfg"]
    scarcity, mc_scale, mc_add = cfg["scarcity"], cfg["mc_scale"], cfg["mc_add"]
    day = pd.Timestamp(day)
    month = day.to_period("M").start_time
    sn = pd.RangeIndex(1, 49, name="slot")
    demand = I["demand"].fillna(0)
    solar, wind = I["solar"].fillna(0).clip(lower=0), I["wind"].fillna(0).clip(lower=0)
    fixed = I["fixed"].fillna(0)
    demand.index = solar.index = wind.index = fixed.index = sn
    n = pypsa.Network()
    n.set_snapshots(sn)
    n.add("Carrier", ["AC", "solar", "wind", "lng", "coal", "oil", "scarcity", "sink", "fixed"])
    n.add("Bus", AREAS, carrier="AC")
    n.add("Load", AREAS, suffix=" load", bus=AREAS, p_set=demand - fixed)
    capS, capW = solar.max().clip(lower=1), wind.max().clip(lower=1)
    n.add("Generator", AREAS, suffix=" solar", bus=AREAS, carrier="solar", p_nom=capS.values,
          p_max_pu=(solar / capS).clip(0, 1), marginal_cost=0.01)
    n.add("Generator", AREAS, suffix=" wind", bus=AREAS, carrier="wind", p_nom=capW.values,
          p_max_pu=(wind / capW).clip(0, 1), marginal_cost=0.011)
    n.add("Generator", AREAS, suffix=" scarcity", bus=AREAS, carrier="scarcity", p_nom=1e5, marginal_cost=scarcity)
    n.add("Generator", AREAS, suffix=" sink", bus=AREAS, carrier="sink", p_nom=1e5, p_min_pu=-1, p_max_pu=0, marginal_cost=0.0)

    mu = ST["mu"]
    alive = (ST["first"] <= day) & (ST["last"] >= day)
    pav, mcd = I["av"], I["mc"]
    units = [u for u in mu.index[alive.reindex(mu.index).fillna(False).values] if u in pav.index]
    units = [u for u in units if pav[u] > 1 and pd.notna(mcd.get(u, np.nan))]
    mcv = mcd.reindex(units) * mc_scale + mc_add
    fl = month_lookup(ST["floor"], month)
    areas_u = mu.loc[units, "area"]
    tb = np.linspace(0, 1e-3, len(units))
    pmin = areas_u.map(fl).fillna(0).clip(0, 0.6).values
    mc_eff = mcv.values + tb
    n.add("Generator", units, bus=areas_u.values, carrier=mu.loc[units, "fuel"].values,
          p_nom=pav[units].values, marginal_cost=mc_eff, p_min_pu=pmin)
    month_ic = {}
    for ln, (a_, b_) in LINES.items():
        L = month_lookup(ST["lim"][ln], month)
        month_ic[ln] = (float(L.fwd), float(L.rev))
        n.add("Link", ln, bus0=a_, bus1=b_, p_nom=float(L.fwd), p_min_pu=-float(L.rev) / float(L.fwd),
              marginal_cost=1e-4, efficiency=1.0)
    status, _ = n.optimize(solver_name="highs", solver_options={"threads": 1, "output_flag": False},
                           log_to_console=False, progress=False)
    if status != "ok":
        return None
    lmp = n.buses_t.marginal_price.reindex(columns=AREAS)
    flow = n.links_t.p0
    gen = n.generators_t.p
    th_av = pd.Series(pav[units].values, index=units).groupby(areas_u.values).sum().reindex(AREAS).fillna(0)
    margin = ((th_av.values[None, :] + fixed.values + solar.values + wind.values - demand.values)
              / demand.values.clip(min=1))
    gu = gen[units].values
    out = []
    for a in AREAS:
        ia = np.flatnonzero(areas_u.values == a)
        imp = np.zeros(48)
        for ln, (b0, b1) in LINES.items():
            if b1 == a:
                imp += flow[ln].values
            elif b0 == a:
                imp -= flow[ln].values
        out.append(pd.DataFrame({
            "date": day, "slot": sn, "area": a, "price_fund": lmp[a].values, "margin": margin[:, AREAS.index(a)],
            "scarcity_MW": gen[f"{a} scarcity"].values, "sink_MW": -gen[f"{a} sink"].values,
            "vre_curt_MW": solar[a].values + wind[a].values - gen[f"{a} solar"].values - gen[f"{a} wind"].values,
            "net_import_MW": imp, "thermal_av_MW": th_av[a],
            "headroom_MW": th_av[a] - gu[:, ia].sum(1) if len(ia) else 0.0,
            "netload_MW": demand[a].values - fixed[a].values - solar[a].values - wind[a].values}))
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------ forecast.py から呼ぶ入口
def static_path(models_dir):
    """静的表：models/fund/static.pkl，なければ非公開データリポジトリ（JEPX_DATA_DIR/fund/static.pkl）。"""
    for p in (os.path.join(models_dir, "fund", "static.pkl"),
              os.path.join(os.environ.get("JEPX_DATA_DIR", ""), "fund", "static.pkl")):
        if p and os.path.exists(p):
            return p
    return None


def available(models_dir):
    return static_path(models_dir) is not None and os.path.exists(os.path.join(models_dir, "fund", "stage1_meta.json"))


def features(models_dir, dx, js, Wh, Wt, CAL, occto_fn, hjks_recs, cache_dir):
    """dx（日付の並び）の行番号 js について基本面特徴 FU (9, 48, 7) を返す {j: FU}。
    Wh = ERA5 加重（直近は予報で補完），Wt = fc_day1 加重，CAL = models.calendar(dx)。"""
    from . import stage1 as s1, tso as ts
    ST = load_static(static_path(models_dir))
    t0 = time.time()
    M, meta = s1.load(os.path.join(models_dir, "fund"))
    days = pd.DatetimeIndex([dx[j] for j in js])
    tso, info = ts.fetch_all(days.min() - pd.Timedelta(days=40), days.max() - pd.Timedelta(days=1))
    Y = s1.tso_hourly(tso, dx)
    ev = hjks_event_table(hjks_recs)
    print(f"需給モデル：エリア需給実績を取得（{time.time() - t0:.0f} 秒）", flush=True)
    fuel = fuel_monthly(cache_dir, snapshot=ST.get("fuel"))
    mc = marginal_cost(ST, fuel, days)
    print(f"需給モデル：燃料価格 {fuel.attrs.get('source')}（{time.time() - t0:.0f} 秒）", flush=True)
    out, log = {}, {"tso": info, "fuel": fuel.attrs.get("source")}
    for j in js:
        day = dx[j]
        try:
            occ = occto_fn(day)[:, :, 2]
        except Exception:  # noqa: BLE001  OCCTO が取れなければ第一段階の需要だけ（研究の 2025-04 以前と同じ）
            occ = None
        fc = s1.exante_fc(s1.predict(M, Wh, Wt, Y, CAL, j, meta), day, occ)
        r = solve_day(ST, day, build_day(ST, day, fc, tso, ev, mc))
        print(f"需給モデル：{day.date()} の LP {'OK' if r is not None else '失敗'}（{time.time() - t0:.0f} 秒）", flush=True)
        if r is None:
            continue
        r["a"] = r.area.map({a: k for k, a in enumerate(AREAS)})
        FU = np.full((len(AREAS), 48, len(FUV)), np.nan)
        FU[r.a.values, r.slot.values - 1] = r[FUV].values
        out[j] = FU
    return out, log
