# -*- coding: utf-8 -*-
"""修正層（v2.6 予定）：P3 の残差を XGBoost で補正し、地板（0.01 円）分類器で下限コマを判定する。
研究 research/xp/struct/stack_split_q.py（--no-tq --no-curve --delta --sens p3w，E102 の p3nsd_site）と
capfloor.py（--tfpat out_p3w --no-tq）の特徴量をそのまま再現する。モデルは models/corr/（研究側で --export して学習）。

入力データ（すべて公開・ログイン不要。D = 予測対象日。すべて D−1 10:00 の入札締切前に公表済み）
  JEPX 入札カーブ（受渡日 D−1，D−2 に公表）      https://www.jepx.jp/electricpower/market-data/spot/bid_curves.html
  OCCTO 広域予備率 翌々日断面（D は D−2 夕方公表）  https://web-kohyo.occto.or.jp/kks-web-public/download
  HJKS 発電所停止情報（D−1 10:00 までに公表された分） https://hjks.jepx.or.jp/hjks/outages
生データはリポジトリに保存しない（cache/ のみ，.gitignore 済み）。"""
import glob, gzip, io, json, os, re, ssl, time, urllib.parse, urllib.request, http.cookiejar
import numpy as np, pandas as pd
from .data import AREAS, CACHE, NA, S, UA

MDIR_NAME = "corr"
FUELS = ["nuclear", "coal", "lng", "oil"]
JP = {"北海道": "Hokkaido", "東北": "Tohoku", "東京": "Tokyo", "中部": "Chubu", "北陸": "Hokuriku",
      "関西": "Kansai", "中国": "Chugoku", "四国": "Shikoku", "九州": "Kyushu", "沖縄": "Okinawa"}
HFUEL = {"原子力": "nuclear", "火力（石炭）": "coal", "火力（ガス）": "lng", "火力（石油）": "oil", "水力": "hydro"}


def _get(url, headers=None, data=None, opener=None, tries=5, timeout=120):
    req = urllib.request.Request(url, headers={**UA, **(headers or {})}, data=data)
    for k in range(tries):
        try:
            with (opener.open(req, timeout=timeout) if opener else urllib.request.urlopen(req, timeout=timeout)) as r:
                return r.read()
        except Exception as e:
            if k == tries - 1: raise
            print(f"  retry {k + 1}: {e}", flush=True); time.sleep(10 * (k + 1))


# ---------------------------------------------------------------- JEPX 入札カーブ（全国）
def bidcurve(day):
    """受渡日 day の全国カーブ（分断エリア連番が空の行）。列 s, p, sell, buy。"""
    d = os.path.join(CACHE, "bidcurves"); os.makedirs(d, exist_ok=True)
    k = pd.Timestamp(day).strftime("%Y%m%d"); fn = os.path.join(d, f"{k}.csv.gz")
    if not os.path.exists(fn):
        b = _get(f"https://www.jepx.jp/js/csv_read.php?dir=spot_bid_curves&file=spot_bid_curves_{k}.csv",
                 {"Referer": "https://www.jepx.jp/electricpower/market-data/spot/bid_curves.html", "Cache-Control": "no-cache"})
        if not b.lstrip(b"\xef\xbb\xbf").startswith("電力受渡日".encode("utf-8")):
            raise RuntimeError(f"入札カーブ {k}: 未公表または応答が不正")
        with gzip.open(fn, "wb") as f: f.write(b)
    x = pd.read_csv(fn, encoding="utf-8", header=0, names=["d", "s", "p", "sell", "buy", "g"])
    return x[x.g.isna()]


CV = ["p_clear", "head", "margin", "slope_up", "sell_001", "buy_tot", "sell_tot", "sell_at_10", "sell_at_20", "buy_at_30"]


def curve_summary(x):
    """research/xp/bidcurve_features.py と同じ定義 → (48, len(CV))。研究側は小数 2 桁で保存しているので丸める。"""
    out = np.full((S, len(CV)), np.nan)
    for s, g in x.groupby("s"):
        if not 1 <= s <= S: continue
        p, se, bu = g.p.values, g.sell.values, g.buy.values
        o = np.lexsort((se, p)); p, se, bu = p[o], se[o], bu[o]
        i = int(np.argmax(se >= bu)) if (se >= bu).any() else len(p) - 1
        sell_at = lambda v: float(se[p <= v].max()) if (p <= v).any() else 0.0
        r = {"p_clear": p[i], "q_clear": float(min(se[i], bu[i])), "sell_001": sell_at(0.01), "sell_tot": float(se.max()),
             "buy_tot": float(bu.max()), "slope_up": (sell_at(p[i] + 2) - sell_at(p[i])) / 2,
             "sell_at_10": sell_at(10), "sell_at_20": sell_at(20), "buy_at_30": float(bu[p >= 30].max()) if (p >= 30).any() else 0.0}
        r = {k: round(v, 2) for k, v in r.items()}
        r["head"] = r["sell_001"] - r["buy_tot"]; r["margin"] = r["sell_tot"] - r["q_clear"]
        out[s - 1] = [r[c] for c in CV]
    return out


SENS_COLS = ["up1", "up2", "dn1", "dn2", "tup1", "tup2", "tdn1", "tdn2"]


def curve_sens(x, anchor):
    """research/xp/mk_curve_feats.py と同じ：前日カーブ上の ±1/2 GW の価格変化（交点と予測価格 anchor (9,48) の位置）→ (9,48,8)。"""
    K = np.array([1000.0, 2000.0]); F = np.full((NA, S, 8), np.nan)
    for s, g in x.groupby("s"):
        if not 1 <= s <= S: continue
        p = g.p.values; E = g.sell.values - g.buy.values; o = np.argsort(p, kind="stable"); p, E = p[o], np.maximum.accumulate(E[o])
        P = lambda q: p[np.minimum(np.searchsorted(E, q, side="left"), len(p) - 1)]
        p0 = P(0.0); up, dn = P(K) - p0, p0 - P(-K)
        ph = anchor[:, s - 1]; qh = E[np.clip(np.searchsorted(p, ph, side="right") - 1, 0, len(p) - 1)]
        tup = P(qh[:, None] + K[None]) - ph[:, None]; tdn = ph[:, None] - P(qh[:, None] - K[None])
        F[:, s - 1] = np.column_stack([np.repeat(up[None], NA, 0), np.repeat(dn[None], NA, 0), tup, tdn])
    return F


# ---------------------------------------------------------------- OCCTO 広域予備率（翌々日断面）
def occto_d2(day):
    """対象日 day の翌々日断面（D−2 の最終版）→ (9, 48, 3) = [広域予備率 %, エリア供給力 MW, エリア需要 MW]。"""
    d = os.path.join(CACHE, "occto"); os.makedirs(d, exist_ok=True)
    day = pd.Timestamp(day); fn = os.path.join(d, f"kks05_{day:%Y%m%d}.csv")
    if not os.path.exists(fn):
        b = _get("https://web-kohyo.occto.or.jp/kks-web-public/download/downloadCsv?" +
                 urllib.parse.urlencode({"jhSybt": "05", "tgtYmdFrom": f"{day:%Y/%m/%d}", "tgtYmdTo": f"{day:%Y/%m/%d}"}))
        if b"<!doctype html>" in b[:300].lower():
            raise RuntimeError(f"OCCTO 翌々日 {day.date()}: 未公表")
        open(fn, "wb").write(b)
    raw = open(fn, "rb").read().decode("utf-8-sig").split("\n", 1)[1]
    df = pd.read_csv(io.StringIO(raw), dtype=str)
    out = np.full((NA, S, 3), np.nan); ai = {a: k for k, a in enumerate(AREAS)}
    for _, r in df.iterrows():
        a = JP.get(r["エリア名"])
        if a not in ai: continue
        hh, mm = int(r["時刻"][:2]), int(r["時刻"][3:5]); s = (hh * 60 + mm - 30) // 30     # 時刻 = コマの終了時刻
        out[ai[a], s] = [float(r["広域予備率(%)"]), float(r["エリア供給力(MW)"]), float(r["エリア需要(MW)"])]
    return out


# ---------------------------------------------------------------- HJKS 停止情報
def hjks_events():
    """HJKS の全停止レコード（w2ui の JSON エンドポイント，1 万件ずつ）。1 日 1 回だけ取得して cache に置く。"""
    d = os.path.join(CACHE, "hjks"); os.makedirs(d, exist_ok=True)
    fn = os.path.join(d, f"outages_{pd.Timestamp.now(tz='Asia/Tokyo'):%Y%m%d%H}.json.gz")
    if os.path.exists(fn):
        return json.load(gzip.open(fn, "rt", encoding="utf-8"))
    try:
        recs = _hjks_download()
    except Exception as e:  # noqa: BLE001  取得に失敗したら 30 時間以内の直近のキャッシュを使う
        old = sorted(glob.glob(os.path.join(d, "outages_*.json.gz")))
        if not old or time.time() - os.path.getmtime(old[-1]) > 30 * 3600:
            raise
        print(f"HJKS の取得に失敗（{e}）。キャッシュ {os.path.basename(old[-1])} を使います", flush=True)
        return json.load(gzip.open(old[-1], "rt", encoding="utf-8"))
    json.dump(recs, gzip.open(fn, "wt", encoding="utf-8"))
    return recs


def _hjks_download():
    # HJKS のサーバーは古い暗号スイート（TLS 1.2，SECLEVEL 1 相当）しか受け付けない。証明書の検証はそのまま行う。
    ctx = ssl.create_default_context(); ctx.set_ciphers("DEFAULT:@SECLEVEL=1")
    cj = http.cookiejar.CookieJar()
    op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj), urllib.request.HTTPSHandler(context=ctx))
    page = _get("https://hjks.jepx.or.jp/hjks/outages", opener=op).decode("utf-8", "ignore")
    tok = re.search(r'name="_csrf" value="([^"]+)"', page).group(1)
    recs, off, total = [], 0, None
    while total is None or off < total:
        body = urllib.parse.urlencode({"cmd": "get-records", "limit": 10000, "offset": off, "_csrf": tok}).encode()
        js = json.loads(_get("https://hjks.jepx.or.jp/hjks/outages_ajax", data=body, opener=op,
                             headers={"Content-Type": "application/x-www-form-urlencoded"}))
        total = js["total"]; recs += js["records"]; off += 10000; time.sleep(2)
    return recs


def hjks_known(recs, days):
    """research の outage_known_daily と同じ定義（cache/fundamentals/collector_scripts/build_hjks.py）で、
    各日 D について D−1 10:00 までに公表されたレコードだけを数え、(planned + unplanned − longterm) を GW で返す → (len(days), 9, 4)。"""
    ev = pd.DataFrame(recs)
    num = lambda s: pd.to_numeric(s.astype(str).str.replace(",", "").str.strip(), errors="coerce")
    e = pd.DataFrame({"id": ev["id"].astype(int), "area": ev["area"].map(JP), "fuel": ev["format"].map(HFUEL).fillna("other"),
                      "plant": ev["plantcd"].astype(str), "unit": ev["unitcd"].astype(str), "inst": num(ev["maxcapacity"]),
                      "cls": ev["maintemode"], "typ": ev["assortment"], "down": num(ev.get("downcapacity", pd.Series(np.nan, index=ev.index))),
                      "start": pd.to_datetime(ev["startdt"], errors="coerce"), "eed": pd.to_datetime(ev["restartschdt"], errors="coerce"),
                      "upd": pd.to_datetime(ev["upddt"], errors="coerce")})
    der = e.cls.eq("出力低下")
    red = pd.Series(np.where(der, e.down, e.inst), index=e.index); red = red.where(red.notna() & (red > 0), e.inst)
    e["mw"] = np.minimum(red, e.inst.where(e.inst > 0, red)) / 1e6        # kW → GW（研究 xpdata と同じ単位）
    e["unpl"] = e.cls.eq("計画外停止") | (der & e.typ.eq("低下・設備故障"))
    e = e.sort_values("id"); e["pub"] = e.upd[::-1].cummin()[::-1]; e = e.sort_index()
    e = e[e.start.notna() & (e.start <= pd.Timestamp("2035-01-01")) & e.area.isin(AREAS)].copy()
    e["sd"] = e.start.dt.normalize(); open_end = e.eed.isna() | (e.eed > pd.Timestamp("2035-01-01"))
    end = e.eed.where(~open_end); end = end.where(end >= e.sd, e.sd)
    e["key"] = e.plant + "|" + e.unit
    ok = e.sort_values(["key", "start", "id"]); nxt = ok.groupby("key")["sd"].shift(-1); nxt = nxt.where(nxt > ok.sd)
    e["end"] = end.where(~open_end, (nxt - pd.Timedelta(days=1)).reindex(e.index).fillna(pd.Timestamp("2099-12-31")))
    e["longt"] = open_end | e.typ.eq("停止・長期計画停止") | ((e.eed - e.sd).dt.days > 365)
    out = np.zeros((len(days), NA, len(FUELS))); ai = {a: k for k, a in enumerate(AREAS)}
    for j, D in enumerate(pd.DatetimeIndex(days)):
        cut = D - pd.Timedelta(days=1) + pd.Timedelta(hours=10)
        r = e[(e.sd <= D) & (e.end >= D) & (e.pub <= cut)].copy()
        r = r.sort_values(["key", "mw", "unpl"], ascending=[True, False, False]).drop_duplicates("key")   # 同一ユニットの重複は最大のみ
        r["tr"] = r.mw * (~r.longt)                                         # planned + unplanned − longterm
        g = r.groupby(["area", "fuel"]).tr.sum()
        for (a, f), v in g.items():
            if f in FUELS: out[j, ai[a], FUELS.index(f)] = max(v, 0.0)
    return out


# ---------------------------------------------------------------- 特徴量（研究の X と同じ列）
def _off(CAL):
    off = ((CAL[:, 5] + CAL[:, 6] + CAL[:, 7] + CAL[:, 8] + CAL[:, 9]) > 0).astype(float)
    return off, np.r_[0, off[:-1]], np.r_[off[1:], 0]


def rows(i, month, AP, SP, CAL, W, TF, RM, HJ, CF=None, CUR=None, sup=True, delta=True, FU=None):
    """i = 対象日の行番号。AP (D,9,48)（i 行は未使用），SP (D,48)，CAL (D+1, 13)（翌日の休日判定に i+1 行が必要），
    W (D,9,3,24) = fc_day1 加重気象，TF (9,48) = 補正前 P3，RM {i, i−1: (9,48,3)}，HJ {i, i−1: (9,4)}，
    CF (9,48,8) 感度（修正層），CUR (48,10) 前日カーブ要約（地板分類）。→ DataFrame（9×48 行）。"""
    OFF, OFF_P, OFF_N = _off(CAL); BR = ((OFF == 0) & (OFF_P == 1) & (OFF_N == 1)).astype(float)
    out = []; h = np.arange(S) // 2; hh = np.maximum(h - 1, 0)
    dow = int(np.argmax(CAL[i, :7]))
    for a in range(NA):
        f = {"a": np.full(S, a), "slot": np.arange(S), "tf": TF[a], "ap_l1": AP[i - 1, a], "ap_l7": AP[i - 7, a], "sys_l1": SP[i - 1],
             "dow": np.full(S, dow), "mon": np.full(S, month), "hol": np.full(S, CAL[i, 7]), "obon": np.full(S, CAL[i, 8]),
             "nye": np.full(S, CAL[i, 9]), "off": np.full(S, OFF[i]), "off_prev": np.full(S, OFF_P[i]), "off_next": np.full(S, OFF_N[i]),
             "bridge": np.full(S, BR[i]), "ap28": np.full(S, np.nanmean(AP[i - 28:i, a])), "G": W[i, a, 1, h], "T": W[i, a, 0, h],
             "Gsum": np.nansum(W[i, :, 1, h], 1), "dGsum": np.nansum(W[i, :, 1, h] - W[i - 1, :, 1, h], 1)}
        if CUR is not None:
            f.update({f"c_{c}": CUR[:, k] for k, c in enumerate(CV)})
        R0, R1 = RM[i], RM[i - 1]; H0, H1 = HJ[i], HJ[i - 1]
        if sup:
            f.update({"rm": R0[a, :, 0], "rm_min": np.nanmin(R0[:, :, 0], 0) if not np.isnan(R0[:, :, 0]).all() else np.full(S, np.nan),
                      "occ_res": np.nansum(R0[:, :, 1] - R0[:, :, 2], 0) if not np.isnan(R0[:, :, 1]).all() else np.full(S, np.nan),
                      **{f"hj_{fu}": np.full(S, H0[:, j].sum()) for j, fu in enumerate(FUELS)},
                      **{f"hja_{fu}": np.full(S, H0[a, j]) for j, fu in enumerate(FUELS)}})
        if delta:
            hj = H0 - H1; dem = R0[a, :, 2]
            f.update({"dT": W[i, a, 0, h] - W[i - 1, a, 0, h], "dT7": W[i, a, 0, h] - np.nanmean(W[i - 7:i, a, 0, h], 0),
                      "dG": W[i, a, 1, h] - W[i - 1, a, 1, h], "dWS": W[i, a, 2, h] - W[i - 1, a, 2, h],
                      "Gramp": W[i, a, 1, h] - W[i, a, 1, hh], "Gsum_ramp": np.nansum(W[i, :, 1, h] - W[i, :, 1, hh], 1),
                      "dem_ramp": dem - np.r_[dem[:2], dem[:-2]], "dem_d1": dem - R1[a, :, 2], "rm_d1": R0[a, :, 0] - R1[a, :, 0],
                      "rmmin_d1": (np.nanmin(R0[:, :, 0], 0) - np.nanmin(R1[:, :, 0], 0)) if not (np.isnan(R0[:, :, 0]).all() or np.isnan(R1[:, :, 0]).all()) else np.full(S, np.nan),
                      "hj_new": np.full(S, np.clip(hj, 0, None).sum()), "hja_new": np.full(S, np.clip(hj[a], 0, None).sum()),
                      "hj_d": np.full(S, hj.sum()), "hja_d": np.full(S, hj[a].sum()),
                      "hi_l1": (AP[i - 1, a] >= 30).astype(float), "hi_l1_any": np.full(S, float((AP[i - 1, a] >= 30).any())),
                      "hi7": (AP[i - 7:i, a] >= 30).mean(0), "ap_mom": AP[i - 1, a] - AP[i - 2, a], "ap_dev7": AP[i - 1, a] - AP[i - 7:i, a].mean(0)})
        if CF is not None:
            f.update({f"cf_{c}": CF[a, :, k] for k, c in enumerate(SENS_COLS)})
            f["cf_tw2"] = CF[a, :, SENS_COLS.index("tup2")] + CF[a, :, SENS_COLS.index("tdn2")]
        if FU is not None:                                  # v2.7：基本面モデル（jepxfc/fund.py）の 7 特徴 + P3 との差
            f.update({f"fu_{k}": FU[a, :, k] for k in range(FU.shape[-1])})
            f["fu_dev"] = FU[a, :, 0] - TF[a]
        out.append(pd.DataFrame(f))
    return pd.concat(out, ignore_index=True)


def available(models_dir, name=MDIR_NAME):
    d = os.path.join(models_dir, name)
    return all(os.path.exists(os.path.join(d, f)) for f in ("corr_meta.json", "floor_meta.json", "floor.json"))


def load(models_dir, name=MDIR_NAME):
    """name = corr（v2.6）または corr_f（v2.7，基本面特徴あり）。"""
    import xgboost as xgb
    d = os.path.join(models_dir, name)
    cm = json.load(open(os.path.join(d, "corr_meta.json"), encoding="utf-8")); fm = json.load(open(os.path.join(d, "floor_meta.json"), encoding="utf-8"))
    regs = []
    for m in cm["models"]:
        r = xgb.XGBRegressor(); r.load_model(os.path.join(d, f"corr_{m['name']}.json")); regs.append(r)
    clf = xgb.XGBClassifier(); clf.load_model(os.path.join(d, "floor.json"))
    return {"corr_meta": cm, "floor_meta": fm, "regs": regs, "floor": clf}


def predict(M, i, month, AP, SP, CAL, W, TF, RM, HJ, curve_prev, FU=None):
    """→ (補正後 P3 (9,48)，地板確率 (9,48)，情報 dict)。curve_prev = 受渡日 D−1 の全国カーブ。"""
    CF = curve_sens(curve_prev, TF); CUR = curve_summary(curve_prev)
    Xc = rows(i, month, AP, SP, CAL, W, TF, RM, HJ, CF=CF, FU=FU)
    Xf = rows(i, month, AP, SP, CAL, W, TF, RM, HJ, CUR=CUR, delta=False)
    fc, ff = M["corr_meta"]["feat"], M["floor_meta"]["feat"]
    miss = [c for c in fc if c not in Xc] + [c for c in ff if c not in Xf]
    if miss: raise ValueError(f"特徴量が足りません: {miss}")
    res = np.mean([r.predict(Xc[fc]) for r in M["regs"]], 0).reshape(NA, S)
    pf = M["floor"].predict_proba(Xf[ff])[:, 1].reshape(NA, S)
    return TF + res, pf, {"n_nan_corr": int(Xc[fc].isna().sum().sum()), "n_nan_floor": int(Xf[ff].isna().sum().sum())}, Xc[["a", "slot"] + [c for c in fc if c not in ("a", "slot")]], Xf[["a", "slot"] + [c for c in ff if c not in ("a", "slot")]]


def save_rows(data_dir, day, Xc, Xf, corr_name="corr"):
    """毎月の再学習用に，対象日の特徴量を非公開の特徴量リポジトリ（JEPX_DATA_DIR）に保存する。価格 y は学習時に JEPX から付ける。"""
    for nm, X in ((corr_name, Xc), ("floor", Xf)):
        d = os.path.join(data_dir, "rows", "live", nm); os.makedirs(d, exist_ok=True)
        X = X.copy(); X.insert(0, "d", pd.Timestamp(day))
        X.astype({c: "float32" for c in X.columns if c not in ("d", "a", "slot")}).to_parquet(os.path.join(d, f"{pd.Timestamp(day).date()}.parquet"), index=False)
