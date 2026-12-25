# -*- coding: utf-8 -*-
"""跨年份滚动回测用的数据层（可移植：只依赖本目录下的 data/）。

Fold(fold_end) 定义一次回测：测试期 = fold_end 之前（含）365 天；验证期 = 测试期前 120 天；训练 = 更早的全部日子。
天气：所有 fold 统一用 ERA5 实况作为目标日天气（前日预报的存档只从 2025-11 起，旧年份无法使用）。
基本面：TSO 需给实绩（d-1 日在发布时刻不完整 → 由模型代码屏蔽）、HJKS 停机（known = 发布时刻已公告的）。
"""
import os, glob
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "data")
AREAS = ["Hokkaido", "Tohoku", "Tokyo", "Chubu", "Hokuriku", "Kansai", "Chugoku", "Shikoku", "Kyushu"]
NA, S, LOOK, N_TEST, N_VAL = 9, 48, 28, 365, 120
WVARS = ["temperature_2m", "shortwave_radiation", "wind_speed_100m"]
FVARS = ["demand", "solar_pot", "wind_pot", "nuclear", "resid", "interconnector"]
FUELS = ["nuclear", "coal", "lng", "oil"]


class Base:
    """与 fold 无关的原始数组（读一次即可）。"""
    def __init__(self):
        raw = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(DATA, "jepx", "spot_summary_*.csv")))])
        raw = raw.iloc[:, :15]
        raw.columns = ["date", "slot", "sell_bid", "buy_bid", "volume", "sys"] + AREAS
        raw["date"] = pd.to_datetime(raw["date"])
        raw = raw.sort_values(["date", "slot"]).drop_duplicates(["date", "slot"])
        raw["Hokkaido"] = raw["Hokkaido"].fillna(raw["Tohoku"])
        self.dates = pd.DatetimeIndex(raw["date"].unique()); D = self.D = len(self.dates)
        self.AP = raw[AREAS].values.reshape(D, S, NA).transpose(0, 2, 1).astype(np.float64)
        self.SP = raw["sys"].values.reshape(D, S).astype(np.float64)
        self.V = raw["volume"].values.reshape(D, S) / 1e6
        hol = set(pd.to_datetime(pd.read_csv(os.path.join(DATA, "jepx", "holidays.csv")).iloc[:, 0], format="%Y/%m/%d"))
        d = self.dates; dow = d.dayofweek.values; doy = 2 * np.pi * d.dayofyear.values / 365.25
        self.dow = dow
        self.CAL = np.column_stack([np.eye(7)[dow], [x in hol for x in d],
                                    (d.month == 8) & (d.day >= 13) & (d.day <= 16),
                                    ((d.month == 12) & (d.day >= 29)) | ((d.month == 1) & (d.day <= 3)),
                                    np.sin(doy), np.cos(doy)]).astype(float)
        # 历史各天的天气（交易时已是事实）与目标日天气（交易时只有预报）分开设定：
        #   XP_WHIST=era5_weighted XP_WTGT=fc_day1_weighted → 目标日用前一日预报，预报缺失处退回实况
        wh = os.environ.get("XP_WHIST", "era5"); wt = os.environ.get("XP_WTGT", wh)
        self.W = self._weather(wh)
        WF = self.W if wt == wh else self._weather(wt)
        self.WTMISS = np.isnan(WF) & ~np.isnan(self.W)          # 预报缺失、只能靠实况补的格点
        self.WT = np.where(np.isnan(WF), self.W, WF)
        # E97：XP_WFILL=clim → 测试期（≥ XP_WFILL_FROM 或各 Fold 的测试起点）预报缺失处改用气候值
        #   （该日之前 ERA5 的 区域×变量×月×小时 平均），不再用实况（2022–2024-02 风速、部分日射缺失 → 前视）
        self.wfill = os.environ.get("XP_WFILL", "")
        if self.wfill == "clim" and os.environ.get("XP_WFILL_FROM"):
            self.WT = self.wt_clim_fill(int(np.searchsorted(self.dates, pd.Timestamp(os.environ["XP_WFILL_FROM"]))))
        self.wkinds = (wh, wt)
        self.F = self._tso()
        self.HJ_known = self._hjks("outage_known_daily.csv.gz")
        self.HJ_full = self._hjks("outage_daily.csv.gz")
        self.FUEL = self._fuel()
        ic = pd.read_csv(os.path.join(DATA, "occto", "ic_features.csv.gz"), index_col=0, parse_dates=True)
        self.IC = ic.reindex(self.dates).values          # D-2 公表 → 历史与目标日都可用；2016-06 前为 NaN

    def _fuel(self):
        """燃料价格与汇率（对数）。第 d 天用 fuel_daily 中 d-1 日那一行（= d-1 日 0 时已公开的最新值，早于 d-1 日 10:00 的发布时刻）。"""
        f = pd.read_csv(os.path.join(DATA, "fuel", "fuel_daily.csv.gz"), parse_dates=["date"]).set_index("date")
        fx = f["DEXJPUS"]
        if os.environ.get("XP_FUELSRC") == "yahoo":     # E105：CME 期货日度收盘（Yahoo，仅研究用），第 d 天用纽约日期 ≤ d−2 的值
            import json
            def _y(s):
                d = json.load(open(os.path.join(DATA, "fuel_yahoo", f"{s}.json")))["chart"]["result"][0]
                t = pd.to_datetime(d["timestamp"], unit="s").tz_localize("UTC").tz_convert("America/New_York").date
                return pd.Series(d["indicators"]["quote"][0]["close"], index=pd.to_datetime(t)).dropna().groupby(level=0).last()
            Y = pd.concat([_y("JKM=F"), _y("TTF=F"), _y("BZ=F"), _y("NG=F"), fx.dropna()], axis=1)
            ix = self.dates - pd.Timedelta(days=2)
            return np.log(Y.reindex(Y.index.union(ix)).ffill().reindex(ix)).bfill().values
        cols = [f["DCOILBRENTEU"] * fx, f["DHHNGSP"] * fx, fx, f["PNGASJPUSDM"] * fx, f["PCOALAUUSDM"] * fx,
                f["PNGASEUUSDM"] * fx, f["JP_customs_LNG_JPY_per_t"], f["JP_customs_coal_JPY_per_t"], f["JP_customs_crude_JPY_per_kl"]]
        X = np.log(pd.concat(cols, axis=1)).reindex(self.dates - pd.Timedelta(days=1)).ffill().bfill().values
        return X

    def wt_clim_fill(self, t0):
        """目标日天气：第 t0 天及以后预报缺失的格点用气候值（t0 之前 ERA5 的 区域×变量×月×小时 平均）替代。"""
        WT = self.WT.copy(); mon = self.dates.month.values
        for m in range(1, 13):
            past = np.where((mon == m) & (np.arange(self.D) < t0))[0]
            fut = np.where((mon == m) & (np.arange(self.D) >= t0))[0]
            if len(fut) == 0 or len(past) == 0: continue
            clim = np.nanmean(self.W[past], 0)                                   # (NA, 3, 24)
            blk = WT[fut]; miss = self.WTMISS[fut]
            WT[fut] = np.where(miss, np.broadcast_to(clim, blk.shape), blk)
        return WT

    def _weather(self, kind):
        df = pd.read_csv(os.path.join(DATA, "weather", f"{kind}.csv"), index_col=0, parse_dates=True)
        df.columns = pd.MultiIndex.from_tuples([tuple(c.split("|")) for c in df.columns])
        out = np.full((self.D, NA, 3, 24), np.nan)
        df = df[(df.index >= self.dates[0]) & (df.index < self.dates[-1] + pd.Timedelta(days=1))]
        di = (df.index.normalize() - self.dates[0]).days.values; hi = df.index.hour.values
        for k, v in enumerate(WVARS):
            for a, ar in enumerate(AREAS): out[di, a, k, hi] = df[(v, ar)].values
        return out

    def _tso(self):
        out = np.full((self.D, NA, len(FVARS), 24), np.nan); pos = {d: i for i, d in enumerate(self.dates)}
        for a, ar in enumerate(AREAS):
            fn = os.path.join(DATA, "tso", f"{ar}.csv.gz")
            if not os.path.exists(fn):   # 送配电公司数据不可再分发：缺文件时警告并保留 NaN（见 experiments/README）
                print(f"WARNING: {fn} missing; TSO features for {ar} are NaN (run data_scripts to fetch)", flush=True); continue
            t = pd.read_csv(fn)
            t["datetime"] = pd.to_datetime(t["datetime"].str.slice(0, 19))
            z = lambda c: t[c].fillna(0.0)
            t["solar_pot"] = z("solar") + z("solar_curtailed"); t["wind_pot"] = z("wind") + z("wind_curtailed")
            t["resid"] = t["demand"] - z("solar") - z("wind") - z("nuclear") - z("hydro") - z("geothermal") - z("biomass")
            h = t.set_index("datetime")[FVARS].resample("h").mean()
            di = np.array([pos.get(x, -1) for x in h.index.normalize()]); ok = di >= 0
            for k, v in enumerate(FVARS): out[di[ok], a, k, h.index.hour.values[ok]] = h[v].values[ok]
        for d in range(7, self.D):
            m = np.isnan(out[d]); out[d][m] = out[d - 7][m]
        return out

    def _hjks(self, fname):
        fn = os.path.join(DATA, "hjks", fname)
        if not os.path.exists(fn):       # HJKS 数据不再分发：缺文件时警告并返回 0
            print(f"WARNING: {fn} missing; HJKS outage features are 0 (run data_scripts to fetch)", flush=True)
            return np.zeros((self.D, NA, len(FUELS)))
        k = pd.read_csv(fn, parse_dates=["date"])
        k["tr"] = (k["planned_MW"] + k["unplanned_MW"] - k["longterm_MW"]).clip(lower=0) / 1000
        p = k.pivot_table(index="date", columns=["area", "fuel"], values="tr", aggfunc="sum")
        out = np.zeros((self.D, NA, len(FUELS)))
        for a, ar in enumerate(AREAS):
            for j, fu in enumerate(FUELS):
                if (ar, fu) in p.columns: out[:, a, j] = p[(ar, fu)].reindex(self.dates).fillna(0).values
        return out


class Fold:
    """一次回测的划分与标准化（只用该 fold 的训练期统计量）。"""
    def __init__(self, B, fold_end):
        self.B = B
        last = int(np.where(B.dates == pd.Timestamp(fold_end))[0][0])
        self.test = np.arange(last - N_TEST + 1, last + 1)
        trv = np.arange(LOOK, self.test[0]); self.tr, self.va = trv[:-N_VAL], trv[-N_VAL:]
        tr = self.tr
        self.pm, self.ps = B.AP[: tr[-1] + 1].mean(), B.AP[: tr[-1] + 1].std()
        self.vm, self.vs = B.V[: tr[-1] + 1].mean(), B.V[: tr[-1] + 1].std()
        wm = np.nanmean(B.W[tr], axis=(0, 1, 3)); ws = np.nanstd(B.W[tr], axis=(0, 1, 3))
        self.WN = np.nan_to_num((B.W - wm[None, None, :, None]) / ws[None, None, :, None])
        WT = B.wt_clim_fill(self.test[0]) if B.wfill == "clim" else B.WT                    # E97：测试期缺失 → 气候值
        self.WTN = np.nan_to_num((WT - wm[None, None, :, None]) / ws[None, None, :, None])   # 目标日天气（同一标准化）
        fm = np.nanmean(B.F[tr], axis=(0, 3), keepdims=True); fs = np.nanstd(B.F[tr], axis=(0, 3), keepdims=True)
        # 标准差下限 = 该区域训练期平均需求的 10%：训练期为 0 的变量（如重启前的原子能）不会在测试期爆炸
        dem = np.nanmean(B.F[tr][:, :, FVARS.index("demand")], axis=(0, 2))
        fs = np.maximum(fs, 0.1 * dem[None, :, None, None])
        self.FN = np.nan_to_num((B.F - fm[0]) / fs[0])
        icm, ics = np.nanmean(B.IC[tr], 0), np.nanstd(B.IC[tr], 0)
        self.ICN = np.nan_to_num((B.IC - icm) / np.maximum(np.nan_to_num(ics), 0.05))
        # 精简版：每线 每日 [正向最小空容量比, 逆向最小空容量比, 平均予想潮流比, 作業フラグ] = 32 维
        r = B.IC[:, :192].reshape(len(B.IC), 8, 3, 8)
        with np.errstate(all="ignore"):
            icd = np.concatenate([np.nanmin(r[:, :, 0], -1), np.nanmin(r[:, :, 1], -1), np.nanmean(r[:, :, 2], -1), B.IC[:, 192:]], 1)
        dm, ds = np.nanmean(icd[tr], 0), np.nanstd(icd[tr], 0)
        self.ICDN = np.nan_to_num((icd - dm) / np.maximum(np.nan_to_num(ds), 0.05))
        self.FUELN = (B.FUEL - B.FUEL[tr].mean(0)) / (B.FUEL[tr].std(0) + 1e-6)
        nat = B.F[:, :, FVARS.index("resid")].sum(1)
        self.NATN = np.nan_to_num((nat - nat[tr].mean()) / nat[tr].std())

    def shift(self, i0):
        """把测试期起点后移 i0 天（滚动重训用）：训练/验证扩展到新起点之前；标准化统计量保持 fold 初始值不变。"""
        t0 = self.test[0] + i0; self.test = np.arange(t0, self.test[-1] + 1)
        trv = np.arange(LOOK, t0); self.tr, self.va = trv[:-N_VAL], trv[-N_VAL:]

    def info(self):
        d = self.B.dates
        return f"train {d[self.tr[0]].date()}~{d[self.tr[-1]].date()} | val ~{d[self.va[-1]].date()} | test {d[self.test[0]].date()}~{d[self.test[-1]].date()}"
