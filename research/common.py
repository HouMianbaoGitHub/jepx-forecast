"""共用：读入 JEPX 价格、日历、天气；定义训练/验证/测试划分与特征。
天气：训练/验证及历史窗口用 ERA5 实况；测试期目标日用“提前 1 天发布的预报”(fc)，或实况(oracle) 作对照。"""
import os, glob
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results_v2"); os.makedirs(RES, exist_ok=True)
AREAS = ["Hokkaido", "Tohoku", "Tokyo", "Chubu", "Hokuriku", "Kansai", "Chugoku", "Shikoku", "Kyushu"]
NA, S = 9, 48
N_TEST, N_VAL, LOOK = 365, 120, 28
WVARS = ["temperature_2m", "shortwave_radiation", "wind_speed_100m"]

# ---------- 价格 ----------
raw = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, "jepx", "spot_summary_*.csv")))])
raw.columns = ["date", "slot", "sell_bid", "buy_bid", "volume", "sys"] + AREAS + list(raw.columns[15:])
raw["date"] = pd.to_datetime(raw["date"])
raw = raw.sort_values(["date", "slot"]).drop_duplicates(["date", "slot"])
raw["Hokkaido"] = raw["Hokkaido"].fillna(raw["Tohoku"])      # 2018-09 北海道全域停电期间无价格
assert (raw.groupby("date").size() == S).all()
dates = pd.DatetimeIndex(raw["date"].unique()); D = len(dates)
AP = raw[AREAS].values.reshape(D, S, NA).transpose(0, 2, 1).astype(np.float64)
SP = raw["sys"].values.reshape(D, S)
V = raw["volume"].values.reshape(D, S) / 1e6

# ---------- 日历 ----------
hol = set(pd.to_datetime(pd.read_csv(os.path.join(HERE, "jepx", "holidays.csv")).iloc[:, 0], format="%Y/%m/%d"))
dow = dates.dayofweek.values
doy = 2 * np.pi * dates.dayofyear.values / 365.25
CAL = np.column_stack([np.eye(7)[dow], [d in hol for d in dates],
                       ((dates.month == 8) & (dates.day >= 13) & (dates.day <= 16)),
                       (((dates.month == 12) & (dates.day >= 29)) | ((dates.month == 1) & (dates.day <= 3))),
                       np.sin(doy), np.cos(doy)]).astype(float)

# ---------- 天气 → (天, 区域, 变量, 24h)，并标准化 ----------
def read_w(kind):
    df = pd.read_csv(os.path.join(HERE, "weather", f"{kind}.csv"), index_col=0, parse_dates=True)
    df.columns = pd.MultiIndex.from_tuples([tuple(c.split("|")) for c in df.columns]); return df

def to_daily(df):
    out = np.full((D, NA, 3, 24), np.nan)
    df = df[(df.index >= dates[0]) & (df.index < dates[-1] + pd.Timedelta(days=1))]
    di = (df.index.normalize() - dates[0]).days.values; hi = df.index.hour.values
    for k, v in enumerate(WVARS):
        for a, ar in enumerate(AREAS): out[di, a, k, hi] = df[(v, ar)].values
    return out
W_ERA = to_daily(read_w("era5"))
W_FC = to_daily(read_w("fc_day1"))

# ---------- 划分：测试期截止于 ERA5 最后完整的一天 ----------
last = int(np.where(~np.isnan(W_ERA).any(axis=(1, 2, 3)))[0].max())
test_days = np.arange(last - N_TEST + 1, last + 1)
trv_days = np.arange(LOOK, test_days[0])
tr_days, va_days = trv_days[:-N_VAL], trv_days[-N_VAL:]
assert not np.isnan(W_FC[test_days]).any(), "测试期缺少天气预报"
assert not np.isnan(W_ERA[:last + 1]).any()

# 标准化参数（只用训练期）
wm = W_ERA[tr_days].mean(axis=(0, 1, 3)); ws = W_ERA[tr_days].std(axis=(0, 1, 3))
def wnorm(W): return (W - wm[None, None, :, None]) / ws[None, None, :, None]
WN_ERA, WN_FC = wnorm(W_ERA), wnorm(W_FC)

def target_weather(source):
    """返回 (天, 区域, 3, 24) 的“目标日天气”：测试期按 source 选预报或实况，其余用实况。"""
    W = WN_ERA.copy()
    if source == "fc": W[test_days] = WN_FC[test_days]
    return W

def info():
    return (f"数据 {dates[0].date()}~{dates[-1].date()}；训练 {dates[tr_days[0]].date()}~{dates[tr_days[-1]].date()}，"
            f"验证 {dates[va_days[0]].date()}~{dates[va_days[-1]].date()}，测试 {dates[test_days[0]].date()}~{dates[test_days[-1]].date()}")
