# -*- coding: utf-8 -*-
"""Open-Meteo の取得（予備ホスト切り替え）と気象スナップショット。

背景（2026-12-16, 17）：api.open-meteo.com は IP ごとの回数制限があり、GitHub の実行機は IP を他の利用者と共有するため、
こちらの利用が 1 日数十回でも 429 になる。同じホストに再試行しても直らず、翌日予測が発行できなかった。
  1) 予報は 3 つのホストが同じ値を返す（2026-12-17 に全時刻で一致を確認）。429・タイムアウトなら次のホストへ移る。
  2) それでも取れなければ、最後に取得できた予報（cache/ のスナップショット、SNAP_MAX_H 時間以内）で発行する。"""
import json, os, pickle, time, urllib.error, urllib.parse, urllib.request
import pandas as pd

FC_HOSTS = ["https://api.open-meteo.com/v1/forecast", "https://previous-runs-api.open-meteo.com/v1/forecast",
            "https://historical-forecast-api.open-meteo.com/v1/forecast"]
DAY1_HOSTS = [FC_HOSTS[1], FC_HOSTS[0], FC_HOSTS[2]]      # 24 時間前予報（_previous_day1）は従来どおり previous-runs を先に使う
ERA5_HOSTS = ["https://archive-api.open-meteo.com/v1/archive"]
WAITS = [10, 30, 65]            # 全ホストが失敗した後の待ち時間（秒）。65 秒 = 毎分の制限が戻るまで
SNAP_MAX_H = 30
UA = {"User-Agent": "Mozilla/5.0 (research price-forecast bot)"}


def _holes(res): return sum(x is None for r in res for k, v in r["hourly"].items() if k != "time" for x in v)


def get_json(hosts, q, timeout=60, waits=None, full=False):
    """full=True：欠損（null）のある応答は失敗とみなして次のホストへ。全ホストに欠損があれば最も欠損の少ない応答を返す。
    hosts を順に試す。成功したホストを先頭に移し、以後の取得でも使う。400 はリクエストの誤りなので再試行しない。"""
    if waits is None: waits = [15, 60] if hosts is ERA5_HOSTS else WAITS      # ERA5 は予報 API の解析値で代用できるので短め
    qs = urllib.parse.urlencode(q); err = None; best = None
    for k in range(len(waits) + 1):
        for h in list(hosts):
            try:
                with urllib.request.urlopen(urllib.request.Request(h + "?" + qs, headers=UA), timeout=timeout) as r:
                    res = json.loads(r.read())
                res = res if isinstance(res, list) else [res]
                n = _holes(res) if full else 0
                if n:
                    print(f"  気象 {h.split('/')[2]}: 欠損 {n} 個 → 次のホスト", flush=True)
                    if best is None or n < best[0]: best = (n, res)
                    continue
                if hosts[0] != h: hosts.remove(h); hosts.insert(0, h)
                return res
            except urllib.error.HTTPError as e:
                err = e; body = e.read()[:200].decode("utf-8", "replace")
                print(f"  気象 {h.split('/')[2]}: HTTP {e.code} {body}", flush=True)
                if e.code == 400: raise
            except Exception as e:
                err = e; print(f"  気象 {h.split('/')[2]}: {e}", flush=True)
        if best: print(f"  気象：全ホストに欠損があるため、欠損 {best[0]} 個の応答を使います", flush=True); return best[1]
        if k < len(waits): time.sleep(waits[k])
    raise err


def _snap(cache, name): return os.path.join(cache, f"wsnap_{name}.pkl")


def save_snapshot(cache, name, df):
    os.makedirs(cache, exist_ok=True)
    with open(_snap(cache, name), "wb") as f: pickle.dump({"at": time.time(), "df": df}, f)


def snapshot_age_h(cache, name):
    try:
        with open(_snap(cache, name), "rb") as f: return (time.time() - pickle.load(f)["at"]) / 3600
    except Exception: return float("inf")


def with_snapshot(cache, name, fetch, need_until):
    """fetch() を試し、失敗したらスナップショットを返す。古すぎる・対象日を含まない場合は元の例外を投げる。-> (df, 使った時間差 h or 0)"""
    try:
        df = fetch(); save_snapshot(cache, name, df); return df, 0.0
    except Exception as e:
        age = snapshot_age_h(cache, name)
        if age > SNAP_MAX_H: raise
        with open(_snap(cache, name), "rb") as f: df = pickle.load(f)["df"]
        if df.dropna().index.max() < pd.Timestamp(need_until) + pd.Timedelta(hours=23): raise
        print(f"警告：最新の予報を取得できません（{e}）。{age:.1f} 時間前のスナップショットで代用します。", flush=True)
        return df, age
