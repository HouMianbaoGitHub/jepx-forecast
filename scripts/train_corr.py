# -*- coding: utf-8 -*-
"""修正層と下限判定の月次再学習（v2.6）。研究 struct/stack_split_q.py / capfloor.py の --export と同じ学習を，
非公開の特徴量リポジトリ（JEPX_DATA_DIR）に溜めた特徴量で行い，models/corr/ を更新する。

特徴量リポジトリ（HouMianbaoGitHub/jepx-forecast-data，非公開）：
  rows/hist/{corr,floor}.parquet   研究のバックテストから作った初期履歴（2021-12〜2026-12-05，P3 は样本外予測）
  rows/live/{corr,floor}/D.parquet 毎朝の事前予測で forecast.py が保存した対象日 D の特徴量（P3 は事前予測そのもの）
目的変数（約定価格）は JEPX から取り直して付ける。特徴量・ハイパーパラメータは models/corr/*_meta.json のものをそのまま使う。
v2.7 からは基本面特徴つきの models/corr_f/（特徴量 rows/{hist,live}/corr_f）も同じく学習する。下限判定は共通で両方に書く。
python scripts/train_corr.py [--data DIR] [--no-download]"""
import argparse, glob, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, xgboost as xgb
from jepxfc import data as dt
from jepxfc.corr import MDIR_NAME

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.environ.get("JEPX_DATA_DIR", "fdata"))
ap.add_argument("--no-download", action="store_true")
args = ap.parse_args()
if not args.no_download: dt.download_jepx()
dates, AP, _, _ = dt.load_prices(); pos = {d: i for i, d in enumerate(dates)}


def load(kind):
    fs = sorted(glob.glob(os.path.join(args.data, "rows", "hist", f"{kind}.parquet"))) + \
         sorted(glob.glob(os.path.join(args.data, "rows", "live", kind, "*.parquet")))
    X = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    X["d"] = pd.to_datetime(X["d"]); X = X.drop_duplicates(["d", "a", "slot"], keep="last")
    i = X.d.map(pos); ok = i.notna()
    X["y"] = np.nan; X.loc[ok, "y"] = AP[i[ok].astype(int).values, X.a[ok].astype(int).values, X.slot[ok].astype(int).values]
    return X[X.y.notna() & X.tf.notna()].reset_index(drop=True), len(fs)


NJ = os.cpu_count() or 4
t0 = time.time()
NAMES = [n for n in (MDIR_NAME, "corr_f") if os.path.exists(os.path.join(dt.ROOT, "models", n, "corr_meta.json"))
         and glob.glob(os.path.join(args.data, "rows", "*", n + "*"))]
trained = {}
for name in NAMES:
    MD = os.path.join(dt.ROOT, "models", name)
    cm = json.load(open(os.path.join(MD, "corr_meta.json"), encoding="utf-8"))
    X, nf = load(name); feat = cm["feat"]; P = dict(cm["params"], n_jobs=NJ)
    miss = [c for c in feat if c not in X]
    if miss: sys.exit(f"{name}: 特徴量が足りません {miss}")
    tend = X.d.max(); X["res"] = X.y - X.tf
    print(f"修正層 {name}：{nf} ファイル，{len(X):,} 行，{X.d.min().date()}〜{tend.date()}", flush=True)
    models = []
    for m in cm["models"]:
        sel = np.ones(len(X), bool) if m["window"] is None else (X.d > tend - pd.Timedelta(days=m["window"])).values
        r = xgb.XGBRegressor(**P).fit(X.loc[sel, feat], X.loc[sel, "res"])
        pr = r.predict(X.loc[sel, feat][-4320:])
        if not np.isfinite(pr).all(): sys.exit(f"{name}/{m['name']}: 予測に NaN/inf")
        models.append((m["name"], r, int(sel.sum()))); print(f"  {m['name']}: {sel.sum():,} 行  {time.time() - t0:.0f} s", flush=True)
    trained[name] = (MD, cm, models, tend, len(X))
MD0 = os.path.join(dt.ROOT, "models", MDIR_NAME)
fm = json.load(open(os.path.join(MD0, "floor_meta.json"), encoding="utf-8"))
F, nff = load("floor"); ff = fm["feat"]; PF = dict(fm["params"], n_jobs=NJ)
clf = xgb.XGBClassifier(**PF, objective="binary:logistic").fit(F[ff], (F.y <= 0.011).astype(int))
print(f"下限判定：{nff} ファイル，{len(F):,} 行（地板 {(F.y <= 0.011).mean():.1%}）  {time.time() - t0:.0f} s", flush=True)
# すべて学習できてから書き換える（途中で失敗したら旧モデルのまま）
now = time.strftime("%Y-%m-%d %H:%M")
fm.update(train_end=str(F.d.max().date()), n_rows=int(len(F)), trained_at=now)
for name, (MD, cm, models, tend, n_rows) in trained.items():
    for nm, r, n in models: r.save_model(os.path.join(MD, f"corr_{nm}.json"))
    clf.save_model(os.path.join(MD, "floor.json"))
    cm.update(train_end=str(tend.date()), n_rows=int(n_rows), trained_at=now, models=[{**m, "n_rows": n} for m, (_, _, n) in zip(cm["models"], models)])
    json.dump(cm, open(os.path.join(MD, "corr_meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(fm, open(os.path.join(MD, "floor_meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"完了 {name}：学習データ末尾 {tend.date()}", flush=True)
print(f"全体 {time.time() - t0:.0f} s")
