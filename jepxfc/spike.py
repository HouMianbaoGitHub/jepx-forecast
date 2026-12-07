# -*- coding: utf-8 -*-
"""高価格アラート：翌日の各エリア・各コマで価格が閾値（30 円/kWh）以上になる確率。
特徴量は本番パイプラインで毎朝必ず得られるものだけ（研究用コードもこの関数を使う → 研究と本番で同一）：
  Transformer の予測（当該コマ・当日エリア平均/最大・全国）、前日/前週同時刻の価格、直近 7/28 日の平均、
  直近 7 日に閾値を超えた頻度、カレンダー。
モデル：XGBoost 二値分類（research/xp/spike_site.py で学習 → models/spike_xgb.json と spike_meta.json）。"""
import json, os
import numpy as np

THR = 30.0
NAMES = ["area", "slot", "tf", "tf_dmean", "tf_dmax", "tf_rel", "tf_nat", "tf_natmax", "l1", "l7", "l1_max", "l1_mean",
         "m7", "m28", "h7", "h7s", "h1", "dow", "hol", "obon", "nye", "month", "off"]


def features(AP, CAL, months, tf, d):
    """AP: (日, 9, 48) 価格（d 日より前のみ使用）、CAL: (日, 12) カレンダー、months: (日,) 月、tf: (9, 48) d 日の予測。
    返り値 (9*48, len(NAMES))：行の順序はエリア→コマ。"""
    NA, S = tf.shape
    a = np.repeat(np.arange(NA), S); s = np.tile(np.arange(S), NA)
    H7, H28 = AP[d - 7:d], AP[d - 28:d]
    dmean = tf.mean(1, keepdims=True); dmax = tf.max(1, keepdims=True)
    full = lambda x: np.broadcast_to(x, (NA, S)).ravel()
    dow = int(np.argmax(CAL[d, :7])); hol, obon, nye = CAL[d, 7], CAL[d, 8], CAL[d, 9]
    off = float(dow >= 5 or hol or obon or nye)
    cols = [a, s, tf.ravel(), full(dmean), full(dmax), (tf / np.maximum(dmean, 1.0)).ravel(),
            full(tf.mean(0, keepdims=True)), full(tf.max(0, keepdims=True)),
            AP[d - 1].ravel(), AP[d - 7].ravel(), full(AP[d - 1].max(1, keepdims=True)), full(AP[d - 1].mean(1, keepdims=True)),
            full(H7.mean((0, 2))[:, None]), full(H28.mean((0, 2))[:, None]),
            full((H7 >= THR).mean((0, 2))[:, None]), (H7 >= THR).mean(0).ravel(), full((AP[d - 1] >= THR).mean(1, keepdims=True)),
            np.full(NA * S, dow), np.full(NA * S, hol), np.full(NA * S, obon), np.full(NA * S, nye),
            np.full(NA * S, months[d]), np.full(NA * S, off)]
    return np.column_stack(cols).astype(np.float32)


def load(models_dir):
    """学習済みモデルを読む。無ければ None（予測は通常どおり発行し、アラートだけ省略）。"""
    p = os.path.join(models_dir, "spike_xgb.json")
    if not os.path.exists(p): return None, None
    import xgboost as xgb
    m = xgb.XGBClassifier(); m.load_model(p)
    # 自己検証：XGBoost のバージョン違いでモデルが黙って誤読されることがある（3.0 で 3.4 のモデルを読むと確率がずれた）。
    # 学習時に保存した特徴量と確率を再現できなければアラートを出さない。
    c = os.path.join(models_dir, "spike_check.npz")
    if os.path.exists(c):
        z = np.load(c)
        err = float(np.abs(m.predict_proba(z["X"])[:, 1] - z["p"]).max())
        if err > 1e-3:
            raise RuntimeError(f"高価格モデルの自己検証に失敗（最大差 {err:.3f}，xgboost {xgb.__version__} / 学習時 {z['xgb']}）")
    return m, json.load(open(os.path.join(models_dir, "spike_meta.json"), encoding="utf-8"))


def predict(model, X):
    return model.predict_proba(X)[:, 1]
