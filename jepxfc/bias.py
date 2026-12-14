# -*- coding: utf-8 -*-
"""P3 の滚動バイアス補正（研究 research/xp/mk_final.py の bias() と同じ定義）。

  補正量 = 0.5 × median(直近 7 日の「約定価格 − 補正前 P3」, 日と 30 分コマについて) をエリア × 3 時間帯ごとに計算し、
  対象日の補正前 P3 に足す。直近 7 日の約定価格は予測時点（前日朝）に公表済み。

補正前 P3 は docs/data/p3_raw.json に日ごとに保存する（{date: {"raw": {area: [48]}, "corr": {area: [48]}, "src": "live" | "backfill"}}）。
v2.6 で修正層（jepxfc/corr.py）を入れた後は，研究と同じく修正層の出力 "corr" に対してバイアス補正をかける。
live = 毎朝の事前予測。backfill = 導入時などに履歴が無い日を、その日の前日までのデータで後から計算したもの
（その日の気象は予報ではなく解析値なので、事前予測より少し良く当たる。補正量の推定にだけ使う）。"""
import json, os
import numpy as np

LAM, NDAY, MINDAY = 0.5, 7, 5          # 研究と同じ λ・日数；有効日が MINDAY 未満なら補正しない
BLOCK = 6                              # 3 時間 = 6 コマ


def correction(raw, act):
    """raw, act: (n, NA, 48)。→ 補正量 (NA, 48)。"""
    E = (np.asarray(act) - np.asarray(raw)).reshape(len(raw), raw[0].shape[0], 48 // BLOCK, BLOCK)
    return LAM * np.repeat(np.median(E, axis=(0, 3)), BLOCK, -1)


def load(path):
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}


def save(path, store, areas, keep=60):
    """直近 keep 日だけ残す。"""
    ks = sorted(store)[-keep:]
    json.dump({k: store[k] for k in ks}, open(path, "w", encoding="utf-8"), separators=(",", ":"))


def to_arr(entry, areas, key="raw"):
    """key = "raw"（補正前 P3）または "corr"（修正層の後，v2.6）。"""
    return np.array([entry[key][a] for a in areas], dtype=float)


def to_dict(p, areas):
    return {a: [round(float(x), 3) for x in p[i]] for i, a in enumerate(areas)}
