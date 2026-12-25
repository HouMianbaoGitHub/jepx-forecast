# -*- coding: utf-8 -*-
"""E91：差异更大的专家 + 事前可得的"判断者"（用户问：让其他模型来判断用哪个专家）。bigmem。
专家：full（修正层 bias+floor）、tf（P3 3 种子平均）、lear（LEAR 区域别）；2026 年另加 dnn（Lago 式，月重训）。
上限：每时段选最好（oracle_slot）、每天每区选最好（oracle_day）。
判断者（全部只用到目标日前一天为止的实绩，事前可实现）：
  best_k   ：过去 k 天该区 MAE 最小的专家
  invmae_k ：按过去 k 天该区（×3 小时块）MAE 的倒数加权
  ewa_eta  ：指数加权（Hedge），按过去 28 天该区×3 小时块的平均绝对误差，w ∝ exp(−η·MAE)
python e91_combo.py"""
import numpy as np
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
from dm_hac import dm_from_diff
TAG = "yt1x5_dsensq_wa_p3"
def experts(fe, dnn=False):
    E = {"full": ld_final_from_split(TAG)(fe), "tf": np.mean([np.load(f"out_p3/{fe}_base_yt1x5_r30_s{s}.npy") for s in range(3)], 0),
         "lear": ld_lear("base")(fe)}
    if dnn: E["dnn"] = np.load(f"out_bench/{fe}_dnn_r30.npy")
    return E
def run(FS, dnn=False):
    Ys, Ex = [], {}
    for fe in FS:
        e = experts(fe, dnn); Ys.append(B.AP[span(fe)])
        for k, v in e.items(): Ex.setdefault(k, []).append(v)
    Y = np.concatenate(Ys); Ex = {k: np.concatenate(v) for k, v in Ex.items()}; K = list(Ex); S = np.stack([Ex[k] for k in K])   # (K, D, 9, 48)
    AE = np.abs(S - Y[None]); D = len(Y)
    R = AE[K.index("full")]
    out = {k: Ex[k] for k in K}
    out["oracle_slot"] = np.take_along_axis(S, AE.argmin(0)[None], 0)[0]
    dayae = AE.mean(3)                                                   # (K, D, 9)
    out["oracle_day"] = np.take_along_axis(S, np.broadcast_to(dayae.argmin(0)[None, :, :, None], (1, D, 9, 48)), 0)[0]
    out["mean_all"] = S.mean(0)
    blk = AE.reshape(len(K), D, 9, 8, 6).mean(4)                        # 3 小时块
    for kk in (7, 28):
        cs = np.concatenate([np.zeros((len(K), 1, 9)), np.cumsum(dayae, 1)], 1)
        past = (cs[:, 1:-0 or None] if False else None)
        pm = np.full((len(K), D, 9), np.nan)
        for d in range(1, D): pm[:, d] = dayae[:, max(0, d - kk):d].mean(1)    # 只用 d 之前（目标日前一天及更早）
        pm[:, 0] = 1.0
        out[f"best_{kk}"] = np.take_along_axis(S, np.broadcast_to(np.nanargmin(pm, 0)[None, :, :, None], (1, D, 9, 48)), 0)[0]
        pb = np.full((len(K), D, 9, 8), 1.0)
        for d in range(1, D): pb[:, d] = blk[:, max(0, d - kk):d].mean(1)
        w = 1 / np.maximum(pb, 1e-3); w /= w.sum(0, keepdims=True); w = np.repeat(w, 6, 3)
        out[f"invmae_{kk}"] = (w * S).sum(0)
    pb = np.full((len(K), D, 9, 8), 1.0)
    for d in range(1, D): pb[:, d] = blk[:, max(0, d - 28):d].mean(1)
    for eta in (1, 3, 10):
        w = np.exp(-eta * (pb - pb.min(0, keepdims=True))); w /= w.sum(0, keepdims=True); w = np.repeat(w, 6, 3)
        out[f"ewa_{eta}"] = (w * S).sum(0)
    for k, P in out.items():
        E = np.abs(P - Y); d = (E - R).reshape(D, -1).mean(1)
        print(f"  {k:12s} MAE {E.mean():.4f}  vs full {(E.mean() / R.mean() - 1) * 100:+.2f}%" + (f"  p={dm_from_diff(d, 7)[1]:.3g}" if k != "full" else ""))
print("== 4 年（2023–26），专家 full / tf / lear"); run(FOLDS)
print("== 2026 年，专家 full / tf / lear / dnn"); run(["2026-12-05"], dnn=True)
