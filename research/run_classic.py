"""Naive / LEAR / XGBoost。用法：python run_classic.py price|weather [n_threads]
weather 设定下，测试期分别用“提前 1 天预报”(fc，主结果) 和“实况”(oracle) 各预测一次。"""
import sys, time, numpy as np, os
import xgboost as xgb
from sklearn.linear_model import LassoLarsIC
from common import *

CFG = sys.argv[1]; NT = int(sys.argv[2]) if len(sys.argv) > 2 else 4
USE_W = CFG == "weather"
SOURCES = ["fc", "oracle"] if USE_W else ["none"]
print(info(), "| 设定:", CFG, flush=True)
save = lambda name, p: np.save(os.path.join(RES, f"{name}.npy"), p)

if CFG == "price":
    save("Naive", np.array([AP[d - 7] if dow[d] in (0, 5, 6) else AP[d - 1] for d in test_days]))

def wfeat(Wt, a, d):          # 目标日天气：本区域 3×24 + 全国平均日射量 24
    return np.concatenate([Wt[d, a].ravel(), Wt[d, :, 1].mean(0)])

# ---------- LEAR ----------
t0 = time.time()
def lear_X(a, days, Wt):
    rows = []
    for d in days:
        f = [AP[d-1, a], AP[d-2, a], AP[d-3, a], AP[d-7, a], SP[d-1], V[d-1], CAL[d]]
        if USE_W: f.append(wfeat(Wt, a, d))
        rows.append(np.concatenate(f))
    return np.array(rows)
out = {s: np.zeros((N_TEST, NA, S)) for s in SOURCES}
Wtr = WN_ERA
for a in range(NA):
    Xtr = lear_X(a, trv_days, Wtr); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Ytr = AP[trv_days, a]; ym, ys = Ytr.mean(), Ytr.std()
    Ztr, Zy = np.arcsinh((Xtr - mu) / sd), np.arcsinh((Ytr - ym) / ys)
    Zte = {s: np.arcsinh((lear_X(a, test_days, target_weather("fc" if s == "fc" else "oracle")) - mu) / sd) for s in SOURCES}
    for s_ in range(S):
        m = LassoLarsIC(criterion="bic", max_iter=1000).fit(Ztr, Zy[:, s_])
        for src in SOURCES: out[src][:, a, s_] = np.sinh(m.predict(Zte[src])) * ys + ym
    print(f"  LEAR {AREAS[a]} ({time.time()-t0:.0f}s)", flush=True)
for src in SOURCES: save(f"LEAR_{CFG}" + (f"_{src}" if USE_W else ""), out[src])

# ---------- XGBoost ----------
t0 = time.time()
def xgb_X(a, days, Wt):
    rows = []
    for d in days:
        p1 = AP[d-1, a]
        daily = [p1.mean(), p1.max(), p1.min(), p1.std(), AP[d-7, a].mean(), V[d-1].mean()]
        if USE_W:
            daily += [Wt[d, a, 0].mean(), Wt[d, a, 1].mean(), Wt[d, a, 2].mean(), Wt[d, :, 1].mean()]
        for s in range(S):
            r = [AP[d-1, a, s], AP[d-2, a, s], AP[d-3, a, s], AP[d-7, a, s],
                 AP[d-1, a, (s-1) % S], AP[d-1, a, (s+1) % S], SP[d-1, s], V[d-1, s],
                 *AP[d-1, :, s], *daily, s, np.sin(2*np.pi*s/S), np.cos(2*np.pi*s/S), *CAL[d]]
            if USE_W:
                h = s // 2
                r += [*Wt[d, a, :, h], Wt[d, :, 1, h].mean(), Wt[d, :, 2, h].mean()]
            rows.append(r)
    return np.array(rows)
out = {s: np.zeros((N_TEST, NA, S)) for s in SOURCES}
for a in range(NA):
    m = xgb.XGBRegressor(n_estimators=4000, learning_rate=0.03, max_depth=8, min_child_weight=5,
                         subsample=0.8, colsample_bytree=0.7, tree_method="hist", n_jobs=NT,
                         objective="reg:absoluteerror", early_stopping_rounds=200, random_state=0)
    m.fit(xgb_X(a, tr_days, WN_ERA), AP[tr_days, a].ravel(),
          eval_set=[(xgb_X(a, va_days, WN_ERA), AP[va_days, a].ravel())], verbose=False)
    for src in SOURCES:
        out[src][:, a] = m.predict(xgb_X(a, test_days, target_weather("fc" if src == "fc" else "oracle"))).reshape(N_TEST, S)
    print(f"  XGBoost {AREAS[a]} trees={m.best_iteration} ({time.time()-t0:.0f}s)", flush=True)
for src in SOURCES: save(f"XGBoost_{CFG}" + (f"_{src}" if USE_W else ""), out[src])
print("DONE classic", CFG, flush=True)
