# -*- coding: utf-8 -*-
"""E59 论文规格 DNN（Lago et al. 2021）搬到 JEPX：每区一个两隐层 MLP，Optuna(TPE) 选超参与输入组，前 4 组集成，每天重训。
输入组（Lago 的结构，JEPX 版）：价格 D−1（必选）、D−2、D−3、D−7（本区 48×各）、系统价 D−1、
  外生 = 天气（本区 3 变量×24 + 全国日射 24；与 LEAR 相同的目标日预报 WT）D（必选）、D−1、D−7、星期哑变量。
超参：两层神经元数、激活、dropout、BatchNorm、第一层 L1、学习率、初始化、X/Y 标准化方式、训练窗口（2 年 / 4 年 / 全部）、各输入组开关。
超参搜索只用 2022 测试年之前：训练至 2021-12-05（最后 120 天早停），在 2021-12-06〜2022-12-05 上评价 MAE。
python jepx_dnn.py hpo --area 0 --trials 100            → out_dnn/hpo_a0.db
python jepx_dnn.py run --area 0 --fold 2023-12-05 --member 0 [--recal 1]  → out_dnn/{fold}_m{member}_a{area}.npy (365×48)"""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn
from xpdata import Base, Fold, S

ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["hpo", "run"]); ap.add_argument("--area", type=int, required=True)
ap.add_argument("--trials", type=int, default=100); ap.add_argument("--fold"); ap.add_argument("--member", type=int, default=0)
ap.add_argument("--recal", type=int, default=1); ap.add_argument("--out", default="out_dnn")
ap.add_argument("--params", default="", help="不用 optuna：从 dnn_export_params.py 导出的 JSON 读取前 4 组超参（AOBA 用）")
args = ap.parse_args(); torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, args.out); os.makedirs(OUT, exist_ok=True)
B = Base(); a = args.area; D = B.D; dates = np.asarray(B.dates)
WX = np.concatenate([B.WT[:, a].reshape(D, -1), B.WT[:, :, 1].mean(1)], 1)          # (D, 96) 目标日可得天气
DOW = np.eye(7)[B.dow] if hasattr(B, "dow") else B.CAL[:, :7]
G = {"p2": lambda d: B.AP[d - 2, a], "p3": lambda d: B.AP[d - 3, a], "p7": lambda d: B.AP[d - 7, a], "sp": lambda d: B.SP[d - 1],
     "x1": lambda d: WX[d - 1], "x7": lambda d: WX[d - 7], "dow": lambda d: DOW[d]}
FIRST = 8
RAW = {"p1": np.zeros((D, S)), "x0": np.zeros((D, 96))} | {k: np.zeros((D, len(f(FIRST)))) for k, f in G.items()}
for d in range(FIRST, D):
    RAW["p1"][d] = B.AP[d - 1, a]; RAW["x0"][d] = WX[d]
    for k, f in G.items(): RAW[k][d] = f(d)
for k in RAW: RAW[k] = np.nan_to_num(RAW[k])
Y = B.AP[:, a]


def scaler(kind, X):
    if kind == "std": m, s = X.mean(0), X.std(0) + 1e-6; return lambda Z: (Z - m) / s, lambda Z: Z * s + m
    m = np.median(X, 0); s = np.median(np.abs(X - m), 0) * 1.4826 + 1e-6
    if kind == "median": return lambda Z: (Z - m) / s, lambda Z: Z * s + m
    return lambda Z: np.arcsinh((Z - m) / s), lambda Z: np.sinh(Z) * s + m          # invariant（asinh）


ACT = {"relu": nn.ReLU, "softplus": nn.Softplus, "tanh": nn.Tanh, "selu": nn.SELU, "lrelu": nn.LeakyReLU}


def fit_predict(hp, t_end, n_pred, seed=0):
    """用 t_end 之前训练（窗口 hp['win'] 天；最后 120 天早停），预测 t_end..t_end+n_pred-1。"""
    st = max(FIRST, t_end - hp["win"]) if hp["win"] else FIRST
    idx = np.arange(st, t_end); tr, va = idx[:-120], idx[-120:]
    keys = ["p1", "x0"] + [k for k in G if hp[f"use_{k}"]]
    X = np.concatenate([RAW[k] for k in keys], 1)
    fx, _ = scaler(hp["sx"], X[tr]); fy, iy = scaler(hp["sy"], Y[tr])
    Xt = torch.tensor(fx(X), dtype=torch.float32); Yt = torch.tensor(fy(Y), dtype=torch.float32)
    torch.manual_seed(seed); A = ACT[hp["act"]]
    layers = [nn.Linear(X.shape[1], hp["n1"])] + ([nn.BatchNorm1d(hp["n1"])] if hp["bn"] else []) + [A(), nn.Dropout(hp["drop"]),
              nn.Linear(hp["n1"], hp["n2"])] + ([nn.BatchNorm1d(hp["n2"])] if hp["bn"] else []) + [A(), nn.Dropout(hp["drop"]), nn.Linear(hp["n2"], S)]
    net = nn.Sequential(*layers)
    for m in net:
        if isinstance(m, nn.Linear): (nn.init.xavier_uniform_ if hp["init"] == "glorot" else nn.init.kaiming_uniform_)(m.weight)
    opt = torch.optim.Adam(net.parameters(), lr=hp["lr"]); W1 = net[0].weight
    best, state, bad = 1e9, None, 0; g = np.random.default_rng(seed)
    for ep in range(300):
        net.train(); perm = g.permutation(tr)
        for i in range(0, len(perm), 64):
            j = perm[i:i + 64]
            if len(j) < 2: continue
            opt.zero_grad(); l = (net(Xt[j]) - Yt[j]).abs().mean() + hp["l1"] * W1.abs().mean(); l.backward(); opt.step()
        net.eval()
        with torch.no_grad(): v = float(np.abs(iy(net(Xt[va]).numpy()) - Y[va]).mean())
        if v < best - 1e-4: best, bad, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 20: break
    net.load_state_dict(state); net.eval()
    with torch.no_grad(): return iy(net(Xt[t_end:t_end + n_pred]).numpy()), best


def suggest(tr):
    hp = dict(n1=tr.suggest_int("n1", 64, 512, log=True), n2=tr.suggest_int("n2", 32, 256, log=True), act=tr.suggest_categorical("act", list(ACT)),
              drop=tr.suggest_float("drop", 0.0, 0.5), bn=tr.suggest_categorical("bn", [False, True]), l1=tr.suggest_float("l1", 1e-6, 1e-1, log=True),
              lr=tr.suggest_float("lr", 1e-4, 1e-2, log=True), init=tr.suggest_categorical("init", ["glorot", "he"]),
              sx=tr.suggest_categorical("sx", ["std", "median", "invariant"]), sy=tr.suggest_categorical("sy", ["std", "median", "invariant"]),
              win=tr.suggest_categorical("win", [728, 1456, 0]))
    for k in G: hp[f"use_{k}"] = tr.suggest_categorical(f"use_{k}", [False, True])
    return hp


V0 = int(np.searchsorted(dates, np.datetime64("2021-12-06"))); V1 = int(np.searchsorted(dates, np.datetime64("2022-12-06")))
if args.mode == "hpo":
    import optuna
    st = optuna.create_study(study_name=f"a{a}", storage=f"sqlite:///{os.path.join(OUT, f'hpo_a{a}.db')}", direction="minimize", load_if_exists=True,
                             sampler=optuna.samplers.TPESampler(seed=a, multivariate=True))
    def obj(tr):
        hp = suggest(tr); t = time.time(); p, _ = fit_predict(hp, V0, V1 - V0); m = float(np.abs(p - Y[V0:V1]).mean())
        print(json.dumps({"n": tr.number, "mae": round(m, 4), "sec": round(time.time() - t)}), flush=True); return m
    st.optimize(obj, n_trials=args.trials)
else:
    if args.params:                                       # 与 optuna.trial.FixedTrial 等价的最小实现
        rec = json.load(open(args.params))[str(a)][args.member]
        class _Fixed:
            def __init__(s, p): s.p = p
            def suggest_int(s, n, *x, **k): return s.p[n]
            suggest_float = suggest_categorical = suggest_int
        tr = type("T", (), dict(number=rec["number"], value=rec["value"]))(); hp = suggest(_Fixed(rec["params"]))
    else:
        import optuna
        st = optuna.load_study(study_name=f"a{a}", storage=f"sqlite:///{os.path.join(OUT, f'hpo_a{a}.db')}")
        tr = sorted([t for t in st.trials if t.value is not None], key=lambda t: t.value)[args.member]
        hp = suggest(optuna.trial.FixedTrial(tr.params))
    Fd = Fold(B, args.fold); fn = os.path.join(OUT, f"{args.fold}_m{args.member}_a{a}.npy")
    if os.path.exists(fn): raise SystemExit("exists")
    t0 = time.time(); parts = []
    for i in range(0, len(Fd.test), args.recal):
        parts.append(fit_predict(hp, Fd.test[i], min(args.recal, len(Fd.test) - i), seed=args.member)[0])
        if i % 30 == 0: print(f"day {i} {time.time() - t0:.0f}s", flush=True)
    p = np.concatenate(parts); np.save(fn, p.astype(np.float32))
    print(json.dumps({"fold": args.fold, "area": a, "member": args.member, "trial": tr.number, "val": tr.value,
                      "test_mae": float(np.abs(p - B.AP[Fd.test, a]).mean()), "sec": round(time.time() - t0)}), flush=True)
