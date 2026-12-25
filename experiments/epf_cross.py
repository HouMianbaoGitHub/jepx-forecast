# -*- coding: utf-8 -*-
"""E55 交叉检验：把我们的方法放到 Lago et al. (2021) 的开放基准（NP/PJM/BE/FR/DE，epftoolbox 数据，Zenodo 4624805）上。
数据：data/epf_bench/{M}.csv（逐时：价格 + 两个事前外生预测）；测试期 = 最后 728 天（与论文一致）。
模型（全部只用 D 日之前已知的价格、D 日事前外生预测、日历）：
  lear  Lago 规格的 LEAR：价格 D−1/D−2/D−3/D−7（96）+ 外生 D/D−1/D−7（144）+ 星期哑变量（7）= 247 特征，
        中位数/MAD 标准化 + asinh，每小时一个 LassoLarsIC(aic)，每天重训；窗口 56/84/1092/1456 天，集成取平均。
        n ≤ p 的短窗口：noise_variance 用该窗口目标方差（sklearn 要求）。
  mlp   DNN 式 MLP（固定超参，不做 hyperopt）：同 LEAR 输入，2 隐层 256/128 ReLU，dropout 0.1，AdamW，早停（最后 120 天验证）。
  tf    我们的日 token Transformer（与 run_xp_tf.py 同结构 d=64/4 头/2 层，LOOK=28，asinh c=1），token = 价格 24 + 外生 2×24 + 日历。
mlp/tf 每 --refit 天用截至当天的全部数据重训（默认 30，与 JEPX 主线一致）；--from 指定 OOS 预测起点（默认测试期起点；
修正层需要更早的 OOS 预测时设为 -1456 等）。
python epf_cross.py --model tf --market NP --seeds 0 1 2 3 4 [--from-days 1456] [--device cuda]
python epf_cross.py --model lear --market NP --window 1456
输出 out_epf/{M}_{model}[_w{W}]_s{seed}.npy：(n 天, 24)，从 OOS 起点到最后一天；out_epf/{...}.json 记录起点。"""
import argparse, json, os, time
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=["lear", "mlp", "tf"]); ap.add_argument("--market", required=True)
ap.add_argument("--seeds", type=int, nargs="+", default=[0]); ap.add_argument("--window", type=int, default=0)
ap.add_argument("--refit", type=int, default=30); ap.add_argument("--from-days", type=int, default=728, help="OOS 预测从最后 N 天开始")
ap.add_argument("--device", default="cuda"); ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--data", default="data/epf_bench"); ap.add_argument("--out", default="out_epf")
args = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, args.out); os.makedirs(OUT, exist_ok=True)
df = pd.read_csv(os.path.join(HERE, args.data, f"{args.market}.csv"), index_col=0, parse_dates=True)
P = df.iloc[:, 0].values.reshape(-1, 24).astype(np.float64)
X1 = df.iloc[:, 1].values.reshape(-1, 24).astype(np.float64); X2 = df.iloc[:, 2].values.reshape(-1, 24).astype(np.float64)
days = pd.DatetimeIndex(df.index[::24]); D = len(days); DOW = np.eye(7)[days.dayofweek]
start = D - args.from_days; TEST0 = D - 728
print(f"{args.market}: {D} 天，OOS {days[start].date()}〜{days[-1].date()}，测试期起点 {days[TEST0].date()}", flush=True)


def lago_X(d):
    return np.concatenate([P[d - 1], P[d - 2], P[d - 3], P[d - 7], X1[d], X1[d - 1], X1[d - 7], X2[d], X2[d - 1], X2[d - 7], DOW[d]])


FIRST = 7
XL = np.zeros((D, 247)); XL[FIRST:] = np.array([lago_X(d) for d in range(FIRST, D)])
tag = f"{args.market}_{args.model}" + (f"_w{args.window}" if args.model == "lear" else "") + (f"_r{args.refit}" if args.model != "lear" else "") + ("_skip" if args.model == "tf" and os.environ.get("EPF_SKIP") else "")


def save(pred, s):
    fn = os.path.join(OUT, f"{tag}_s{s}.npy"); np.save(fn, pred.astype(np.float32))
    y = P[start:]; te = slice(TEST0 - start, None)
    rec = dict(market=args.market, model=args.model, window=args.window, refit=args.refit, seed=s, oos_start=str(days[start].date()),
               test_mae=float(np.abs(y[te] - pred[te]).mean()), sec=round(time.time() - t0))
    json.dump(rec, open(fn.replace(".npy", ".json"), "w")); print(rec, flush=True)


t0 = time.time()
if args.model == "lear":
    from sklearn.linear_model import LassoLarsIC, Lasso
    import warnings; warnings.filterwarnings("ignore")
    W = args.window; pred = np.zeros((D - start, 24))
    for i, d in enumerate(range(start, D)):
        idx = np.arange(max(FIRST, d - W), d)
        Xw = XL[idx]; Yw = P[idx]
        mx = np.median(Xw, 0); sx = np.median(np.abs(Xw - mx), 0) * 1.4826 + 1e-9    # 中位数/MAD → asinh（Lago 的 invariant 变换）
        my = np.median(Yw, 0); sy = np.median(np.abs(Yw - my), 0) * 1.4826 + 1e-9
        Z = np.arcsinh((Xw - mx) / sx); Zy = np.arcsinh((Yw - my) / sy); zd = np.arcsinh((XL[d] - mx) / sx)
        for h in range(24):
            kw = {} if len(idx) > Z.shape[1] + 1 else dict(noise_variance=float(np.var(Zy[:, h])) + 1e-6)
            a = LassoLarsIC(criterion="aic", max_iter=2500, **kw).fit(Z, Zy[:, h]).alpha_
            m = Lasso(alpha=max(a, 1e-6), max_iter=2500).fit(Z, Zy[:, h])
            pred[i, h] = np.sinh(m.predict(zd[None])[0]) * sy[h] + my[h]
        if i % 100 == 0: print(f"day {i}/{D - start} {time.time() - t0:.0f}s", flush=True)
    save(pred, 0); raise SystemExit

import torch, torch.nn as nn
torch.set_num_threads(args.threads)
dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
LOOK, NVAL = 28, 120


class DayTransformer(nn.Module):                       # 与 run_xp_tf.py 相同（单区域：无区域嵌入）
    def __init__(s, nf, d=64, heads=4, layers=2, drop=0.1, nout=24):
        super().__init__()
        s.inp = nn.Linear(nf, d); s.pos = nn.Parameter(torch.randn(1, LOOK + 1, d) * 0.02)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True, norm_first=True), layers, enable_nested_tensor=False)
        s.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, nout))
    def forward(s, x):
        if isinstance(x, tuple): return s.out(s.enc(s.inp(x[0]) + s.pos)[:, -1]) + x[1]
        return s.out(s.enc(s.inp(x) + s.pos)[:, -1])


class MLP(nn.Module):
    def __init__(s, nf):
        super().__init__(); s.f = nn.Sequential(nn.Linear(nf, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 24))
    def forward(s, x): return s.f(x)


def fit_predict(t_end, n_pred, seed):
    """用 t_end 之前的日子训练（最后 NVAL 天早停），预测 t_end..t_end+n_pred-1。"""
    tr_all = np.arange(LOOK if args.model == "tf" else FIRST, t_end); tr, va = tr_all[:-NVAL], tr_all[-NVAL:]
    pm, ps = P[tr].mean(), P[tr].std()
    sc = lambda x: np.arcsinh((x - pm) / ps)
    Yz = torch.tensor(sc(P), dtype=torch.float32, device=dev)
    if args.model == "tf":
        e1m, e1s = X1[tr].mean(), X1[tr].std(); e2m, e2s = X2[tr].mean(), X2[tr].std()
        doy = days.dayofyear.values / 365.25 * 2 * np.pi
        cal = np.concatenate([DOW, np.sin(doy)[:, None], np.cos(doy)[:, None]], 1)
        TOK = np.concatenate([sc(P), (X1 - e1m) / e1s, (X2 - e2m) / e2s, cal, np.zeros((D, 1))], 1)
        FUT = TOK.copy(); FUT[:, :24] = 0; FUT[:, -1] = 1
        TOK = torch.tensor(TOK, dtype=torch.float32, device=dev); FUT = torch.tensor(FUT, dtype=torch.float32, device=dev)
        off = torch.arange(-LOOK, 0, device=dev)
        def batch(dd):
            dd = torch.as_tensor(dd, device=dev); return torch.cat([TOK[dd[:, None] + off[None]], FUT[dd][:, None]], 1)
        net = DayTransformer(TOK.shape[1])
        if os.environ.get("EPF_SKIP"):                 # 变体：输出 = 前一日同时刻价格（标准化后）+ Transformer 修正
            _b = batch
            def batch(dd):
                dd = torch.as_tensor(dd, device=dev); return (_b(dd), Yz[dd - 1])
    else:
        mu, sd = XL[tr].mean(0), XL[tr].std(0) + 1e-9
        XZ = torch.tensor(np.arcsinh((XL - mu) / sd), dtype=torch.float32, device=dev)
        batch = lambda dd: XZ[torch.as_tensor(dd, device=dev)]
        net = MLP(247)
    torch.manual_seed(seed); net = net.to(dev); g = torch.Generator(device="cpu"); g.manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=float(os.environ.get("EPF_LR", 1e-3)), weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    xv, yv = batch(va), Yz[torch.as_tensor(va, device=dev)]
    best, state, bad = 1e9, None, 0
    for ep in range(150):
        net.train(); perm = tr[torch.randperm(len(tr), generator=g).numpy()]
        for i in range(0, len(perm), 64):
            j = perm[i:i + 64]; opt.zero_grad()
            l = (net(batch(j)) - Yz[torch.as_tensor(j, device=dev)]).abs().mean(); l.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        net.eval()
        with torch.no_grad(): v = float((torch.sinh(net(xv)) - torch.sinh(yv)).abs().mean()) * ps
        sched.step(v)
        if v < best - 1e-5: best, bad, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 15: break
    if os.environ.get("EPF_V"): print(f"  fit t_end={days[t_end].date()} ep={ep} best_val={best:.3f}", flush=True)
    net.load_state_dict(state); net.eval()
    with torch.no_grad(): o = net(batch(np.arange(t_end, t_end + n_pred))).cpu().numpy()
    return np.sinh(o) * ps + pm


for s in args.seeds:
    if os.path.exists(os.path.join(OUT, f"{tag}_s{s}.npy")): continue
    t0 = time.time(); parts = []
    for t in range(start, D, args.refit):
        parts.append(fit_predict(t, min(args.refit, D - t), s))
    save(np.concatenate(parts), s)
