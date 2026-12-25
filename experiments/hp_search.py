# -*- coding: utf-8 -*-
"""Transformer 超参数搜索（Optuna，TPE）。只用 2023・2024 测试年（fold 2023-12-05, 2024-12-05）挑参数；
2025・2026 年留作最终确认，不参与选择。cfg = base（价格+天气+日历），不重训。
多个进程可共享同一个 SQLite study 并行跑（GPU 上模型很小）。
python hp_search.py --study tf1 --trials 30 [--seeds 0 1]
python hp_search.py --confirm '<json params>' --folds 2025-12-05 2026-12-05 --seeds 0 1 2   # 最终确认"""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn
from xpdata import Base, Fold, NA, S

ap = argparse.ArgumentParser()
ap.add_argument("--study", default="tf1"); ap.add_argument("--trials", type=int, default=30)
ap.add_argument("--folds", nargs="+", default=["2023-12-05", "2024-12-05"]); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
ap.add_argument("--confirm", default=None); ap.add_argument("--max-ep", type=int, default=120)
args = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.set_num_threads(4)
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out_hp"); os.makedirs(OUT, exist_ok=True)
B = Base(); MAXL = 56
FOLDS = {f: Fold(B, f) for f in set(args.folds)}


def build(Fd):
    D = B.D; sc = lambda x: np.arcsinh((x - Fd.pm) / Fd.ps)
    parts = [sc(B.AP), np.repeat(sc(B.SP)[:, None], NA, 1), np.repeat(((B.V - Fd.vm) / Fd.vs)[:, None], NA, 1),
             Fd.WN.reshape(D, NA, 72), np.repeat(Fd.WN[:, :, 1].mean(1)[:, None], NA, 1),
             np.zeros((D, NA, 1)), np.repeat(B.CAL[:, None], NA, 1)]
    TOK = torch.from_numpy(np.concatenate(parts, -1).astype(np.float32))
    FUT = TOK.clone(); FUT[:, :, :3 * S] = 0; FUT[:, :, -13] = 1          # 目标日：价格未知，flag=1
    FUT[:, :, 3 * S:3 * S + 72] = torch.from_numpy(Fd.WTN.reshape(D, NA, 72).astype(np.float32))
    FUT[:, :, 3 * S + 72:3 * S + 96] = torch.from_numpy(np.repeat(Fd.WTN[:, :, 1].mean(1)[:, None], NA, 1).astype(np.float32))
    return TOK.to(dev), FUT.to(dev)


class Net(nn.Module):
    def __init__(s, nf, L, d, heads, layers, ff, drop, pool):
        super().__init__(); s.pool = pool
        s.inp = nn.Linear(nf, d); s.area = nn.Embedding(NA, d); s.pos = nn.Parameter(torch.randn(1, L + 1, d) * 0.02)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, ff * d, drop, batch_first=True, norm_first=True),
                                      layers, enable_nested_tensor=False)
        s.out = nn.Sequential(nn.LayerNorm(d * (2 if pool == "last+mean" else 1)), nn.Linear(d * (2 if pool == "last+mean" else 1), S))
    def forward(s, x, a):
        h = s.enc(s.inp(x) + s.pos + s.area(a)[:, None])
        z = h[:, -1] if s.pool == "last" else torch.cat([h[:, -1], h[:, :-1].mean(1)], -1)
        return s.out(z)


def run(fold, hp, seed, save=None):
    Fd = FOLDS[fold]; L = hp["look"]; TOK, FUT = build(Fd)
    Y = torch.from_numpy(((B.AP - Fd.pm) / Fd.ps).astype(np.float32)).to(dev)
    off = torch.arange(-L, 0, device=dev)
    def batch(d, a): return torch.cat([TOK[d[:, None] + off[None, :], a[:, None]], FUT[d, a][:, None]], 1), Y[d, a]
    tr = Fd.tr[Fd.tr >= MAXL]                                    # 所有配置用同一批训练日，便于比较
    pair = lambda days: [torch.as_tensor(x.ravel(), device=dev) for x in np.meshgrid(days, np.arange(NA), indexing="ij")]
    trD, trA = pair(tr); vaD, vaA = pair(Fd.va); teD, teA = pair(Fd.test)
    torch.manual_seed(seed); g = torch.Generator(device=dev); g.manual_seed(seed)
    net = Net(TOK.shape[-1], L, hp["d"], hp["heads"], hp["layers"], hp["ff"], hp["drop"], hp["pool"]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    xv, yv = batch(vaD, vaA); best, state, bad = 1e9, None, 0; bs = hp["bs"]; hiw = hp["hiw"]
    for ep in range(args.max_ep):
        net.train(); perm = torch.randperm(len(trD), device=dev, generator=g)
        for i in range(0, len(perm), bs):
            j = perm[i:i + bs]; x, y = batch(trD[j], trA[j])
            e = (net(x, trA[j]) - y).abs()
            w = 1 + hiw * y.clamp(0, 3) if hiw > 0 else None           # 高价（标准化后 >0）样本加权
            l = (e * w).sum() / w.sum() if w is not None else e.mean()
            opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        net.eval()
        with torch.no_grad(): v = (net(xv, vaA) - yv).abs().mean().item() * Fd.ps
        sched.step(v)
        if v < best - 1e-4: best, bad, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 10: break
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        p = np.concatenate([net(*[t for t in (batch(teD[k:k + 4096], teA[k:k + 4096])[0], teA[k:k + 4096])]).cpu().numpy()
                            for k in range(0, len(teD), 4096)]) * Fd.ps + Fd.pm
    p = p.reshape(len(Fd.test), NA, S)
    if save: np.save(save, p.astype(np.float32))
    return float(np.abs(B.AP[Fd.test] - p).mean()), ep + 1


DEFAULT = dict(look=28, d=64, heads=4, layers=2, ff=2, drop=0.1, lr=1e-3, wd=1e-3, bs=512, hiw=0.0, pool="last")


def evaluate(hp, tag=None):
    res = {}
    for f in args.folds:
        res[f] = float(np.mean([run(f, hp, s, save=os.path.join(OUT, f"{f}_{tag}_s{s}.npy") if tag else None)[0] for s in args.seeds]))
    return res


if args.confirm:
    hp = {**DEFAULT, **json.loads(args.confirm)}; tag = "hp_" + str(abs(hash(json.dumps(hp, sort_keys=True))) % 10**6)
    t = time.time(); r = evaluate(hp, tag)
    print(json.dumps({"tag": tag, "hp": hp, "mae": r, "mean": float(np.mean(list(r.values()))), "sec": round(time.time() - t)}, ensure_ascii=False), flush=True)
else:
    import optuna
    st = optuna.create_study(study_name=args.study, storage=f"sqlite:///{os.path.join(OUT, args.study)}.db", direction="minimize",
                             load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=int(time.time()) % 10000, multivariate=True))
    if len(st.trials) == 0: st.enqueue_trial(DEFAULT)                    # 第一组 = 现行设置（基准）
    def obj(tr):
        d = tr.suggest_categorical("d", [32, 64, 96, 128, 192])
        hp = dict(look=tr.suggest_categorical("look", [14, 21, 28, 42, 56]), d=d,
                  heads=tr.suggest_categorical("heads", [2, 4, 8]), layers=tr.suggest_int("layers", 1, 4),
                  ff=tr.suggest_categorical("ff", [2, 4]), drop=tr.suggest_float("drop", 0.0, 0.35),
                  lr=tr.suggest_float("lr", 2e-4, 3e-3, log=True), wd=tr.suggest_float("wd", 1e-5, 3e-2, log=True),
                  bs=tr.suggest_categorical("bs", [256, 512, 1024]), hiw=tr.suggest_categorical("hiw", [0.0, 0.25, 0.5, 1.0]),
                  pool=tr.suggest_categorical("pool", ["last", "last+mean"]))
        if d % hp["heads"]: raise optuna.TrialPruned()
        t = time.time(); r = evaluate(hp); m = float(np.mean(list(r.values())))
        tr.set_user_attr("per_fold", r); tr.set_user_attr("sec", round(time.time() - t))
        print(json.dumps({"n": tr.number, "mean": round(m, 4), **{k: round(v, 4) for k, v in r.items()}, "hp": hp, "sec": round(time.time() - t)}), flush=True)
        return m
    st.optimize(obj, n_trials=args.trials)
