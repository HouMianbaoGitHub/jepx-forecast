# -*- coding: utf-8 -*-
"""Method 1(b) variant of run_xp_tf.py (copy; original untouched): cfg flag "fund" appends ex-ante fundamental-model
outputs (data/fund_feats_{XP_FUND}.npz: price_fund and local reserve margin, 48 slots each, + availability flag) to every
day token, including the target-day token (the fundamental run for day d uses only information known at d-1 08:30).
Before the fundamental panel starts (2024-04) the block is 0 with flag 0.
python run_xp_tf_fund.py --folds 2026-12-05 --cfgs base_fund --seeds 0 1 2 --out out_fund   (env XP_FUND=exante)
跨年份滚动回测：Transformer（日 token），可选基本面特征。GPU/CPU 均可。
python run_xp_tf.py --folds 2022-12-05 2023-12-05 --cfgs base lag lag_hjks oracle --seeds 0 1 2 [--device cuda]
  base     : 价格 + 天气（目标日天气 = ERA5 实况）
  lag      : + 需给实绩（历史窗口；d-1 日不完整而屏蔽；目标日无）
  lag_hjks : lag + HJKS 已公告停机（历史与目标日）
  oracle   : 需给实绩与 HJKS 全部含目标日实际值（上限）
输出 out/{fold}_{cfg}_s{seed}.npy（测试期预测 365×9×48）与 out/log.jsonl"""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn
from xpdata import Base, Fold, NA, S, LOOK, N_TEST

ap = argparse.ArgumentParser()
ap.add_argument("--folds", nargs="+", required=True); ap.add_argument("--cfgs", nargs="+", required=True)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); ap.add_argument("--device", default="cuda")
ap.add_argument("--threads", type=int, default=4); ap.add_argument("--out", default="out")
ap.add_argument("--refit", type=int, default=0, help="测试期内每 N 天用截至当天的全部数据重训（0 = 不重训）")
ap.add_argument("--max-ep", type=int, default=80)
args = ap.parse_args()
dev = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
torch.set_num_threads(args.threads)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.out); os.makedirs(OUT, exist_ok=True)
t0 = time.time(); B = Base(); print(f"data loaded {time.time() - t0:.0f}s, device={dev}", flush=True)


QS = np.array([0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.98]); QMED = 4   # 分位数输出（cfg 以 _q 结尾时）


FLAGS = ("fuel", "ic", "icd", "q", "fund")
def split_cfg(cfg):
    """'lag_hjks_fuel_ic_q' → ('lag_hjks', {'fuel','ic','q'})"""
    t = cfg.split("_"); return "_".join(x for x in t if x not in FLAGS), {x for x in t if x in FLAGS}


def build(Fd, cfg):
    cfg, fl = split_cfg(cfg); fuel = "fuel" in fl
    D = B.D; sc = lambda x: np.arcsinh((x - Fd.pm) / Fd.ps)
    parts = [sc(B.AP), np.repeat(sc(B.SP)[:, None], NA, 1), np.repeat(((B.V - Fd.vm) / Fd.vs)[:, None], NA, 1),
             Fd.WN.reshape(D, NA, 72), np.repeat(Fd.WN[:, :, 1].mean(1)[:, None], NA, 1)]
    fstart = sum(p.shape[-1] for p in parts); flen = 0
    if cfg != "base":
        parts += [Fd.FN.reshape(D, NA, -1), np.repeat(Fd.NATN[:, None], NA, 1)]; flen = 144 + 24
    if cfg in ("lag_hjks", "oracle"):
        parts += [(B.HJ_full if cfg == "oracle" else B.HJ_known) / 3.0]
    if fuel:
        parts += [np.repeat(Fd.FUELN[:, None], NA, 1)]
    if "icd" in fl:
        parts += [np.repeat(Fd.ICDN[:, None], NA, 1)]
    if "ic" in fl:
        parts += [np.repeat(Fd.ICN[:, None], NA, 1)]               # 連系線 翌々日：D-2 公表 → 目标日也已知          # 发布时刻已知 → 历史与目标日都可用
    if "fund" in fl:
        z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", f"fund_feats_{os.environ.get('XP_FUND', 'exante')}.npz"))
        fp, mg = z["price_fund"], z["margin"]                     # (D, NA, 48), NaN where not available
        ok = ~np.isnan(fp).any(-1, keepdims=True)
        parts += [np.nan_to_num(sc(np.clip(fp, 0, 80))), np.nan_to_num(np.clip(mg, -0.5, 2.0)), ok.astype(float)]
    parts += [np.zeros((D, NA, 1)), np.repeat(B.CAL[:, None], NA, 1)]
    TOK = torch.from_numpy(np.concatenate(parts, -1).astype(np.float32))
    FUT = TOK.clone(); FUT[:, :, :3 * S] = 0; FUT[:, :, -13] = 1
    FUT[:, :, 3 * S:3 * S + 72] = torch.from_numpy(Fd.WTN.reshape(D, NA, 72).astype(np.float32))          # 目标日 = 交易时可得的天气
    FUT[:, :, 3 * S + 72:3 * S + 96] = torch.from_numpy(np.repeat(Fd.WTN[:, :, 1].mean(1)[:, None], NA, 1).astype(np.float32))
    if cfg != "oracle" and flen: FUT[:, :, fstart:fstart + flen] = 0
    return TOK.to(dev), FUT.to(dev), fstart, flen


class DayTransformer(nn.Module):
    def __init__(s, nf, d=64, heads=4, layers=2, drop=0.1, nout=S):
        super().__init__()
        s.inp = nn.Linear(nf, d); s.area = nn.Embedding(NA, d); s.pos = nn.Parameter(torch.randn(1, LOOK + 1, d) * 0.02)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True, norm_first=True),
                                      layers, enable_nested_tensor=False)
        s.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, nout))
    def forward(s, x, a): return s.out(s.enc(s.inp(x) + s.pos + s.area(a)[:, None])[:, -1])


def run(fold_end, cfg, seed, chunk=None):
    """chunk=(i0,i1)：只预测测试期第 i0..i1-1 天，训练用这之前的全部日子（最后 120 天做验证）。"""
    Fd = Fold(B, fold_end)
    if chunk is not None:
        Fd.shift(chunk[0])
    TOK, FUT, fstart, flen = build(Fd, cfg)
    Y = torch.from_numpy(((B.AP - Fd.pm) / Fd.ps).astype(np.float32)).to(dev)
    off = torch.arange(-LOOK, 0, device=dev)
    mask_cfg, fl = split_cfg(cfg); quant = "q" in fl; nq = len(QS)
    qs = torch.tensor(QS, dtype=torch.float32, device=dev)
    def batch(d, a):
        h = TOK[d[:, None] + off[None, :], a[:, None]]
        if mask_cfg != "oracle" and flen:
            h = h.clone(); h[:, -1, fstart:fstart + flen] = 0
        return torch.cat([h, FUT[d, a][:, None]], 1), Y[d, a]
    pair = lambda days: [torch.as_tensor(x.ravel(), device=dev) for x in np.meshgrid(days, np.arange(NA), indexing="ij")]
    trD, trA = pair(Fd.tr); vaD, vaA = pair(Fd.va); teD, teA = pair(Fd.test)
    torch.manual_seed(seed); g = torch.Generator(device=dev); g.manual_seed(seed)
    net = DayTransformer(TOK.shape[-1], nout=S * nq if quant else S).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    def lossf(out, y):
        if not quant: return (out - y).abs().mean()
        e = y[:, :, None] - out.view(-1, S, nq); return torch.maximum(qs * e, (qs - 1) * e).mean() * 2   # pinball×2（中位数时 = MAE）
    med = lambda out: out.view(-1, S, nq)[:, :, QMED] if quant else out
    best, state, bad, ep = 1e9, None, 0, 0
    xv, yv = batch(vaD, vaA)
    for ep in range(args.max_ep):
        net.train(); perm = torch.randperm(len(trD), device=dev, generator=g)
        for i in range(0, len(perm), 512):
            j = perm[i:i + 512]; x, y = batch(trD[j], trA[j])
            opt.zero_grad(); l = lossf(net(x, trA[j]), y); l.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        net.eval()
        with torch.no_grad(): v = (med(net(xv, vaA)) - yv).abs().mean().item() * Fd.ps    # 早停看中位数的 MAE
        sched.step(v)
        if v < best - 1e-4: best, bad, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 10: break
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        xt, _ = batch(teD, teA); o = net(xt, teA)
        if quant:
            Qp = np.sort(o.view(-1, S, nq).cpu().numpy(), -1) * Fd.ps + Fd.pm          # 排序避免分位数交叉
            Qp = Qp.reshape(len(Fd.test), NA, S, nq)
        p = (med(o).cpu().numpy() * Fd.ps + Fd.pm).reshape(len(Fd.test), NA, S)
    if chunk is not None:
        return p[: chunk[1] - chunk[0]], best
    np.save(os.path.join(OUT, f"{fold_end}_{cfg}_s{seed}.npy"), p.astype(np.float32))
    if quant: np.save(os.path.join(OUT, f"{fold_end}_{cfg}_s{seed}_Q.npy"), Qp.astype(np.float32))
    y = B.AP[Fd.test]; mae = float(np.abs(y - p).mean())
    rec = dict(fold=fold_end, cfg=cfg, seed=seed, val_mae=round(best, 4), test_mae=round(mae, 4), epochs=ep + 1, sec=round(time.time() - t1))
    with open(os.path.join(OUT, "log.jsonl"), "a") as f: f.write(json.dumps(rec) + "\n")
    print(rec, flush=True)


for fe in args.folds:
    for cfg in args.cfgs:
        for s in args.seeds:
            if not args.refit:
                if os.path.exists(os.path.join(OUT, f"{fe}_{cfg}_s{s}.npy")): continue
                t1 = time.time(); run(fe, cfg, s); continue
            fn = os.path.join(OUT, f"{fe}_{cfg}_r{args.refit}_s{s}.npy")
            if os.path.exists(fn): continue
            t1 = time.time(); parts, vals = [], []
            for i0 in range(0, N_TEST, args.refit):
                p, v = run(fe, cfg, s, (i0, min(i0 + args.refit, N_TEST))); parts.append(p); vals.append(v)
            p = np.concatenate(parts); np.save(fn, p.astype(np.float32))
            Fd = Fold(B, fe); mae = float(np.abs(B.AP[Fd.test] - p).mean())
            rec = dict(fold=fe, cfg=f"{cfg}_r{args.refit}", seed=s, val_mae=round(float(np.mean(vals)), 4), test_mae=round(mae, 4), sec=round(time.time() - t1))
            with open(os.path.join(OUT, "log.jsonl"), "a") as f: f.write(json.dumps(rec) + "\n")
            print(rec, flush=True)
print(f"ALL DONE {time.time() - t0:.0f}s", flush=True)
