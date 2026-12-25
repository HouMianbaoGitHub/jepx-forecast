# -*- coding: utf-8 -*-
"""区域间注意力 Transformer：先按区域读过去 28 天（与 run_xp_tf 相同的日 token），
再让同一天的 9 个区域互相注意（cross-area），一次输出 9 区 × 48 时段。
可选价差损失：loss = MAE(价格) + spw × MAE(区域价格 − 9 区平均)，让模型更重视区域之间的差。
可选连系线输入 --ic：OCCTO 翌々日断面的连系线空容量/潮流（D−2 公布，目标日也已知）加到跨区域层。
python run_area_tf.py --folds 2026-12-05 2025-12-05 --seeds 0 1 2 --refit 30 [--spw 1.0] [--ic]"""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn
from xpdata import Base, Fold, NA, S, LOOK, N_TEST
from runlog import record

ap = argparse.ArgumentParser()
ap.add_argument("--folds", nargs="+", required=True); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--device", default="cuda"); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--refit", type=int, default=0); ap.add_argument("--max-ep", type=int, default=80)
ap.add_argument("--spw", type=float, default=0.0, help="价差损失权重")
ap.add_argument("--ic", action="store_true", help="跨区域层加入连系线特征")
ap.add_argument("--graph", action="store_true", help="电网结构注意力：8 组连系线各为一个 token，注意力只沿真实连接传播")
ap.add_argument("--xlayers", type=int, default=2); ap.add_argument("--bs", type=int, default=64, help="每批天数")
ap.add_argument("--out", default="out_area")
args = ap.parse_args()
dev = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"); torch.set_num_threads(args.threads)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.out); os.makedirs(OUT, exist_ok=True)
t0 = time.time(); B = Base(); print(f"data loaded {time.time() - t0:.0f}s, device={dev}", flush=True)
TAG = "area" + ("_graph" if args.graph else "") + (f"_sp{args.spw:g}" if args.spw else "") + ("_ic" if args.ic else "") + (f"_r{args.refit}" if args.refit else "")


def build(Fd):
    D = B.D; sc = lambda x: np.arcsinh((x - Fd.pm) / Fd.ps)
    parts = [sc(B.AP), np.repeat(sc(B.SP)[:, None], NA, 1), np.repeat(((B.V - Fd.vm) / Fd.vs)[:, None], NA, 1),
             Fd.WN.reshape(D, NA, 72), np.repeat(Fd.WN[:, :, 1].mean(1)[:, None], NA, 1),
             np.zeros((D, NA, 1)), np.repeat(B.CAL[:, None], NA, 1)]
    TOK = torch.from_numpy(np.concatenate(parts, -1).astype(np.float32))
    FUT = TOK.clone(); FUT[:, :, :3 * S] = 0; FUT[:, :, -13] = 1
    FUT[:, :, 3 * S:3 * S + 72] = torch.from_numpy(Fd.WTN.reshape(D, NA, 72).astype(np.float32))
    FUT[:, :, 3 * S + 72:3 * S + 96] = torch.from_numpy(np.repeat(Fd.WTN[:, :, 1].mean(1)[:, None], NA, 1).astype(np.float32))
    IC = torch.from_numpy(Fd.ICN.astype(np.float32))           # (D, 200)：目标日的连系线断面（D−2 公布）
    return TOK.to(dev), FUT.to(dev), IC.to(dev)


# 连系线（与 ic_features 的列顺序一致）及其两端区域（AREAS 顺序：北海道 东北 东京 中部 北陆 关西 中国 四国 九州）
LINES = [("Hokkaido-Honshu", [0, 1]), ("Tohoku-Tokyo", [1, 2]), ("Tokyo-Chubu_FC", [2, 3]), ("Hokuriku_fence", [3, 4, 5]),
         ("Kansai-Chugoku", [5, 6]), ("Kansai-Shikoku", [5, 7]), ("Chugoku-Shikoku", [6, 7]), ("Chugoku-Kyushu", [6, 8])]
NL = len(LINES)
def graph_mask():
    """(9+8)×(9+8) 的注意力掩码：True = 不允许。区域↔自己、区域↔相邻区域、区域↔自己的线、线↔两端区域、线↔自己。"""
    n = NA + NL; m = np.ones((n, n), bool); np.fill_diagonal(m, False)
    for j, (_, ends) in enumerate(LINES):
        for a in ends:
            m[a, NA + j] = m[NA + j, a] = False
            for b in ends: m[a, b] = False
    return torch.from_numpy(m)


class AreaTF(nn.Module):
    def __init__(s, nf, nic=0, d=64, heads=4, layers=2, xlayers=2, drop=0.1):
        super().__init__()
        s.inp = nn.Linear(nf, d); s.area = nn.Embedding(NA, d); s.pos = nn.Parameter(torch.randn(1, LOOK + 1, d) * 0.02)
        mk = lambda n: nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True, norm_first=True), n, enable_nested_tensor=False)
        s.enc = mk(layers); s.xenc = mk(xlayers)
        s.ic = nn.Linear(nic, d) if nic else None                 # 连系线信息作为第 10 个 token
        s.graph = args.graph
        if s.graph:                                              # 每条线：8 个 3 小时块 × [正向空容量, 逆向空容量, 潮流] + 作业标志 = 25 维
            s.line_in = nn.Linear(25, d); s.line_emb = nn.Embedding(NL, d); s.register_buffer("mask", graph_mask())
        s.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, S))
    def forward(s, x, ic=None):                                   # x: (B, 9, L+1, nf)
        Bn = x.shape[0]; a = torch.arange(NA, device=x.device)
        h = s.enc(s.inp(x.reshape(Bn * NA, LOOK + 1, -1)) + s.pos + s.area(a).repeat(Bn, 1)[:, None])[:, -1].view(Bn, NA, -1)
        z = h + s.area(a)[None]
        if s.graph:
            r = ic[:, :192].view(Bn, NL, 3, 8).reshape(Bn, NL, 24)
            lt = s.line_in(torch.cat([r, ic[:, 192:200, None]], -1)) + s.line_emb(torch.arange(NL, device=x.device))[None]
            z = s.xenc(torch.cat([z, lt], 1), mask=s.mask)[:, :NA]
            return s.out(z + h)
        if s.ic is not None: z = torch.cat([z, s.ic(ic)[:, None]], 1)
        z = s.xenc(z)[:, :NA]
        return s.out(z + h)                                       # (B, 9, 48)


def run(fold_end, seed, chunk=None):
    Fd = Fold(B, fold_end)
    if chunk is not None: Fd.shift(chunk[0])
    TOK, FUT, IC = build(Fd)
    Y = torch.from_numpy(((B.AP - Fd.pm) / Fd.ps).astype(np.float32)).to(dev)
    off = torch.arange(-LOOK, 0, device=dev)
    def batch(d):                                                 # d: (B,) 天
        h = TOK[d[:, None] + off[None, :]]                        # (B, L, 9, nf)
        x = torch.cat([h, FUT[d][:, None]], 1).permute(0, 2, 1, 3)  # (B, 9, L+1, nf)
        return x, IC[d], Y[d]
    def lossf(p, y):
        l = (p - y).abs().mean()
        if args.spw: l = l + args.spw * ((p - p.mean(1, keepdim=True)) - (y - y.mean(1, keepdim=True))).abs().mean()
        return l
    trD = torch.as_tensor(Fd.tr, device=dev); vaD = torch.as_tensor(Fd.va, device=dev); teD = torch.as_tensor(Fd.test, device=dev)
    torch.manual_seed(seed); g = torch.Generator(device=dev); g.manual_seed(seed)
    net = AreaTF(TOK.shape[-1], IC.shape[-1] if args.ic else 0, xlayers=args.xlayers).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    xv, icv, yv = batch(vaD); best, state, bad = 1e9, None, 0
    for ep in range(args.max_ep):
        net.train(); perm = torch.randperm(len(trD), device=dev, generator=g)
        for i in range(0, len(perm), args.bs):
            x, ic, y = batch(trD[perm[i:i + args.bs]])
            opt.zero_grad(); l = lossf(net(x, ic), y); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        net.eval()
        with torch.no_grad(): v = (net(xv, icv) - yv).abs().mean().item() * Fd.ps   # 早停看价格 MAE
        sched.step(v)
        if v < best - 1e-4: best, bad, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 10: break
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        xt, ict, _ = batch(teD); p = net(xt, ict).cpu().numpy() * Fd.ps + Fd.pm
    return (p[: chunk[1] - chunk[0]] if chunk is not None else p), best


for fe in args.folds:
    for s in args.seeds:
        fn = os.path.join(OUT, f"{fe}_{TAG}_s{s}.npy")
        if os.path.exists(fn): continue
        t1 = time.time()
        if args.refit:
            p = np.concatenate([run(fe, s, (i0, min(i0 + args.refit, N_TEST)))[0] for i0 in range(0, N_TEST, args.refit)])
        else:
            p = run(fe, s)[0]
        np.save(fn, p.astype(np.float32))
        Y = B.AP[Fold(B, fe).test]; sp = lambda z: z - z.mean(1, keepdims=True)
        rec = dict(fold=fe, cfg=TAG, seed=s, test_mae=round(float(np.abs(Y - p).mean()), 4),
                   spread_mae=round(float(np.abs(sp(Y) - sp(p)).mean()), 4), sec=round(time.time() - t1))
        with open(os.path.join(OUT, "log.jsonl"), "a") as f: f.write(json.dumps(rec) + "\n")
        record(fn, args, **rec)
        print(rec, flush=True)
print(f"ALL DONE {time.time() - t0:.0f}s", flush=True)
