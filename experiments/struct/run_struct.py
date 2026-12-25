# -*- coding: utf-8 -*-
"""Structural (merit-order) neural forecasters for JEPX day-ahead prices.

Shared encoder = the DayTransformer of run_xp_tf.py (one token per past day per area + target-day token).
Heads:
  bb    black-box: LayerNorm+Linear -> 48 area prices (replicates run_xp_tf lag_hjks_fuel in this pipeline)
  m3*   differentiable merit order: national monotone supply S(p) and demand D(p) on a fixed price grid (60 nodes,
        0.01..200 yen), system price = intersection (hard bracket + linear interpolation; a sigmoid-relaxed
        intersection is added to the loss so floor/cap predictions still receive gradients),
        area price = system price + area-spread head. Fuel enters ONLY by stretching the price axis above a knee:
        p' = knee + (p - knee) * m,  m = exp(sum_j e_j * (log fuel_j(d) - ref_j)),  e_j = softplus(w_j) >= 0.
  m4    forecast the curve, then clear it: same head, but the curve head is trained ONLY on curve volume error
        (actual national bid curves); the spread head is trained on area price with the system price detached.
Model keys (see MODELS): bb, bbc, m3, m3x, m3c, m4, m3f ...
Information set: target day d, issue 08:30 d-1. Tokens for days <= d-1 (prices, curves of delivery d-1,
TSO actuals masked for d-1), target-day token = weather forecast (B.WT), calendar, known outages.
python struct/run_struct.py --folds 2025-12-05 2026-12-05 --models m3 m4 --seeds 0 1 2 [--refit 30]"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn

XP = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, XP)
from xpdata import Base, Fold, NA, S, LOOK, N_TEST

ap = argparse.ArgumentParser()
ap.add_argument("--folds", nargs="+", required=True); ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); ap.add_argument("--device", default="cuda")
ap.add_argument("--threads", type=int, default=4); ap.add_argument("--out", default="out_struct")
ap.add_argument("--refit", type=int, default=0); ap.add_argument("--max-ep", type=int, default=80)
ap.add_argument("--bs", type=int, default=48, help="days per batch (x9 area sequences)")
ap.add_argument("--verbose", action="store_true")
args = ap.parse_args()
dev = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
torch.set_num_threads(args.threads)
if dev.type == "cuda": torch.cuda.set_per_process_memory_fraction(0.12)    # shared GPU: stay below ~6 GB per process
OUT = os.path.join(XP, args.out); os.makedirs(OUT, exist_ok=True)
t0 = time.time(); B = Base(); print(f"data loaded {time.time() - t0:.0f}s, device={dev}, weather={B.wkinds}", flush=True)

# ---------------- model configurations ----------------
#  head: bb | struct ; ctok: curve tokens in history ; cin: residual-from-past-curves head ; ftok: fuel tokens
#  warp: fuel price-axis warp ; lam_p: weight of price loss on the curve head ; lam_c: weight of curve-volume loss
MODELS = {
    "bb":   dict(head="bb", ctok=False, cin=False, ftok=True, warp=False, lam_p=1, lam_c=0),
    "bbc":  dict(head="bb", ctok=True, cin=False, ftok=True, warp=False, lam_p=1, lam_c=0),
    "m3":   dict(head="struct", ctok=False, cin=False, ftok=False, warp=True, lam_p=1, lam_c=0),
    "m3x":  dict(head="struct", ctok=False, cin=False, ftok=False, warp=True, lam_p=1, lam_c=1),
    "m3nw": dict(head="struct", ctok=False, cin=False, ftok=True, warp=False, lam_p=1, lam_c=0),
    "m3f":  dict(head="struct", ctok=False, cin=False, ftok=True, warp=True, lam_p=1, lam_c=0),
    "m3c":  dict(head="struct", ctok=True, cin=True, ftok=True, warp=True, lam_p=1, lam_c=1),
    "m3c0": dict(head="struct", ctok=True, cin=True, ftok=True, warp=True, lam_p=1, lam_c=0),
    "m4":   dict(head="struct", ctok=True, cin=True, ftok=True, warp=False, lam_p=0, lam_c=1),
    "m3cs": dict(head="struct", ctok=True, cin=True, ftok=True, warp=True, lam_p=1, lam_c=1, sp2=True),
    "m4s":  dict(head="struct", ctok=True, cin=True, ftok=True, warp=False, lam_p=0, lam_c=1, sp2=True),
    "m3L":  dict(head="struct", ctok=False, cin=False, ftok=False, warp=True, lvl=True, lam_p=1, lam_c=0, sp2=True),
    "m3Lx": dict(head="struct", ctok=False, cin=False, ftok=False, warp=True, lvl=True, lam_p=1, lam_c=1, sp2=True),
    "bbL":  dict(head="bb", ctok=False, cin=False, ftok=True, warp=False, lvl=True, lam_p=1, lam_c=0),
    "m3s":  dict(head="struct", ctok=False, cin=False, ftok=False, warp=True, lam_p=1, lam_c=0, sp2=True),
}
KNEE, TAU, VS = 2.0, 0.03, 1e4          # warp knee (yen), soft-clearing temperature (x10 GW), volume unit (MW)
FUEL_COLS = [0, 3, 4, 5, 6, 7, 8]       # Brent, JP LNG, AU coal, EU gas, customs LNG/coal/crude (all in JPY, log)

# ---------------- bid curves on the price grid ----------------
z = np.load(os.path.join(XP, "data", "jepx_bidcurves_grid.npz"))
GRID = z["grid"].astype(np.float32); K = len(GRID)
pos = {int(d.strftime("%Y%m%d")): i for i, d in enumerate(B.dates)}
CS = np.full((B.D, S, K), np.nan, np.float32); CB = np.full((B.D, S, K), np.nan, np.float32)
zS, zB = z["sell"], z["buy"]
for j, d in enumerate(z["dates"]):
    if int(d) in pos: CS[pos[int(d)]] = zS[j] / VS; CB[pos[int(d)]] = zB[j] / VS
CAV = ~np.isnan(CS).any((1, 2))
CS0, CB0 = np.nan_to_num(CS), np.nan_to_num(CB)
SEL_P = [0.01, 5, 8, 10, 12, 15, 20, 30, 50]; BUY_P = [0.01, 10, 15, 20, 30, 50]
gi = lambda ps: [int(np.argmin(np.abs(GRID - p))) for p in ps]
CTOK = np.concatenate([CS0[:, :, gi(SEL_P)], CB0[:, :, gi(BUY_P)]], -1).reshape(B.D, -1) - 3.5   # (D, 48*15)
CTOK[~CAV] = 0
print(f"curves: {CAV.sum()} days, K={K}", flush=True)


def build(Fd, c):
    """Tokens = run_xp_tf.build(cfg='lag_hjks'[+_fuel]) + optional national curve summary."""
    D = B.D; sc = lambda x: np.arcsinh((x - Fd.pm) / Fd.ps)
    parts = [sc(B.AP), np.repeat(sc(B.SP)[:, None], NA, 1), np.repeat(((B.V - Fd.vm) / Fd.vs)[:, None], NA, 1),
             Fd.WN.reshape(D, NA, 72), np.repeat(Fd.WN[:, :, 1].mean(1)[:, None], NA, 1)]
    fstart = sum(p.shape[-1] for p in parts); flen = 144 + 24
    parts += [Fd.FN.reshape(D, NA, -1), np.repeat(Fd.NATN[:, None], NA, 1), B.HJ_known / 3.0]
    if c["ftok"]: parts += [np.repeat(Fd.FUELN[:, None], NA, 1)]
    cstart = sum(p.shape[-1] for p in parts); clen = 0
    if c["ctok"]:
        parts += [np.repeat(np.concatenate([CTOK, CAV[:, None].astype(float)], 1)[:, None], NA, 1)]; clen = CTOK.shape[1] + 1
    parts += [np.zeros((D, NA, 1)), np.repeat(B.CAL[:, None], NA, 1)]
    TOK = torch.from_numpy(np.concatenate(parts, -1).astype(np.float32))
    FUT = TOK.clone(); FUT[:, :, :3 * S] = 0; FUT[:, :, -13] = 1
    FUT[:, :, 3 * S:3 * S + 72] = torch.from_numpy(Fd.WTN.reshape(D, NA, 72).astype(np.float32))
    FUT[:, :, 3 * S + 72:3 * S + 96] = torch.from_numpy(np.repeat(Fd.WTN[:, :, 1].mean(1)[:, None], NA, 1).astype(np.float32))
    FUT[:, :, fstart:fstart + flen] = 0                     # no TSO actuals for the target day
    if clen: FUT[:, :, cstart:cstart + clen] = 0            # no target-day curve
    return TOK.to(dev), FUT.to(dev), fstart, flen


def isp(x): return x + torch.log(-torch.expm1(-x))          # inverse softplus (x > 0)


def clear(Sv, Dv, P, tau=TAU):
    """Sv nondecreasing, Dv nonincreasing on nodes P (..., K). Returns hard price (bracket + linear interp) and soft price."""
    f = Sv - Dv; pos_ = f >= 0
    k = torch.argmax(pos_.float(), -1); anyc = pos_.any(-1)
    k1 = k.clamp(min=1)
    g = lambda t, i: t.gather(-1, i[..., None])[..., 0]
    f0, f1, p0, p1 = g(f, k1 - 1), g(f, k1), g(P, k1 - 1), g(P, k1)
    ph = p0 + (p1 - p0) * (-f0) / (f1 - f0).clamp(min=1e-6)
    ph = torch.where(anyc & (k == 0), P[..., 0], torch.where(anyc, ph, P[..., -1]))
    fm = 0.5 * (f[..., 1:] + f[..., :-1]); dp = P[..., 1:] - P[..., :-1]
    psoft = P[..., 0] + (dp * torch.sigmoid(-fm / tau)).sum(-1)
    return ph, psoft


def to_grid(V, P, G):
    """Values V (B,48,K) at per-sample nodes P (B,K) -> values at the fixed grid G (K,) (linear, constant extrapolation)."""
    Bn = P.shape[0]; q = G[None].expand(Bn, -1).contiguous()
    i1 = torch.searchsorted(P.contiguous(), q).clamp(1, P.shape[1] - 1); i0 = i1 - 1
    p0, p1 = P.gather(1, i0), P.gather(1, i1); w = ((q - p0) / (p1 - p0).clamp(min=1e-6)).clamp(0, 1)
    e = lambda i: V.gather(2, i[:, None].expand(-1, V.shape[1], -1))
    return e(i0) + w[:, None] * (e(i1) - e(i0))


class Net(nn.Module):
    def __init__(s, nf, c, base_s, base_b, ps=1.0, d=64, heads=4, layers=2, drop=0.1):
        super().__init__()
        s.c = c; s.ps = ps
        s.inp = nn.Linear(nf, d); s.area = nn.Embedding(NA, d); s.pos = nn.Parameter(torch.randn(1, LOOK + 1, d) * 0.02)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True, norm_first=True),
                                      layers, enable_nested_tensor=False)
        s.norm = nn.LayerNorm(d)
        s.gam = nn.Parameter(torch.ones(()))                                     # price-level elasticity (lvl models)
        if c["head"] == "bb":
            s.out = nn.Linear(d, S); return
        s.nat = nn.Sequential(nn.Linear(NA * d, d), nn.GELU())
        s.slot = nn.Embedding(S, 16)
        nctx = d + 16 + 27 + 12 + (6 * K if c["cin"] else 0)
        s.mlp = nn.Sequential(nn.Linear(nctx, 192), nn.GELU(), nn.Dropout(drop), nn.Linear(192, 192), nn.GELU())
        s.cout = nn.Linear(192, 2 * K + 3); nn.init.normal_(s.cout.weight, std=1e-3); nn.init.zeros_(s.cout.bias)
        s.spread = nn.Linear(2 * d, S); nn.init.zeros_(s.spread.weight); nn.init.zeros_(s.spread.bias)
        if c.get("sp2"):   # per (area, slot) spread MLP: area = sys * (1 + tanh(rho)) + delta * ps
            s.sp2 = nn.Sequential(nn.Linear(2 * d + 16 + 3 + 1, 96), nn.GELU(), nn.Linear(96, 2))
            nn.init.zeros_(s.sp2[-1].weight); nn.init.zeros_(s.sp2[-1].bias)
        s.register_buffer("base_s", base_s); s.register_buffer("base_b", base_b)      # (K,) mean training curves
        s.fw = nn.Parameter(torch.full((len(FUEL_COLS),), float(np.log(np.expm1(0.1)))))
        s.register_buffer("grid", torch.from_numpy(GRID))

    def forward(s, x, wx, cal, pc, dfuel):
        """x (Bd,9,L+1,nf); wx (Bd,48,27) target-day weather per slot; cal (Bd,12); pc (Bd,3,2,48,K) past curves (d-1,d-2,d-7);
        dfuel (Bd,nfuel) log-fuel deviation used by the warp."""
        Bd = x.shape[0]; a = torch.arange(NA, device=x.device).repeat(Bd)
        h = s.enc(s.inp(x.flatten(0, 1)) + s.pos + s.area(a)[:, None])[:, -1]
        h = s.norm(h).view(Bd, NA, -1)
        if s.c["head"] == "bb":
            sc = torch.exp(s.gam * dfuel[:, -1])[:, None, None] if s.c.get("lvl") else torch.ones(Bd, 1, 1, device=x.device)
            return dict(area=s.out(h), scale=sc)
        n = s.nat(h.flatten(1))
        ctx = [n[:, None].expand(-1, S, -1), s.slot.weight[None].expand(Bd, -1, -1), wx, cal[:, None].expand(-1, S, -1)]
        if s.c["cin"]: ctx.append(pc.permute(0, 3, 1, 2, 4).reshape(Bd, S, -1) - 3.5)
        o = s.cout(s.mlp(torch.cat(ctx, -1)))                                    # (Bd,48,2K+3)
        if s.c["cin"]:
            w = torch.softmax(o[..., 2 * K:], -1)                                # mixture of d-1, d-2, d-7 curves
            bs = (w[..., :, None] * pc[:, :, 0].permute(0, 2, 1, 3)).sum(2); bb = (w[..., :, None] * pc[:, :, 1].permute(0, 2, 1, 3)).sum(2)
        else:
            bs = s.base_s.expand(Bd, S, K); bb = s.base_b.expand(Bd, S, K)
        inc_s = torch.cat([bs[..., :1], (bs[..., 1:] - bs[..., :-1]).clamp(min=0)], -1) + 1e-4
        dec_b = torch.cat([bb[..., :1], (bb[..., :-1] - bb[..., 1:]).clamp(min=0)], -1) + 1e-4
        inc_s = Fn.softplus(isp(inc_s) + o[..., :K]); dec_b = Fn.softplus(isp(dec_b) + o[..., K:2 * K])
        Sv = inc_s.cumsum(-1); Dv = dec_b[..., :1] - dec_b[..., 1:].cumsum(-1); Dv = torch.cat([dec_b[..., :1], Dv], -1)
        P = s.grid.expand(Bd, K)
        if s.c["warp"]:
            if s.c.get("lvl"):   # price axis scales with the recent price level (and the fuel change over the last week)
                lm = (Fn.softplus(s.fw) * dfuel[:, :-1]).sum(-1) + s.gam * dfuel[:, -1]
            else: lm = (Fn.softplus(s.fw) * dfuel).sum(-1)
            m = torch.exp(lm).clamp(0.25, 4.0)[:, None]
            P = torch.where(P > KNEE, KNEE + (P - KNEE) * m, P)
        ph, psoft = clear(Sv, Dv, P[:, None].expand(-1, S, -1))
        sysd = ph if s.c["lam_p"] > 0 else ph.detach()                       # m4: curve head gets no price gradient
        if s.c.get("sp2"):
            z = torch.cat([h[:, :, None].expand(-1, -1, S, -1), n[:, None, None].expand(-1, NA, S, -1),
                           s.slot.weight[None, None].expand(Bd, NA, -1, -1), wx.view(Bd, S, NA, 3).transpose(1, 2),
                           torch.log1p(sysd.clamp(min=0)).detach()[:, None, :, None].expand(-1, NA, -1, -1)], -1)
            r = s.sp2(z); area = sysd[:, None] * (1 + torch.tanh(r[..., 0])) + r[..., 1] * s.ps
        else:
            area = sysd[:, None] + s.spread(torch.cat([h, n[:, None].expand(-1, NA, -1)], -1)) * s.ps
        return dict(sys=ph, sys_soft=psoft, area=area, Sv=Sv, Dv=Dv, P=P)


def run(fold_end, mname, seed, chunk=None):
    c = MODELS[mname]; Fd = Fold(B, fold_end)
    if chunk is not None: Fd.shift(chunk[0])
    TOK, FUT, fstart, flen = build(Fd, c)
    pm, ps = float(Fd.pm), float(Fd.ps)
    Y = torch.from_numpy(B.AP.astype(np.float32)).to(dev); YS = torch.from_numpy(B.SP.astype(np.float32)).to(dev)
    CSg, CBg = torch.from_numpy(CS0).to(dev), torch.from_numpy(CB0).to(dev); CAVg = torch.from_numpy(CAV).to(dev)
    hr = np.arange(S) // 2
    WX = torch.from_numpy(Fd.WTN[:, :, :, hr].transpose(0, 3, 1, 2).reshape(B.D, S, 27).astype(np.float32)).to(dev)
    CAL = torch.from_numpy(B.CAL.astype(np.float32)).to(dev)
    LF = B.FUEL[:, FUEL_COLS]
    need_c = c["ctok"] or c["cin"] or c["lam_c"] > 0
    ok = lambda d: (not (c["ctok"] or c["cin"])) or CAV[d - LOOK:d].all()
    tr = np.array([d for d in Fd.tr if ok(d)]); va = Fd.va
    if c["warp"] and c["cin"]: DF = np.r_[np.zeros((1, LF.shape[1])), np.diff(LF, axis=0)]   # relative to d-1 (the past curves' fuel level)
    else: DF = LF - LF[Fd.tr].mean(0)
    if c.get("lvl"):
        L7 = np.log(np.maximum(np.array([B.SP[max(d - 7, 0):max(d, 1)].mean() for d in range(B.D)]), 0.5))   # log mean system price d-7..d-1
        DF = np.c_[LF - np.r_[LF[:7], LF[:-7]], L7 - L7[Fd.tr].mean()]
    DF = torch.from_numpy(DF.astype(np.float32)).to(dev)
    off = torch.arange(-LOOK, 0, device=dev); lags = torch.tensor([1, 2, 7], device=dev)

    def batch(d):
        h = TOK[d[:, None] + off[None]].clone(); h[:, -1, :, fstart:fstart + flen] = 0       # d-1 TSO incomplete
        x = torch.cat([h, FUT[d][:, None]], 1).permute(0, 2, 1, 3)                       # (Bd,9,L+1,nf)
        dl = d[:, None] - lags[None]
        pc = torch.stack([CSg[dl], CBg[dl]], 2)                                          # (Bd,3,2,48,K)
        return x, WX[d], CAL[d], pc, DF[d]

    base_s = torch.from_numpy(np.nanmean(CS[Fd.tr[CAV[Fd.tr]]], (0, 1))).to(dev)
    base_b = torch.from_numpy(np.nanmean(CB[Fd.tr[CAV[Fd.tr]]], (0, 1))).to(dev)
    torch.manual_seed(seed); np.random.seed(seed)
    net = Net(TOK.shape[-1], c, base_s, base_b, ps).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    Gt = torch.from_numpy(GRID).to(dev)

    def predict(o):
        if c["head"] == "bb": return (o["area"] * ps + pm) * o["scale"], None
        return o["area"], o["sys"]

    def lossf(o, d):
        y = Y[d]
        if c["head"] == "bb": return (((o["area"] * ps + pm) * o["scale"] - y).abs() / ps).mean()
        L = ((o["area"] - y).abs() / ps).mean()                                         # area price (spread head)
        if c["lam_p"] > 0:
            ys = YS[d]; L = L + c["lam_p"] * (((o["sys"] - ys).abs() + (o["sys_soft"] - ys).abs()) / ps).mean()
        if c["lam_c"] > 0:
            m = CAVg[d].float()[:, None, None]
            Sg, Dg = (to_grid(o["Sv"], o["P"], Gt), to_grid(o["Dv"], o["P"], Gt)) if c["warp"] and not c["cin"] else (o["Sv"], o["Dv"])
            lc = (((Sg - CSg[d]).abs() + (Dg - CBg[d]).abs()) * m).sum() / (2 * m.sum() * S * K).clamp(min=1)
            L = L + c["lam_c"] * lc
        return L

    trD, vaD, teD = [torch.as_tensor(x, device=dev) for x in (tr, va, Fd.test)]
    g = torch.Generator(device=dev); g.manual_seed(seed)

    def evaluate(days):
        net.eval(); outs = []
        with torch.no_grad():
            for i in range(0, len(days), 64):
                d = days[i:i + 64]; o = net(*batch(d)); p, sp = predict(o)
                r = dict(area=p)
                if sp is not None: r.update(sys=sp, Sv=o["Sv"], Dv=o["Dv"], P=o["P"])
                outs.append(r)
        return {k: torch.cat([r[k] for r in outs]) for k in outs[0]}

    best, state, bad, ep = 1e9, None, 0, 0
    for ep in range(args.max_ep):
        net.train(); perm = trD[torch.randperm(len(trD), device=dev, generator=g)]
        for i in range(0, len(perm), args.bs):
            d = perm[i:i + args.bs]; opt.zero_grad(); l = lossf(net(*batch(d)), d); l.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        v = (evaluate(vaD)["area"] - Y[vaD]).abs().mean().item()
        sched.step(v)
        if args.verbose: print(f"    ep {ep} val {v:.3f} {time.time() - t1:.0f}s", flush=True)
        if v < best - 1e-4: best, bad, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 10: break
    net.load_state_dict(state)
    r = evaluate(teD); p = r["area"].cpu().numpy()
    extra = {"gamma": np.array(float(net.gam))} if c.get("lvl") else {}
    if "sys" in r:
        extra["sys"] = r["sys"].cpu().numpy()
        Sg, Dg = (to_grid(r["Sv"], r["P"], Gt), to_grid(r["Dv"], r["P"], Gt)) if c["warp"] and not c["cin"] else (r["Sv"], r["Dv"])
        extra["S"], extra["D"] = Sg.cpu().numpy(), Dg.cpu().numpy()
        if c["warp"]: extra["m"] = ((r["P"][:, -1] - KNEE) / (200.0 - KNEE)).cpu().numpy()
        extra["fuel_e"] = Fn.softplus(net.fw).detach().cpu().numpy()
    if chunk is not None:
        n = chunk[1] - chunk[0]; return p[:n], {k: v[:n] if v.ndim and len(v) == len(p) else v for k, v in extra.items()}, best, ep + 1
    return p, extra, best, ep + 1


def save(fe, tag, seed, p, extra, rec):
    np.save(os.path.join(OUT, f"{fe}_{tag}_s{seed}.npy"), p.astype(np.float32))
    if "sys" in extra:
        np.savez_compressed(os.path.join(OUT, f"{fe}_{tag}_s{seed}_curve.npz"), sys=extra["sys"].astype(np.float32),
                            S=extra["S"].astype(np.float16), D=extra["D"].astype(np.float16), fuel_e=extra["fuel_e"],
                            **({"m": extra["m"]} if "m" in extra else {}))
    if "gamma" in extra: rec.update(gamma=round(float(extra["gamma"]), 3))
    Fd = Fold(B, fe); y = B.AP[Fd.test]; rec.update(test_mae=round(float(np.abs(y - p).mean()), 4))
    if "sys" in extra: rec.update(test_sys_mae=round(float(np.abs(B.SP[Fd.test] - extra["sys"]).mean()), 4))
    with open(os.path.join(OUT, "log.jsonl"), "a") as f: f.write(json.dumps(rec) + "\n")
    print(rec, flush=True)


for fe in args.folds:
    for mn in args.models:
        for s in args.seeds:
            tag = mn if not args.refit else f"{mn}_r{args.refit}"
            if os.path.exists(os.path.join(OUT, f"{fe}_{tag}_s{s}.npy")): continue
            try: os.close(os.open(os.path.join(OUT, f"{fe}_{tag}_s{s}.lock"), os.O_CREAT | os.O_EXCL))   # several workers share a task list
            except FileExistsError: continue
            t1 = time.time()
            if not args.refit:
                p, ex, v, ne = run(fe, mn, s)
                save(fe, tag, s, p, ex, dict(fold=fe, model=tag, seed=s, val_mae=round(v, 4), epochs=ne, sec=round(time.time() - t1)))
                continue
            ps_, exs, vs = [], [], []
            for i0 in range(0, N_TEST, args.refit):
                p, ex, v, ne = run(fe, mn, s, (i0, min(i0 + args.refit, N_TEST))); ps_.append(p); exs.append(ex); vs.append(v)
                print(f"  {fe} {tag} s{s} chunk {i0} val {v:.3f} ep {ne} {time.time() - t1:.0f}s", flush=True)
            ex = {k: np.concatenate([e[k] for e in exs]) for k in exs[0] if k not in ("fuel_e", "gamma")}
            for k in ("fuel_e", "gamma"):
                if k in exs[-1]: ex[k] = exs[-1][k]
            save(fe, tag, s, np.concatenate(ps_), ex, dict(fold=fe, model=tag, seed=s, val_mae=round(float(np.mean(vs)), 4), sec=round(time.time() - t1)))
print(f"ALL DONE {time.time() - t0:.0f}s", flush=True)
