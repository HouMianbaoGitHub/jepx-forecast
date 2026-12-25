# -*- coding: utf-8 -*-
"""Method 4 extended to AREA prices through market-splitting curves ("forecast tomorrow's group bid curves, then clear them").

National part = m4 of run_struct.py (national sell/buy curves predicted as residual on the d-1/d-2/d-7 curves, trained ONLY on
curve volume error, cleared -> system price).
Area part (new): for every (area, slot) predict the bid curve of the split group the area will belong to
(market splitting happens in ~90-97 % of slots since 2022), clear it -> group price = area price.
  base   = softmax mixture of the area's own-group curves of d-1, d-2, d-7 (same slot; when the slot was not split the
           own-group curve IS the national curve; singleton groups publish no curve -> candidate masked) and of the
           predicted national curve, with a learned volume scale, + monotone residual increments (as m4)
  inputs = encoder state of the area + national context, slot, target-day weather, calendar, OCCTO D-2 interconnector free
           capacity (ex ante), past group memberships, past area-system spreads, past own-group curves
  split  = per (area, slot) logit "area price != system price"; area price = group clearing if p>0.5 else national clearing.
Supervision: group-curve volume error on the published group curves (own-group curve = national curve in unsplit slots),
plus a clearing-price loss (soft + hard clearing of the predicted group curve vs the area price) in split slots:
  m5   price loss on all split (area, slot)
  m5v  price loss only where the group published no curve (singleton groups) -> curves elsewhere are volume-only (pure m4 spirit)
  m5p  price loss on all split + national curve also gets price loss (m3c-like)
Information set: issue 08:30 d-1; curves/splitting of delivery days <= d-1; target-day weather = B.WT[d]; OCCTO D-2 IC free capacity.
python struct/run_split.py --folds 2025-12-05 2026-12-05 --models m5 m5v --seeds 0 1 2 [--refit 30]"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn

XP = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, XP)
from xpdata import Base, Fold, NA, S, LOOK, N_TEST

ap = argparse.ArgumentParser()
ap.add_argument("--folds", nargs="+", required=True); ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); ap.add_argument("--device", default="cuda")
ap.add_argument("--threads", type=int, default=4); ap.add_argument("--out", default="out_split")
ap.add_argument("--refit", type=int, default=0); ap.add_argument("--max-ep", type=int, default=80)
ap.add_argument("--bs", type=int, default=32); ap.add_argument("--verbose", action="store_true")
args = ap.parse_args()
dev = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
torch.set_num_threads(args.threads)
if dev.type == "cuda": torch.cuda.set_per_process_memory_fraction(0.15)
OUT = os.path.join(XP, args.out); os.makedirs(OUT, exist_ok=True)
t0 = time.time(); B = Base(); print(f"data loaded {time.time() - t0:.0f}s, device={dev}, weather={B.wkinds}", flush=True)

MODELS = {
    "m5":  dict(pmask="split", nat_p=0),
    "m5v": dict(pmask="nocurve", nat_p=0),
    "m5p": dict(pmask="split", nat_p=1),
}
TAU, VS = 0.03, 1e4

# ---------------- national curves ----------------
z = np.load(os.path.join(XP, "data", "jepx_bidcurves_grid.npz"))
GRID = z["grid"].astype(np.float32); K = len(GRID)
pos = {int(d.strftime("%Y%m%d")): i for i, d in enumerate(B.dates)}
CS = np.full((B.D, S, K), np.nan, np.float32); CB = np.full((B.D, S, K), np.nan, np.float32)
for j, d in enumerate(z["dates"]):
    if int(d) in pos: CS[pos[int(d)]] = z["sell"][j] / VS; CB[pos[int(d)]] = z["buy"][j] / VS
CAV = ~np.isnan(CS).any((1, 2)); CS0, CB0 = np.nan_to_num(CS), np.nan_to_num(CB)
SEL_P = [0.01, 5, 8, 10, 12, 15, 20, 30, 50]; BUY_P = [0.01, 10, 15, 20, 30, 50]
gi = lambda ps: [int(np.argmin(np.abs(GRID - p))) for p in ps]
CTOK = np.concatenate([CS0[:, :, gi(SEL_P)], CB0[:, :, gi(BUY_P)]], -1).reshape(B.D, -1) - 3.5
CTOK[~CAV] = 0

# ---------------- split-group curves ----------------
zs = np.load(os.path.join(XP, "data", "jepx_splitcurves_grid.npz"))
GID = np.full((B.D, S, NA), -2, np.int16); NSP = np.zeros((B.D, S), np.int16)
OCS = np.full((B.D, S, NA, K), np.nan, np.float32); OCB = OCS.copy()
zg, zn, zgs, zgb = zs["gid"], zs["nsplit"], zs["gsell"], zs["gbuy"]           # load once (npz access decompresses)
for j, d in enumerate(zs["dates"]):
    if int(d) not in pos: continue
    i = pos[int(d)]; GID[i] = zg[j]; NSP[i] = zn[j]
    OCS[i] = zgs[j] / VS; OCB[i] = zgb[j] / VS
del zgs, zgb
SAV = (GID != -2).all((1, 2)) & CAV                                   # split info + national curve available
nosplit = np.broadcast_to((NSP == 1)[:, :, None], GID.shape)          # unsplit slot: own-group curve = national curve
OCS[nosplit] = np.broadcast_to(CS[:, :, None], OCS.shape)[nosplit]; OCB[nosplit] = np.broadcast_to(CB[:, :, None], OCB.shape)[nosplit]
OCM = ~np.isnan(OCS).any(-1) & SAV[:, None, None]                     # own-group curve published
I0 = int(np.argmax(SAV)) - 7                                            # group-curve arrays are kept on the GPU from here on
OCS0, OCB0, OCMs = np.nan_to_num(OCS[I0:]), np.nan_to_num(OCB[I0:]), OCM[I0:]
del OCS, OCB
SPL = (np.abs(B.AP.transpose(0, 2, 1) - B.SP[:, :, None]) >= 0.01)    # (D,48,9) label: area price differs from system price
SLOTSPLIT = NSP > 1                                                   # slot split per splitting file
# past group structure: co-membership vector (9) + group size, per area
COM = (GID[..., :, None] == GID[..., None, :]).astype(np.float32)     # (D,48,9,9)
COM[~SAV] = 0
GSZ = COM.sum(-1, keepdims=True) / 9.0
# OCCTO D-2 interconnector free capacity (ex ante for d): per slot bin = slot // 6
icc = __import__("pandas").read_csv(os.path.join(XP, "data", "occto", "ic_features.csv.gz"), index_col=0, parse_dates=True)
lines = sorted({c.split("|")[1] for c in icc.columns})
icv = icc.reindex(B.dates)
ICS = np.zeros((B.D, S, 3 * len(lines)), np.float32)
for li, ln in enumerate(lines):
    for k, kind in enumerate(["free_f", "free_r"]):
        a = icv[[f"{kind}|{ln}|b{b}" for b in range(8)]].values             # (D,8)
        ICS[:, :, 2 * li + k] = a[:, np.arange(S) // 6]
    ICS[:, :, 2 * len(lines) + li] = icv[f"work|{ln}"].values[:, None]
ICS = np.nan_to_num(ICS, nan=1.0)
print(f"curves: national {CAV.sum()} days, split info {SAV.sum()} days, split share {SLOTSPLIT[SAV].mean():.3f}, K={K}", flush=True)


def build(Fd):
    D = B.D; sc = lambda x: np.arcsinh((x - Fd.pm) / Fd.ps)
    parts = [sc(B.AP), np.repeat(sc(B.SP)[:, None], NA, 1), np.repeat(((B.V - Fd.vm) / Fd.vs)[:, None], NA, 1),
             Fd.WN.reshape(D, NA, 72), np.repeat(Fd.WN[:, :, 1].mean(1)[:, None], NA, 1)]
    fstart = sum(p.shape[-1] for p in parts); flen = 144 + 24
    parts += [Fd.FN.reshape(D, NA, -1), np.repeat(Fd.NATN[:, None], NA, 1), B.HJ_known / 3.0]
    parts += [np.repeat(Fd.FUELN[:, None], NA, 1)]
    cstart = sum(p.shape[-1] for p in parts)
    parts += [np.repeat(np.concatenate([CTOK, CAV[:, None].astype(float)], 1)[:, None], NA, 1)]; clen = CTOK.shape[1] + 1
    parts += [np.zeros((D, NA, 1)), np.repeat(B.CAL[:, None], NA, 1)]
    TOK = torch.from_numpy(np.concatenate(parts, -1).astype(np.float32))
    FUT = TOK.clone(); FUT[:, :, :3 * S] = 0; FUT[:, :, -13] = 1
    FUT[:, :, 3 * S:3 * S + 72] = torch.from_numpy(Fd.WTN.reshape(D, NA, 72).astype(np.float32))
    FUT[:, :, 3 * S + 72:3 * S + 96] = torch.from_numpy(np.repeat(Fd.WTN[:, :, 1].mean(1)[:, None], NA, 1).astype(np.float32))
    FUT[:, :, fstart:fstart + flen] = 0
    FUT[:, :, cstart:cstart + clen] = 0
    return TOK.to(dev), FUT.to(dev), fstart, flen


def isp(x): return x + torch.log(-torch.expm1(-x))


def clear(Sv, Dv, P, tau=TAU):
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


def incs(sv, bv):
    """cumulative sell (nondecreasing) / buy (nonincreasing) -> positive increments"""
    i_s = torch.cat([sv[..., :1], (sv[..., 1:] - sv[..., :-1]).clamp(min=0)], -1) + 1e-4
    d_b = torch.cat([bv[..., :1], (bv[..., :-1] - bv[..., 1:]).clamp(min=0)], -1) + 1e-4
    return i_s, d_b


def curves(i_s, d_b):
    Sv = i_s.cumsum(-1); Dv = torch.cat([d_b[..., :1], d_b[..., :1] - d_b[..., 1:].cumsum(-1)], -1)
    return Sv, Dv


NIC = ICS.shape[-1]


class Net(nn.Module):
    def __init__(s, nf, c, ps=1.0, d=64, heads=4, layers=2, drop=0.1):
        super().__init__()
        s.c = c; s.ps = ps
        s.inp = nn.Linear(nf, d); s.area = nn.Embedding(NA, d); s.pos = nn.Parameter(torch.randn(1, LOOK + 1, d) * 0.02)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True, norm_first=True),
                                      layers, enable_nested_tensor=False)
        s.norm = nn.LayerNorm(d)
        s.nat = nn.Sequential(nn.Linear(NA * d, d), nn.GELU())
        s.slot = nn.Embedding(S, 16); s.aemb = nn.Embedding(NA, 8)
        nctx = d + 16 + 27 + 12 + 6 * K + NIC
        s.mlp = nn.Sequential(nn.Linear(nctx, 192), nn.GELU(), nn.Dropout(drop), nn.Linear(192, 192), nn.GELU())
        s.cout = nn.Linear(192, 2 * K + 3); nn.init.normal_(s.cout.weight, std=1e-3); nn.init.zeros_(s.cout.bias)
        gctx = 2 * d + 8 + 16 + 27 + 12 + NIC + 3 * 10 + 3 + 3 + 6 * K + 1
        s.gmlp = nn.Sequential(nn.Linear(gctx, 256), nn.GELU(), nn.Dropout(drop), nn.Linear(256, 192), nn.GELU())
        s.gout = nn.Linear(192, 2 * K + 4 + 2 + 1); nn.init.normal_(s.gout.weight, std=1e-3); nn.init.zeros_(s.gout.bias)
        with torch.no_grad(): s.gout.bias[2 * K + 3] = -2.0; s.gout.bias[-1] = 2.0      # national candidate down-weighted; split prior ~0.9
        s.register_buffer("grid", torch.from_numpy(GRID))

    def forward(s, x, wx, cal, ic, pc, po, pom, pcom, psp):
        """x (Bd,9,L+1,nf); wx (Bd,48,27); cal (Bd,12); ic (Bd,48,NIC); pc (Bd,3,2,48,K) past national curves (lags 1,2,7);
        po (Bd,3,2,48,9,K) past own-group curves; pom (Bd,3,48,9) availability; pcom (Bd,3,48,9,10) co-membership+size;
        psp (Bd,3,48,9) past area-system spread (scaled)"""
        Bd = x.shape[0]; a = torch.arange(NA, device=x.device).repeat(Bd)
        h = s.enc(s.inp(x.flatten(0, 1)) + s.pos + s.area(a)[:, None])[:, -1]
        h = s.norm(h).view(Bd, NA, -1)
        n = s.nat(h.flatten(1))
        # ---- national curve (m4) ----
        ctx = [n[:, None].expand(-1, S, -1), s.slot.weight[None].expand(Bd, -1, -1), wx, cal[:, None].expand(-1, S, -1),
               pc.permute(0, 3, 1, 2, 4).reshape(Bd, S, -1) - 3.5, ic]
        o = s.cout(s.mlp(torch.cat(ctx, -1)))
        w = torch.softmax(o[..., 2 * K:], -1)
        bs = (w[..., :, None] * pc[:, :, 0].permute(0, 2, 1, 3)).sum(2); bb = (w[..., :, None] * pc[:, :, 1].permute(0, 2, 1, 3)).sum(2)
        i_s, d_b = incs(bs, bb)
        i_s = Fn.softplus(isp(i_s) + o[..., :K]); d_b = Fn.softplus(isp(d_b) + o[..., K:2 * K])
        Sv, Dv = curves(i_s, d_b)
        P = s.grid.expand(Bd, S, K)
        ph, psoft = clear(Sv, Dv, P)
        # ---- group curves per (area, slot) ----   tensors (Bd,9,48,...)
        E = lambda t: t[:, None].expand(-1, NA, *([-1] * (t.dim() - 1)))
        lph = torch.log1p(ph.clamp(min=0)).detach()
        pmk_ = pom.permute(0, 3, 2, 1)                                          # (Bd,9,48,3)
        g = [n[:, None, None].expand(-1, NA, S, -1), h[:, :, None].expand(-1, -1, S, -1),
             s.aemb.weight[None, :, None].expand(Bd, -1, S, -1), s.slot.weight[None, None].expand(Bd, NA, -1, -1),
             E(wx), cal[:, None, None].expand(-1, NA, S, -1), E(ic),
             pcom.permute(0, 3, 2, 1, 4).reshape(Bd, NA, S, -1),                 # (Bd,9,48,30)
             psp.permute(0, 3, 2, 1), pmk_.float(),
             ((po.permute(0, 4, 3, 1, 2, 5) - 2.0) * pmk_[..., None, None].float()).reshape(Bd, NA, S, -1)]
        g.append(lph[:, None, :, None].expand(-1, NA, -1, -1))
        og = s.gout(s.gmlp(torch.cat(g, -1)))                                   # (Bd,9,48,2K+7)
        # candidates: own-group curves lag 1,2,7 (masked if unpublished) + predicted national (detached)
        cs = torch.cat([po[:, :, 0].permute(0, 3, 2, 1, 4), Sv.detach()[:, None, :, None].expand(-1, NA, -1, -1, -1)], 3)  # (Bd,9,48,4,K)
        cb = torch.cat([po[:, :, 1].permute(0, 3, 2, 1, 4), Dv.detach()[:, None, :, None].expand(-1, NA, -1, -1, -1)], 3)
        msk = torch.cat([pom.permute(0, 3, 2, 1), torch.ones(Bd, NA, S, 1, dtype=torch.bool, device=x.device)], -1)
        lw = og[..., 2 * K:2 * K + 4].masked_fill(~msk, -1e4); wg = torch.softmax(lw, -1)
        gs, gb = incs(cs, cb)
        gs = (wg[..., None] * gs).sum(3) * torch.exp(og[..., 2 * K + 4:2 * K + 5]); gb = (wg[..., None] * gb).sum(3) * torch.exp(og[..., 2 * K + 5:2 * K + 6])
        gs = Fn.softplus(isp(gs) + og[..., :K]); gb = Fn.softplus(isp(gb) + og[..., K:2 * K])
        GSv, GDv = curves(gs, gb)
        gph, gps = clear(GSv, GDv, s.grid.expand(Bd, NA, S, K))
        logit = og[..., -1]
        area = torch.where(logit > 0, gph, ph.detach()[:, None].expand(-1, NA, -1) if not s.c["nat_p"] else ph[:, None].expand(-1, NA, -1))
        return dict(sys=ph, sys_soft=psoft, Sv=Sv, Dv=Dv, gp=gph, gps=gps, GS=GSv, GD=GDv, logit=logit, area=area)


def run(fold_end, mname, seed, chunk=None):
    c = MODELS[mname]; Fd = Fold(B, fold_end)
    if chunk is not None: Fd.shift(chunk[0])
    TOK, FUT, fstart, flen = build(Fd)
    pm, ps = float(Fd.pm), float(Fd.ps)
    T = lambda a, dt=None: torch.from_numpy(np.ascontiguousarray(a) if dt is None else np.ascontiguousarray(a).astype(dt)).to(dev)
    Y = T(B.AP, np.float32); YS = T(B.SP, np.float32)
    CSg, CBg, CAVg = T(CS0), T(CB0), T(CAV)
    OCSg, OCBg, OCMg = T(OCS0), T(OCB0), T(OCMs)
    COMg = T(np.concatenate([COM, GSZ], -1))                                 # (D,48,9,10)
    SPg = T(SPL); SAVg = T(SAV)
    SPR = T(np.arcsinh((B.AP.transpose(0, 2, 1) - B.SP[:, :, None]) / ps), np.float32)   # (D,48,9)
    ICg = T((ICS - ICS[Fd.tr].mean(0).mean(0)) / (ICS[Fd.tr].std((0, 1)) + 1e-3), np.float32)
    hr = np.arange(S) // 2
    WX = T(Fd.WTN[:, :, :, hr].transpose(0, 3, 1, 2).reshape(B.D, S, 27), np.float32)
    CAL = T(B.CAL, np.float32)
    ok = lambda d: SAV[d - 7:d].all() and CAV[d - LOOK:d].all()
    tr = np.array([d for d in Fd.tr if ok(d)]); va = Fd.va
    off = torch.arange(-LOOK, 0, device=dev); lags = torch.tensor([1, 2, 7], device=dev)

    def batch(d):
        h = TOK[d[:, None] + off[None]].clone(); h[:, -1, :, fstart:fstart + flen] = 0
        x = torch.cat([h, FUT[d][:, None]], 1).permute(0, 2, 1, 3)
        dl = d[:, None] - lags[None]
        pc = torch.stack([CSg[dl], CBg[dl]], 2)
        po = torch.stack([OCSg[dl - I0], OCBg[dl - I0]], 2)                              # (Bd,3,2,48,9,K)
        pom = OCMg[dl - I0]                                                        # (Bd,3,48,9)
        return x, WX[d], CAL[d], ICg[d], pc, po, pom, COMg[dl], SPR[dl]

    torch.manual_seed(seed); np.random.seed(seed)
    net = Net(TOK.shape[-1], c, ps).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)

    def lossf(o, d):
        m = (CAVg[d] & SAVg[d]).float()[:, None, None]
        L = (((o["Sv"] - CSg[d]).abs() + (o["Dv"] - CBg[d]).abs()) * m).sum() / (2 * m.sum() * S * K).clamp(min=1)
        if c["nat_p"]:
            ys = YS[d]; L = L + (((o["sys"] - ys).abs() + (o["sys_soft"] - ys).abs()) / ps).mean()
        om = OCMg[d - I0].permute(0, 2, 1).float()                                 # (Bd,9,48)
        GSt, GBt = OCSg[d - I0].permute(0, 2, 1, 3), OCBg[d - I0].permute(0, 2, 1, 3)
        L = L + (((o["GS"] - GSt).abs() + (o["GD"] - GBt).abs()).mean(-1) * om).sum() / (2 * om.sum()).clamp(min=1)
        spl = SPg[d].permute(0, 2, 1) & SAVg[d][:, None, None]
        pmk = spl if c["pmask"] == "split" else spl & ~OCMg[d - I0].permute(0, 2, 1)
        pmk = pmk.float(); yt = Y[d]
        L = L + (((o["gp"] - yt).abs() + (o["gps"] - yt).abs()) / ps * pmk).sum() / pmk.sum().clamp(min=1)
        L = L + 0.2 * Fn.binary_cross_entropy_with_logits(o["logit"], spl.float())
        return L

    trD, vaD, teD = [torch.as_tensor(x, device=dev) for x in (tr, va, Fd.test)]
    g = torch.Generator(device=dev); g.manual_seed(seed)

    def evaluate(days, full=False):
        net.eval(); outs = []
        with torch.no_grad():
            for i in range(0, len(days), 32):
                d = days[i:i + 32]; o = net(*batch(d))
                r = dict(area=o["area"], sys=o["sys"], gp=o["gp"], prob=torch.sigmoid(o["logit"]))
                if full:
                    om = OCMg[d - I0].permute(0, 2, 1); GSt, GBt = OCSg[d - I0].permute(0, 2, 1, 3), OCBg[d - I0].permute(0, 2, 1, 3)
                    l1 = OCMg[d - 1 - I0].permute(0, 2, 1) & om
                    e_m = ((o["GS"] - GSt).abs() + (o["GD"] - GBt).abs()).mean(-1)
                    e_p = ((OCSg[d - 1 - I0].permute(0, 2, 1, 3) - GSt).abs() + (OCBg[d - 1 - I0].permute(0, 2, 1, 3) - GBt).abs()).mean(-1)
                    r.update(cm=(e_m * l1).sum()[None], cp=(e_p * l1).sum()[None], cn=l1.sum()[None].float())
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
    r = evaluate(teD, full=True)
    ex = {k: r[k].cpu().numpy() for k in ("sys", "gp", "prob")}
    ex["cdiag"] = np.array([r["cm"].sum().item(), r["cp"].sum().item(), r["cn"].sum().item()])
    p = r["area"].cpu().numpy()
    if chunk is not None:
        n = chunk[1] - chunk[0]; return p[:n], {k: (v[:n] if k != "cdiag" else v) for k, v in ex.items()}, best, ep + 1
    return p, ex, best, ep + 1


def save(fe, tag, seed, p, ex, rec):
    np.save(os.path.join(OUT, f"{fe}_{tag}_s{seed}.npy"), p.astype(np.float32))
    np.savez_compressed(os.path.join(OUT, f"{fe}_{tag}_s{seed}_split.npz"), sys=ex["sys"].astype(np.float32),
                        gp=ex["gp"].astype(np.float32), prob=ex["prob"].astype(np.float16), cdiag=ex["cdiag"])
    Fd = Fold(B, fe); y = B.AP[Fd.test]
    cd = ex["cdiag"]
    rec.update(test_mae=round(float(np.abs(y - p).mean()), 4), test_sys_mae=round(float(np.abs(B.SP[Fd.test] - ex["sys"]).mean()), 4),
               test_gp_mae=round(float(np.abs(y - ex["gp"]).mean()), 4),
               grp_curve_err_model=round(float(cd[0] / max(cd[2], 1) * 10), 4), grp_curve_err_dm1=round(float(cd[1] / max(cd[2], 1) * 10), 4))
    with open(os.path.join(OUT, "log.jsonl"), "a") as f: f.write(json.dumps(rec) + "\n")
    print(rec, flush=True)


for fe in args.folds:
    for mn in args.models:
        for s in args.seeds:
            tag = mn if not args.refit else f"{mn}_r{args.refit}"
            if os.path.exists(os.path.join(OUT, f"{fe}_{tag}_s{s}.npy")): continue
            try: os.close(os.open(os.path.join(OUT, f"{fe}_{tag}_s{s}.lock"), os.O_CREAT | os.O_EXCL))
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
            ex = {k: np.concatenate([e[k] for e in exs]) for k in ("sys", "gp", "prob")}
            ex["cdiag"] = np.sum([e["cdiag"] for e in exs], 0)
            save(fe, tag, s, np.concatenate(ps_), ex, dict(fold=fe, model=tag, seed=s, val_mae=round(float(np.mean(vs)), 4), sec=round(time.time() - t1)))
print(f"ALL DONE {time.time() - t0:.0f}s", flush=True)
