# -*- coding: utf-8 -*-
"""跨年份滚动回测：Transformer（日 token），可选基本面特征。GPU/CPU 均可。
python run_xp_tf.py --folds 2022-12-05 2023-12-05 --cfgs base lag lag_hjks oracle --seeds 0 1 2 [--device cuda]
  base     : 价格 + 天气（目标日天气 = ERA5 实况）
  lag      : + 需给实绩（历史窗口；d-1 日不完整而屏蔽；目标日无）
  lag_hjks : lag + HJKS 已公告停机（历史与目标日）
  oracle   : 需给实绩与 HJKS 全部含目标日实际值（上限）
输出 out/{fold}_{cfg}_s{seed}.npy（测试期预测 365×9×48）与 out/log.jsonl"""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn
from xpdata import Base, Fold, NA, S, LOOK, N_TEST
from runlog import record

ap = argparse.ArgumentParser()
ap.add_argument("--folds", nargs="+", required=True); ap.add_argument("--cfgs", nargs="+", required=True)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); ap.add_argument("--device", default="cuda")
ap.add_argument("--threads", type=int, default=4); ap.add_argument("--out", default="out")
ap.add_argument("--refit", type=int, default=0, help="测试期内每 N 天用截至当天的全部数据重训（0 = 不重训）")
ap.add_argument("--max-ep", type=int, default=80)
ap.add_argument("--ytr", type=float, default=0.0, help="目标的 asinh 变换强度 c：训练 asinh(c·z)/c，预测时反变换（0 = 不变换）")
ap.add_argument("--win", type=float, default=0.0, help="只用最近 N 年训练（校准窗口；0 = 全部）")
ap.add_argument("--fnorm", action="store_true", help="燃料标准化：价格除以 LNG 机组燃料成本指数（海关 LNG 进口价，前一日可得），预测比值后乘回")
ap.add_argument("--sg", type=int, default=0, help="分时段模型：每 K 个时段一个模型（1 = 48 个模型；0 = 一个模型输出 48 个）")
ap.add_argument("--hiw", type=float, default=0.0, help="高价加权（仿 Chen 2026）：实际价格 >hithr 的局部极大点附近权重升到 hiw，高斯平滑（sigma=hisig 个时段，截断 ±3σ）；0 = 不加权")
ap.add_argument("--hithr", type=float, default=15.0); ap.add_argument("--hisig", type=float, default=1.5)
ap.add_argument("--drop", nargs="*", default=[], help="特征组消融：price(区域价历史) sp(系统价) vol(成交量) wx(天气，历史+目标日) wxf(只去掉目标日天气) cal(日历)")
ap.add_argument("--arch", default="", help='E58 结构超参（JSON）：{"look":14,"d":192,"layers":2,"heads":4,"ff":4,"drop":0.156,"lr":0.0024,"wd":3.7e-5,"bs":256}')
ap.add_argument("--atag", default="", help="与 --arch 一起使用的文件名后缀，如 h1")
ap.add_argument("--skip", action="store_true", help="E56 直连：输出 = 前一日同区同时段价格（变换后尺度）+ TF 修正（仿开放基准上的修复）")
ap.add_argument("--loww", type=float, default=0.0, help="E98 低价加权：实际价格 ≤1 円的样本权重 = loww（可与 --hiw 相乘）；0 = 不加权")
ap.add_argument("--regime", action="store_true", help="E98 状态混合头：低(≤1)/普通/高(≥30) 概率 × 各状态条件值（原价尺度）；损失 = CE·lc + 条件 MSE + 混合 MAE·lp")
ap.add_argument("--lc", type=float, default=1.0); ap.add_argument("--lp", type=float, default=1.0)
ap.add_argument("--gidx", type=int, nargs="*", default=None, help="只训练这些组（并行拆分用），结果存为分组文件")
args = ap.parse_args()
import json as _json
AR = dict(look=LOOK, d=64, layers=2, heads=4, ff=2, drop=0.1, lr=1e-3, wd=1e-3, bs=512); AR.update(_json.loads(args.arch) if args.arch else {})
if AR["look"] > LOOK: raise SystemExit("look 不能超过 xpdata.LOOK（训练起点按 LOOK 设定）")
LOOK = AR["look"]
dev = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
torch.set_num_threads(args.threads)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.out); os.makedirs(OUT, exist_ok=True)
t0 = time.time(); B = Base(); print(f"data loaded {time.time() - t0:.0f}s, device={dev}", flush=True)
AP0 = B.AP.copy(); CF = np.ones(B.D)                     # AP0 = 原始价格（评价用）
if args.fnorm:                                            # LNG 联合循环燃料成本 ∝ LNG 价格（円/t）/ 热值 / 效率；以中位数归一
    CF = np.exp(B.FUEL[:, 6]); CF = CF / np.median(CF)
    B.AP = B.AP / CF[:, None, None]; B.SP = B.SP / CF[:, None]
    print("fnorm CF range", CF.min().round(3), CF.max().round(3), flush=True)


def hi_weights(P, W, thr, sig):
    """P: (D, NA, S) 原始价格 → 权重 (D, NA, S)。每个区域把天连起来看成连续序列，找 >thr 的局部极大点。"""
    D_, A_, S_ = P.shape; x = P.transpose(1, 0, 2).reshape(A_, -1); g = np.zeros_like(x)
    pk = (x > thr) & (x >= np.roll(x, 1, 1)) & (x > np.roll(x, -1, 1)); pk[:, 0] = pk[:, -1] = False
    R = int(np.ceil(3 * sig))
    for k in range(-R, R + 1):
        g = np.maximum(g, np.roll(pk, k, 1) * np.exp(-k * k / (2 * sig * sig)))
    return (1 + (W - 1) * g).reshape(A_, D_, S_).transpose(1, 0, 2)
WT = None
if args.hiw:
    WT = hi_weights(AP0, args.hiw, args.hithr, args.hisig)
    print("hiw weight mean", WT.mean().round(3), "share>1.5", (WT > 1.5).mean().round(3), flush=True)
if args.loww:
    LW = np.where(AP0 <= 1.0, args.loww, 1.0); WT = LW if WT is None else WT * LW
    print("loww share<=1", float((AP0 <= 1.0).mean()).__round__(4), flush=True)
if args.regime and (args.skip or args.sg or args.fnorm): raise SystemExit("--regime 不与 --skip/--sg/--fnorm 同用")


QS = np.array([0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.98]); QMED = 4   # 分位数输出（cfg 以 _q 结尾时）


FLAGS = ("fuel", "ic", "icd", "q", "st", "nb")
NB = [[1], [0, 2], [1, 3], [2, 4, 5], [3, 5], [3, 4, 6, 7], [5, 7, 8], [5, 6], [6]]   # 相邻区域（连系线拓扑）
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
    if "st" in fl:                                                  # 结构曲线平移模型（struct_curve_fc NOOCC，样本外，2023-06 起）的目标日预测：D−1 08:30 已可得
        zs = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "struct_tok.npz")); ci = {c: k for k, c in enumerate(zs["cols"])}
        mp = {d: k for k, d in enumerate(zs["dates"])}; SFr = np.full((D, S, len(ci)), np.nan, np.float32)
        for k, d in enumerate(np.datetime_as_string(np.asarray(B.dates, dtype="datetime64[D]"))):
            if d in mp: SFr[k] = zs["F"][mp[d]]
        av = np.isfinite(SFr[:, 0, 0]).astype(np.float32)
        if os.environ.get("XP_STSET") == "p":                       # 精简版：只给结构价格（48 维）+ 可用标志
            X = np.concatenate([sc(SFr[..., ci["P_struct"]]), av[:, None]], -1)
        else:
            X = np.concatenate([sc(SFr[..., ci["P_struct"]]), sc(SFr[..., ci["P_buy"]]), SFr[..., ci["slope"]], SFr[..., ci["P30"]],
                                SFr[..., ci["dB12"]] / 3000, SFr[..., ci["dS12"]] / 3000, av[:, None]], -1)
        parts += [np.repeat(np.nan_to_num(X)[:, None], NA, 1)]
        print("struct tokens: 可用天数", int(av.sum()), flush=True)
    nbp = None
    if "nb" in fl:                                                  # G5：相邻区域平均价格（历史）+ 相邻区域平均天气（历史 / 目标日）
        nbp = sum(p.shape[-1] for p in parts)
        AP_ = sc(B.AP); WN_ = Fd.WN.reshape(D, NA, 72)
        parts += [np.stack([AP_[:, n].mean(1) for n in NB], 1), np.stack([WN_[:, n].mean(1) for n in NB], 1)]
    parts += [np.zeros((D, NA, 1)), np.repeat(B.CAL[:, None], NA, 1)]
    TOK = torch.from_numpy(np.concatenate(parts, -1).astype(np.float32))
    FUT = TOK.clone(); FUT[:, :, :3 * S] = 0; FUT[:, :, -13] = 1
    FUT[:, :, 3 * S:3 * S + 72] = torch.from_numpy(Fd.WTN.reshape(D, NA, 72).astype(np.float32))          # 目标日 = 交易时可得的天气
    FUT[:, :, 3 * S + 72:3 * S + 96] = torch.from_numpy(np.repeat(Fd.WTN[:, :, 1].mean(1)[:, None], NA, 1).astype(np.float32))
    if cfg != "oracle" and flen: FUT[:, :, fstart:fstart + flen] = 0
    if nbp is not None:
        WT_ = Fd.WTN.reshape(D, NA, 72)
        FUT[:, :, nbp:nbp + S] = 0
        FUT[:, :, nbp + S:nbp + S + 72] = torch.from_numpy(np.stack([WT_[:, n].mean(1) for n in NB], 1).astype(np.float32))
    nc = B.CAL.shape[1]; G = dict(price=[(0, S)], sp=[(S, 2 * S)], vol=[(2 * S, 3 * S)], wx=[(3 * S, 3 * S + 96)], cal=[(TOK.shape[-1] - nc, TOK.shape[-1])])
    for k in args.drop:
        if k == "wxf": FUT[:, :, 3 * S:3 * S + 96] = 0; continue
        for i0, i1 in G[k]: TOK[:, :, i0:i1] = 0; FUT[:, :, i0:i1] = 0
    return TOK.to(dev), FUT.to(dev), fstart, flen


class DayTransformer(nn.Module):
    def __init__(s, nf, d=None, heads=None, layers=None, drop=None, nout=S):
        d = d or AR["d"]; heads = heads or AR["heads"]; layers = layers or AR["layers"]; drop = AR["drop"] if drop is None else drop
        super().__init__()
        s.inp = nn.Linear(nf, d); s.area = nn.Embedding(NA, d); s.pos = nn.Parameter(torch.randn(1, LOOK + 1, d) * 0.02)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, AR["ff"] * d, drop, batch_first=True, norm_first=True),
                                      layers, enable_nested_tensor=False)
        s.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, nout))
    def forward(s, x, a):
        if isinstance(x, tuple):                                    # --skip：加上前一日同时段（变换后尺度）
            return s.out(s.enc(s.inp(x[0]) + s.pos + s.area(a)[:, None])[:, -1]) + x[1]
        return s.out(s.enc(s.inp(x) + s.pos + s.area(a)[:, None])[:, -1])


def run(fold_end, cfg, seed, chunk=None, sl=None):
    """chunk=(i0,i1)：只预测测试期第 i0..i1-1 天，训练用这之前的全部日子（最后 120 天做验证）。
    sl：只训练这些时段（分时段模型），返回 (测试天数, 9, len(sl))。"""
    Fd = Fold(B, fold_end)
    if chunk is not None:
        Fd.shift(chunk[0])
    TOK, FUT, fstart, flen = build(Fd, cfg)
    Z = (B.AP - Fd.pm) / Fd.ps
    if os.environ.get("XP_TARGET") == "sys":                     # 对照实验：每个区域 token 都预测系统价（评价时对 9 区取平均）
        Z = (np.repeat(B.SP[:, None, :], NA, 1) - Fd.pm) / Fd.ps
    if args.ytr: Z = np.arcsinh(args.ytr * Z) / args.ytr
    Y = torch.from_numpy(Z.astype(np.float32)).to(dev)
    inv = (lambda z: np.sinh(args.ytr * z) / args.ytr) if args.ytr else (lambda z: z)
    if args.win: Fd.tr = Fd.tr[Fd.tr >= Fd.tr[-1] - int(365 * args.win)]
    if sl is not None: Y = Y[:, :, list(sl)].contiguous()
    NS = Y.shape[-1]
    off = torch.arange(-LOOK, 0, device=dev)
    mask_cfg, fl = split_cfg(cfg); quant = "q" in fl; nq = len(QS)
    qs = torch.tensor(QS, dtype=torch.float32, device=dev)
    def batch(d, a):
        h = TOK[d[:, None] + off[None, :], a[:, None]]
        if os.environ.get("XP_D1FC"):                               # E114：D−1 当天的天气换成预报（FUT 的天气列），训练与测试一致
            h = h.clone(); h[:, -1, 3 * S:3 * S + 96] = FUT[d - 1, a][:, 3 * S:3 * S + 96]
        if mask_cfg != "oracle" and flen:
            h = h.clone(); h[:, -1, fstart:fstart + flen] = 0
        x = torch.cat([h, FUT[d, a][:, None]], 1)
        if args.skip: x = (x, Y[d - 1, a])
        return x, Y[d, a]
    pair = lambda days: [torch.as_tensor(x.ravel(), device=dev) for x in np.meshgrid(days, np.arange(NA), indexing="ij")]
    trD, trA = pair(Fd.tr); vaD, vaA = pair(Fd.va); teD, teA = pair(Fd.test)
    torch.manual_seed(seed); g = torch.Generator(device=dev); g.manual_seed(seed)
    RG = args.regime; YR = torch.from_numpy(B.AP.astype(np.float32)).to(dev) if RG else None   # 原价（円）
    net = DayTransformer(TOK.shape[-1], nout=NS * nq if quant else (NS * 6 if RG else NS)).to(dev)
    def rg_out(out):
        """(n, NS*6) → 混合预测、状态 logits、各状态条件值（円）。条件值限定在各自区间。"""
        z = out.view(-1, NS, 6); lg = z[..., :3]
        mu = torch.stack([0.01 + 0.99 * torch.sigmoid(z[..., 3]), 1 + 29 * torch.sigmoid(z[..., 4]), 30 + Fd.ps * nn.functional.softplus(z[..., 5])], -1)
        return (torch.softmax(lg, -1) * mu).sum(-1), lg, mu
    opt = torch.optim.AdamW(net.parameters(), lr=AR["lr"], weight_decay=AR["wd"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    def lossf(out, y, w=None, yr=None):
        if RG:
            p, lg, mu = rg_out(out); r = torch.where(yr <= 1, 0, torch.where(yr >= 30, 2, 1))
            sel = mu.gather(-1, r[..., None]).squeeze(-1)
            return (((sel - yr) / Fd.ps) ** 2).mean() + args.lc * nn.functional.cross_entropy(lg.reshape(-1, 3), r.reshape(-1)) + args.lp * ((p - yr).abs() / Fd.ps).mean()
        if not quant: return (out - y).abs().mean() if w is None else ((out - y).abs() * w).sum() / w.sum()
        e = y[:, :, None] - out.view(-1, NS, nq); return torch.maximum(qs * e, (qs - 1) * e).mean() * 2   # pinball×2（中位数时 = MAE）
    med = lambda out: out.view(-1, NS, nq)[:, :, QMED] if quant else out
    best, state, bad, ep = 1e9, None, 0, 0
    xv, yv = batch(vaD, vaA)
    WTt = None if WT is None else torch.from_numpy(WT[:, :, list(sl)] if sl is not None else WT).float().to(dev)
    for ep in range(args.max_ep):
        net.train(); perm = torch.randperm(len(trD), device=dev, generator=g)
        for i in range(0, len(perm), AR["bs"]):
            j = perm[i:i + AR["bs"]]; x, y = batch(trD[j], trA[j])
            opt.zero_grad(); l = lossf(net(x, trA[j]), y, None if WTt is None else WTt[trD[j], trA[j]], YR[trD[j], trA[j]] if RG else None); l.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        net.eval()
        with torch.no_grad():
            if RG: v = float((rg_out(net(xv, vaA))[0] - YR[vaD, vaA]).abs().mean())
            else: v = float(np.abs(inv(med(net(xv, vaA)).cpu().numpy()) - inv(yv.cpu().numpy())).mean()) * Fd.ps    # 早停看原尺度中位数的 MAE
        sched.step(v)
        if v < best - 1e-4: best, bad, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 10: break
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        xt, _ = batch(teD, teA); o = net(xt, teA)
        if quant:
            Qp = inv(np.sort(o.view(-1, S, nq).cpu().numpy(), -1)) * Fd.ps + Fd.pm          # 排序避免分位数交叉
            Qp = Qp.reshape(len(Fd.test), NA, S, nq) * CF[Fd.test][:, None, None, None]
        if RG:
            pr, lg, _ = rg_out(o); p = pr.cpu().numpy().reshape(len(Fd.test), NA, NS)
            RP.append(torch.softmax(lg, -1).cpu().numpy().reshape(len(Fd.test), NA, NS, 3)[: (chunk[1] - chunk[0]) if chunk is not None else None])
        else:
            p = (inv(med(o).cpu().numpy()) * Fd.ps + Fd.pm).reshape(len(Fd.test), NA, NS) * CF[Fd.test][:, None, None]
    if sl is not None:
        return (p[: chunk[1] - chunk[0]] if chunk is not None else p), best
    if chunk is not None:
        if quant: RQ.append(Qp[: chunk[1] - chunk[0]])          # 月重训时也保存分位数
        return p[: chunk[1] - chunk[0]], best
    np.save(os.path.join(OUT, f"{fold_end}_{cfg}{SUF}_s{seed}.npy"), p.astype(np.float32))
    if quant: np.save(os.path.join(OUT, f"{fold_end}_{cfg}{SUF}_s{seed}_Q.npy"), Qp.astype(np.float32))
    y = AP0[Fd.test]; mae = float(np.abs(y - p).mean())
    record(os.path.join(OUT, f"{fold_end}_{cfg}{SUF}_s{seed}.npy"), args, fold=fold_end, cfg=cfg, seed=seed, val_mae=best, test_mae=mae)
    rec = dict(fold=fold_end, cfg=cfg, seed=seed, val_mae=round(best, 4), test_mae=round(mae, 4), epochs=ep + 1, sec=round(time.time() - t1))
    with open(os.path.join(OUT, "log.jsonl"), "a") as f: f.write(json.dumps(rec) + "\n")
    print(rec, flush=True)


RQ = []; RP = []
SUF = (f"_lw{args.loww:g}" if args.loww else "") + ("_rg" + (f"c{args.lc:g}" if args.lc != 1 else "") + (f"p{args.lp:g}" if args.lp != 1 else "") if args.regime else "") + ("_fn" if args.fnorm else "") + (f"_yt{args.ytr:g}" if args.ytr else "") + (f"_w{args.win:g}" if args.win else "")       + (f"_hw{args.hiw:g}" + (f"t{args.hithr:g}" if args.hithr != 15 else "") if args.hiw else "") + ("_d" + "-".join(args.drop) if args.drop else "") + ("_stp" if os.environ.get("XP_STSET") == "p" else "") + ("_sys" if os.environ.get("XP_TARGET") == "sys" else "") + ("_skip" if args.skip else "") + (f"_{args.atag}" if args.atag else "")


def run_sg(fe, cfg, s):
    """分时段模型：每组单独训练；--gidx 指定时只跑这些组并各自存文件。"""
    groups = [list(range(k, min(k + args.sg, S))) for k in range(0, S, args.sg)]
    todo = args.gidx if args.gidx is not None else range(len(groups))
    tag = f"{cfg}_sg{args.sg}" + (f"_r{args.refit}" if args.refit else "")
    for j in todo:
        fn = os.path.join(OUT, f"{fe}_{tag}_g{j}_s{s}.npy")
        if os.path.exists(fn): continue
        t1 = time.time()
        if args.refit:
            p = np.concatenate([run(fe, cfg, s, (i0, min(i0 + args.refit, N_TEST)), groups[j])[0] for i0 in range(0, N_TEST, args.refit)])
        else:
            p = run(fe, cfg, s, None, groups[j])[0]
        np.save(fn, p.astype(np.float32))
        Fd = Fold(B, fe); mae = float(np.abs(AP0[Fd.test][:, :, groups[j]] - p).mean())
        record(fn, args, fold=fe, cfg=tag, group=j, seed=s, test_mae=mae)
        rec = dict(fold=fe, cfg=tag, group=j, seed=s, test_mae=round(mae, 4), sec=round(time.time() - t1))
        with open(os.path.join(OUT, "log_sg.jsonl"), "a") as f: f.write(json.dumps(rec) + "\n")
        print(rec, flush=True)


for fe in args.folds:
    for cfg in args.cfgs:
        for s in args.seeds:
            if args.sg:
                run_sg(fe, cfg, s); continue
            if not args.refit:
                if os.path.exists(os.path.join(OUT, f"{fe}_{cfg}{SUF}_s{s}.npy")): continue
                t1 = time.time(); run(fe, cfg, s); continue
            fn = os.path.join(OUT, f"{fe}_{cfg}{SUF}_r{args.refit}_s{s}.npy")
            if os.path.exists(fn): continue
            t1 = time.time(); parts, vals = [], []; RQ.clear(); RP.clear()
            for i0 in range(0, N_TEST, args.refit):
                p, v = run(fe, cfg, s, (i0, min(i0 + args.refit, N_TEST))); parts.append(p); vals.append(v)
            p = np.concatenate(parts); np.save(fn, p.astype(np.float32))
            if RQ: np.save(fn.replace(".npy", "_Q.npy"), np.concatenate(RQ).astype(np.float32))
            if RP: np.save(fn.replace(".npy", "_P.npy"), np.concatenate(RP).astype(np.float16))   # 状态概率 (365,9,48,3)
            Fd = Fold(B, fe); mae = float(np.abs(AP0[Fd.test] - p).mean())
            record(fn, args, fold=fe, cfg=f"{cfg}_r{args.refit}", seed=s, val_mae=float(np.mean(vals)), test_mae=mae)
            rec = dict(fold=fe, cfg=f"{cfg}_r{args.refit}", seed=s, val_mae=round(float(np.mean(vals)), 4), test_mae=round(mae, 4), sec=round(time.time() - t1))
            with open(os.path.join(OUT, "log.jsonl"), "a") as f: f.write(json.dumps(rec) + "\n")
            print(rec, flush=True)
print(f"ALL DONE {time.time() - t0:.0f}s", flush=True)
