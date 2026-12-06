"""Transformer：一天 = 一个 token，回看 28 天 + 目标日 token；9 区域共用一个模型。
用法：python run_tf.py price|weather SEED [n_threads]"""
import sys, time, os, numpy as np, torch, torch.nn as nn, warnings
from common import *
warnings.filterwarnings("ignore")

CFG, SEED = sys.argv[1], int(sys.argv[2]); NT = int(sys.argv[3]) if len(sys.argv) > 3 else 4
USE_W = CFG == "weather"
torch.set_num_threads(NT); torch.manual_seed(SEED); np.random.seed(SEED)
tag = f"TF_{CFG}_s{SEED}"
print(info(), "|", tag, flush=True)

tr_mask = np.zeros(D, bool); tr_mask[:tr_days[-1] + 1] = True
pm, ps = AP[tr_mask].mean(), AP[tr_mask].std()
vm, vs = V[tr_mask].mean(), V[tr_mask].std()
sc = lambda x: np.arcsinh((x - pm) / ps)

def build_tokens(Wt):
    """每个 (天, 区域) 一个 token：价格48 + 系统价格48 + 成交量48 + [天气72 + 全国日射24] + 待预测标记1 + 日历12"""
    parts = [sc(AP), np.repeat(sc(SP)[:, None], NA, 1), np.repeat(((V - vm) / vs)[:, None], NA, 1)]
    if USE_W:
        parts += [Wt.reshape(D, NA, 72), np.repeat(Wt[:, :, 1].mean(1)[:, None], NA, 1)]
    parts += [np.zeros((D, NA, 1)), np.repeat(CAL[:, None], NA, 1)]
    return torch.from_numpy(np.concatenate(parts, -1).astype(np.float32))
HIST = build_tokens(WN_ERA)                                 # 历史窗口：过去的天气用实况
NMASK = 3 * S                                               # 目标日 token 里需要置零的价格/成交量部分

def fut_tokens(Wt):
    F = build_tokens(Wt).clone(); F[:, :, :NMASK] = 0; F[:, :, -CAL.shape[1] - 1] = 1; return F
FUT_TRAIN = fut_tokens(WN_ERA)

def batch(days, areas, FUT):
    d = torch.as_tensor(days); a = torch.as_tensor(areas)
    hist = HIST[d[:, None] + torch.arange(-LOOK, 0)[None, :], a[:, None]]
    x = torch.cat([hist, FUT[d, a][:, None]], 1)
    y = torch.from_numpy(((AP[days, areas] - pm) / ps).astype(np.float32))
    return x, a, y

class DayTransformer(nn.Module):
    def __init__(s, nf, d=64, heads=4, layers=2, drop=0.1):
        super().__init__()
        s.inp = nn.Linear(nf, d); s.area = nn.Embedding(NA, d)
        s.pos = nn.Parameter(torch.randn(1, LOOK + 1, d) * 0.02)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True,
                                                                 norm_first=True), layers)
        s.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, S))
    def forward(s, x, a):
        return s.out(s.enc(s.inp(x) + s.pos + s.area(a)[:, None])[:, -1])

def pairs(days):
    dd, aa = np.meshgrid(days, np.arange(NA), indexing="ij"); return dd.ravel(), aa.ravel()
trD, trA = pairs(tr_days); vaD, vaA = pairs(va_days); teD, teA = pairs(test_days)
Xva, Ava, Yva = batch(vaD, vaA, FUT_TRAIN)

net = DayTransformer(HIST.shape[-1])
print(f"参数量 {sum(p.numel() for p in net.parameters()):,}，训练样本 {len(trD):,}", flush=True)
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
lossf = nn.L1Loss(); best, state, bad, BS, PAT, t0 = 1e9, None, 0, 512, 10, time.time()
for ep in range(80):
    net.train(); perm = np.random.permutation(len(trD))
    for i in range(0, len(perm), BS):
        j = perm[i:i + BS]; x, a, y = batch(trD[j], trA[j], FUT_TRAIN)
        opt.zero_grad(); l = lossf(net(x, a), y); l.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    net.eval()
    with torch.no_grad(): v = lossf(net(Xva, Ava), Yva).item() * ps
    sched.step(v)
    print(f"  epoch {ep+1:2d} 验证 MAE {v:.3f} ({time.time()-t0:.0f}s)", flush=True)
    if v < best - 1e-4: best, bad, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
    else:
        bad += 1
        if bad >= PAT: break
net.load_state_dict(state); net.eval()
for src in (["fc", "oracle"] if USE_W else ["none"]):
    Xte, Ate, _ = batch(teD, teA, fut_tokens(target_weather("fc" if src == "fc" else "oracle")))
    with torch.no_grad(): p = (net(Xte, Ate).numpy() * ps + pm).reshape(N_TEST, NA, S)
    np.save(os.path.join(RES, tag + (f"_{src}" if USE_W else "") + ".npy"), p)
torch.save(state, os.path.join(RES, tag + ".pt"))
print(f"DONE {tag} 最佳验证 MAE {best:.3f}", flush=True)
