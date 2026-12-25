# -*- coding: utf-8 -*-
"""Recurrent benchmarks (global over 9 areas, area one-hot), trained once per fold on Fd.tr, early stopping on Fd.va, 3 seeds.
  gru / lstm : sequence of L past daily tokens (d-L..d-1): [area price 48, system price 48, volume 48 (asinh/std),
               area history weather 72 (B.W, actual), national irradiance 24, calendar 12]; the final hidden state is
               concatenated with the target-day vector [B.WT area 72 + national irradiance 24 (day-before forecast),
               calendar d 12, area one-hot 9] -> MLP -> 48 slots. L chosen from {7,14,28} by validation MAE (seed 0).
  cnnlstm    : half-hourly sequence of the last L days (L in {7,14}) with 7 channels [area price, system price, volume,
               temperature, irradiance, wind (area, hourly repeated), national irradiance] -> 2x(Conv1d k5 + ReLU + MaxPool2)
               -> LSTM(128) -> concat target-day vector -> MLP -> 48 (Wang, Mae et al. 2024 style).
  bilstm     : as lstm but bidirectional (final forward + backward hidden states).
  s2s_att    : seq2seq LSTM with attention: encoder LSTM(128) over the half-hourly last L days (same 7 channels as
               cnnlstm); non-autoregressive decoder LSTM over the 48 target slots whose inputs are the known target-day
               covariates per slot (forecast temperature/irradiance/wind of the area + national irradiance at the slot's
               hour, time-of-day sin/cos, calendar, area one-hot); dot-product attention over encoder states -> 1 value/slot.
  vmdlstm / ceemdanlstm : decomposition hybrids. Input = half-hourly last 7 days, channels = modes of the CAUSAL
               per-origin decomposition (run_decomp.py; window d-7..d-1 only) scaled by the training price std, plus the
               asinh price and 4 history weather channels -> LSTM(64) -> concat target-day vector -> MLP -> 48.
               (single network on all modes, rather than one network per mode)
python run_rnn.py --fold 2025-12-05 --model gru|lstm|bilstm|cnnlstm|s2s_att|vmdlstm|ceemdanlstm"""
import argparse, time
import torch, torch.nn as nn
from bench_common import *
from bench_torch import *

ap = argparse.ArgumentParser(); ap.add_argument("--fold", required=True); ap.add_argument("--model", required=True)
ap.add_argument("--refit", type=int, default=0, help="测试期内每 N 天用截至当天的全部数据重训（与 TF 的 --refit 相同；0 = 不重训）。L 仍只在 fold 开始时选一次")
args = ap.parse_args(); fe, M = args.fold, args.model + (f"_r{args.refit}" if args.refit else "")
t0 = time.time(); B = Base(); Fd = Fold(B, fe); pm, ps = Fd.pm, Fd.ps; D = B.D
sc = lambda x: np.arcsinh((x - pm) / ps)
T = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=dev)
Yz = T(sc(B.AP))
APz, SPz, Vz = T(sc(B.AP)), T(sc(B.SP)), T((B.V - Fd.vm) / Fd.vs)          # (D,9,48), (D,48), (D,48)
WN, WTN = T(Fd.WN), T(Fd.WTN)                                                # (D,9,3,24) history actual / target forecast
CAL, EYE = T(B.CAL), torch.eye(9, device=dev)
NATW, NATWT = WN[:, :, 1].mean(1), WTN[:, :, 1].mean(1)                     # (D,24)
TOK = torch.cat([APz, SPz[:, None].expand(-1, 9, -1), Vz[:, None].expand(-1, 9, -1), WN.reshape(D, 9, 72),
                 NATW[:, None].expand(-1, 9, -1), CAL[:, None].expand(-1, 9, -1)], -1)          # (D,9,252)
NTGT = 72 + 24 + 12 + 9


def tgt(d, a): return torch.cat([WTN[d, a].reshape(len(d), 72), NATWT[d], CAL[d], EYE[a]], 1)


def bf_seq(L):
    off = torch.arange(-L, 0, device=dev)
    if not os.environ.get("XP_D1FC"): return lambda d, a: (TOK[d[:, None] + off[None], a[:, None]], tgt(d, a))
    def f(d, a):                                                  # E114：D−1 当天的天气换成预报（08:30 时 D−1 尚未过完）
        h = TOK[d[:, None] + off[None], a[:, None]].clone(); h[:, -1, 3 * S:3 * S + 72] = WTN[d - 1, a].reshape(len(d), 72); h[:, -1, 3 * S + 72:3 * S + 96] = NATWT[d - 1]
        return h, tgt(d, a)
    return f


# half-hourly channels (D, 9, 7, 48)
rep = lambda x: x.repeat_interleave(2, -1)
HH = torch.stack([APz, SPz[:, None].expand(-1, 9, -1), Vz[:, None].expand(-1, 9, -1), rep(WN[:, :, 0]), rep(WN[:, :, 1]),
                  rep(WN[:, :, 2]), rep(NATW)[:, None].expand(-1, 9, -1)], 2)


def bf_hh(L):
    off = torch.arange(-L, 0, device=dev)
    def f(d, a):
        h = HH[d[:, None] + off[None], a[:, None]]                    # (n, L, 7, 48)
        return h.permute(0, 2, 1, 3).reshape(len(d), 7, L * 48), tgt(d, a)
    return f


class RNN(nn.Module):
    def __init__(s, cell, nin=252, h=128):
        super().__init__(); s.bi = cell == "bilstm"
        s.rnn = (nn.GRU if cell == "gru" else nn.LSTM)(nin, h, num_layers=2, batch_first=True, dropout=0.1, bidirectional=s.bi)
        s.head = nn.Sequential(nn.Linear(h * (2 if s.bi else 1) + NTGT, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, S))
    def forward(s, x, t):
        o, hc = s.rnn(x)
        if s.bi:
            hN = hc[0]; f = torch.cat([hN[-2], hN[-1]], 1)
        else: f = o[:, -1]
        return s.head(torch.cat([f, t], 1))


TODS = torch.stack([torch.sin(torch.arange(S, device=dev) * 2 * np.pi / S), torch.cos(torch.arange(S, device=dev) * 2 * np.pi / S)], 1)


class S2SAtt(nn.Module):
    def __init__(s, h=128):
        super().__init__()
        s.enc = nn.LSTM(7, h, batch_first=True); s.dec = nn.LSTM(6 + 12 + 9, h, batch_first=True)
        s.out = nn.Sequential(nn.Linear(2 * h, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(s, x, t, dx):
        e, (hN, cN) = s.enc(x.transpose(1, 2))                # (n, T, h)
        q, _ = s.dec(dx, (hN, cN))                            # (n, 48, h)
        att = torch.softmax(q @ e.transpose(1, 2) / np.sqrt(e.shape[-1]), -1)
        return s.out(torch.cat([q, att @ e], -1))[..., 0]


def bf_s2s(L):
    f0 = bf_hh(L)
    def f(d, a):
        x, t = f0(d, a); n = len(d)
        w = torch.stack([rep(WTN[d, a, 0]), rep(WTN[d, a, 1]), rep(WTN[d, a, 2]), rep(NATWT[d])], -1)     # (n,48,4)
        dx = torch.cat([w, TODS[None].expand(n, -1, -1), CAL[d][:, None].expand(-1, S, -1), EYE[a][:, None].expand(-1, S, -1)], -1)
        return x, t, dx
    return f


class DecLSTM(nn.Module):
    def __init__(s, nin, h=64):
        super().__init__()
        s.rnn = nn.LSTM(nin, h, batch_first=True)
        s.head = nn.Sequential(nn.Linear(h + NTGT, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, S))
    def forward(s, x, t):
        o, _ = s.rnn(x); return s.head(torch.cat([o[:, -1], t], 1))


if args.model in ("vmdlstm", "ceemdanlstm"):
    DEC = torch.as_tensor(np.load(os.path.join(OUT, f"decomp_{args.model[:-4]}.npy")), device=dev) / ps     # (D,9,C,336)
    NC = DEC.shape[2]
    def bf_dec(L):
        off = torch.arange(-7, 0, device=dev)
        def f(d, a):
            h = HH[d[:, None] + off[None], a[:, None]][:, :, [0, 3, 4, 5, 6]]          # (n,7,5,48) asinh price + weather
            h = h.permute(0, 2, 1, 3).reshape(len(d), 5, 7 * S)
            return torch.cat([DEC[d, a], h], 1).transpose(1, 2), tgt(d, a)
        return f


class CNNLSTM(nn.Module):
    def __init__(s, h=128):
        super().__init__()
        s.cnn = nn.Sequential(nn.Conv1d(7, 32, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
                              nn.Conv1d(32, 64, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2))
        s.rnn = nn.LSTM(64, h, batch_first=True)
        s.head = nn.Sequential(nn.Linear(h + NTGT, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, S))
    def forward(s, x, t):
        o, _ = s.rnn(s.cnn(x).transpose(1, 2)); return s.head(torch.cat([o[:, -1], t], 1))


MB = args.model   # 网络类型只按 --model 判断（M 带 _r 后缀）
if MB == "cnnlstm": make, bfm, Ls = (lambda: CNNLSTM()), bf_hh, [7, 14]
elif MB == "s2s_att": make, bfm, Ls = (lambda: S2SAtt()), bf_s2s, [7, 14]
elif MB in ("vmdlstm", "ceemdanlstm"): make, bfm, Ls = (lambda: DecLSTM(NC + 5)), bf_dec, [7]
else: make, bfm, Ls = (lambda: RNN(MB)), bf_seq, [7, 14, 28]
best = None
for L in Ls:
    _, v = fit(make(), bfm(L), Yz, Fd.tr, Fd.va, pm, ps, lr=1e-3, wd=1e-4, bs=256, seed=0)
    print(M, fe, "L", L, "val", round(v, 3), f"{time.time()-t0:.0f}s", flush=True)
    if best is None or v < best[0]: best = (v, L)
L = best[1]; bf = bfm(L); pt, pv, vs = [], [], []
for s in range(3):
    if not args.refit:
        net, v = fit(make(), bf, Yz, Fd.tr, Fd.va, pm, ps, lr=1e-3, wd=1e-4, bs=256, seed=s)
        pt.append(predict_days(net, bf, Fd.test, pm, ps)); pv.append(predict_days(net, bf, Fd.va, pm, ps)); vs.append(v); continue
    parts = []
    for i0 in range(0, len(Fd.test), args.refit):               # 与 xpdata.Fold.shift 相同：训练/验证扩展到新起点之前，标准化统计量不变
        t1 = Fd.test[0] + i0; trv = np.arange(LOOK, t1); tr_, va_ = trv[:-N_VAL], trv[-N_VAL:]
        net, v = fit(make(), bf, Yz, tr_, va_, pm, ps, lr=1e-3, wd=1e-4, bs=256, seed=s)
        parts.append(predict_days(net, bf, np.arange(t1, min(t1 + args.refit, Fd.test[-1] + 1)), pm, ps)); vs.append(v)
        print(M, fe, "seed", s, "chunk", i0, "val", round(v, 3), f"{time.time()-t0:.0f}s", flush=True)
    pt.append(np.concatenate(parts)); pv.append(predict_days(net, bf, Fd.va, pm, ps))
P = np.mean(pt, 0)
save(fe, M, P, np.mean(pv, 0), dict(L=L, val=float(np.mean(vs)), test_mae=float(np.abs(P - B.AP[Fd.test]).mean()), sec=time.time() - t0))
