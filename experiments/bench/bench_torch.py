# -*- coding: utf-8 -*-
"""Small torch training loop shared by the DNN / RNN benchmarks. Targets are asinh((y-pm)/ps) with the fold's
training-period price mean/std (same transform family as the project's Transformer); L1 loss; early stopping on
the validation MAE in JPY/kWh."""
import numpy as np, torch, torch.nn as nn

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pairs(days):
    d, a = np.meshgrid(days, np.arange(9), indexing="ij")
    return torch.as_tensor(d.ravel(), device=dev), torch.as_tensor(a.ravel(), device=dev)


def fit(net, batch_fn, Yz, tr, va, pm, ps, lr=1e-3, wd=1e-4, bs=256, max_ep=150, patience=12, seed=0):
    """batch_fn(d, a) -> tuple of input tensors. Yz: (D, 9, 48) normalised target tensor on dev.
    returns (net with best weights, best val MAE JPY/kWh)"""
    torch.manual_seed(seed); g = torch.Generator(device=dev); g.manual_seed(seed)
    net = net.to(dev); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=6)
    trD, trA = pairs(tr); vaD, vaA = pairs(va); yv = Yz[vaD, vaA]
    best, state, bad = 1e9, None, 0
    for ep in range(max_ep):
        net.train(); perm = torch.randperm(len(trD), device=dev, generator=g)
        for i in range(0, len(perm), bs):
            j = perm[i:i + bs]; opt.zero_grad()
            l = (net(*batch_fn(trD[j], trA[j])) - Yz[trD[j], trA[j]]).abs().mean(); l.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        v = mae_price(predict(net, batch_fn, vaD, vaA), yv, pm, ps)
        sched.step(v)
        if v < best - 1e-4: best, bad, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    net.load_state_dict(state); net.eval()
    return net, best


def predict(net, batch_fn, D_, A_, bs=1024):
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(D_), bs): out.append(net(*batch_fn(D_[i:i + bs], A_[i:i + bs])))
    return torch.cat(out)


def inv(z, pm, ps): return torch.sinh(z) * ps + pm


def mae_price(zp, zy, pm, ps): return (inv(zp, pm, ps) - inv(zy, pm, ps)).abs().mean().item()


def predict_days(net, batch_fn, days, pm, ps):
    D_, A_ = pairs(days)
    return inv(predict(net, batch_fn, D_, A_), pm, ps).cpu().numpy().reshape(len(days), 9, 48)
