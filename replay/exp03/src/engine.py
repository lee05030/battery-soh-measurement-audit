"""Nested cell splits, cached perturbations and out-of-fold prediction intervals."""

import random
import numpy as np
import pandas as pd
import torch
from src.net import TCNQuantileNet, PinballLoss
from src.measure import MIX, METHODS


def fit(x, y, device, epochs, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    mu = x[0].mean((0, 2), keepdims=True)
    sd = x[0].std((0, 2), keepdims=True) + 1e-8
    x = torch.as_tensor((x - mu) / sd, device=device)
    y = torch.as_tensor(y, device=device)
    net = TCNQuantileNet().to(device)
    criterion = PinballLoss().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    rng = np.random.default_rng(seed)
    trace = []
    for e in range(epochs):
        chosen = torch.as_tensor(rng.integers(len(x), size=len(y)), device=device)
        xb = x[chosen, torch.arange(len(y), device=device)]
        losses = torch.zeros((), device=device)
        for i in torch.randperm(len(y), device=device).split(64):
            opt.zero_grad(set_to_none=True)
            loss = criterion(net(xb[i]), y[i])
            loss.backward()
            opt.step()
            losses += loss.detach() * len(i)
        schedule.step()
        trace.append(losses / len(y))
    trace = torch.stack(trace).cpu().numpy()
    if not np.isfinite(trace).all():
        raise FloatingPointError("training diverged")
    return net.eval(), mu, sd, trace


@torch.no_grad()
def infer(net, x, mu, sd, device):
    if not len(x):
        return np.empty((0, 3))
    pred = np.concatenate(
        [net(a).cpu().numpy() for a in torch.as_tensor((x - mu) / sd, device=device).split(512)]
    )
    if not np.isfinite(pred).all():
        raise FloatingPointError("nonfinite prediction")
    return np.sort(pred, axis=1)


def margin(cal, kind, balanced=False):
    e = np.maximum(cal.lo - cal.soh, cal.soh - cal.hi)
    if kind != "standard":
        e = e / np.maximum(cal.hi - cal.lo, 1e-4)
    k = int(np.ceil(0.95 * (len(e) + 1)))
    if k > len(e):
        raise ValueError(f"calibration too small ({len(e)})")
    if balanced:
        weights = 1 / cal.groupby("cell").record.transform("size").to_numpy()
        order = np.argsort(e.to_numpy())
        cdf = np.cumsum(weights[order]) / weights.sum()
        return e.to_numpy()[order[min(len(e) - 1, np.searchsorted(cdf, k / len(e)))]]
    return np.partition(e.to_numpy(), k - 1)[k - 1]


def intervals(t, cal, kind, log, method):
    use = cal[cal.role == ("cal" if kind in ("mixed", "quality", "balanced") else "test")]
    grouped = kind in ("quality", "balanced")
    b = t.band.to_numpy() if grouped else np.full(len(t), -1)
    out = t.copy()
    q = np.zeros(len(t))
    for band in np.unique(b):
        c = use[use.band == band] if grouped else use
        fallback = grouped and (band == -1 or len(c) < 40 or c.cell.nunique() < 2)
        if fallback:
            c = use
        v = 0.0 if kind == "QR" else margin(c, kind, kind == "balanced")
        q[b == band] = v
        log.append(
            dict(
                method=method,
                calibration=kind,
                band=band,
                n=len(c),
                cells=c.cell.nunique(),
                fallback=fallback,
                qhat=v,
            )
        )
    adjustment = q if kind == "standard" else q * np.maximum(t.hi - t.lo, 1e-4)
    centre = (t.lo + t.hi) / 2
    out["lower"] = np.minimum(centre, t.lo - adjustment)
    out["upper"] = np.maximum(centre, t.hi + adjustment)
    out["calibration"] = kind
    out["method"] = method
    return out


