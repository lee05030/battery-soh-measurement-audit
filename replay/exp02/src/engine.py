"""Nested cell splits, cached perturbations and out-of-fold prediction intervals."""

import random
import numpy as np
import pandas as pd
import torch
from src.net import TCNQuantileNet, PinballLoss
from src.measure import MIX, METHODS


def read(out, cells):
    frames = []
    arrays = []
    n = 0
    for c in cells:
        df = pd.read_csv(out / c / "features.csv")
        xs = np.load(out / c / "X.npy")
        df.loc[df.valid == 1, "idx"] += n
        frames.append(df)
        arrays.append(xs)
        n += len(xs)
    df = pd.concat(frames, ignore_index=True)
    df["soh"] = df.soh.astype("float32")
    return df, np.concatenate(arrays)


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


def train_rows(df, method, train, aug):
    mask = df.cell.isin(train) & (df.method == method)
    base = df[mask & (df.role == "test") & (df.condition == "clean") & (df.valid == 1)]
    if "qc" in base:
        base = base[base.qc == 1]
    if set(base.cell) != set(train):
        raise ValueError("missing training cell")
    indices = [base.idx.to_numpy()]
    if aug:
        for level in MIX[1:]:
            a = df[mask & (df.role == "train") & (df.condition == level)]
            if (
                not a[["cell", "record"]]
                .reset_index(drop=True)
                .equals(base[["cell", "record"]].reset_index(drop=True))
            ):
                raise ValueError("misaligned augmentation")
            indices.append(np.where(a.valid, a.idx, indices[0]))
    return np.stack(indices), base.soh.to_numpy()


P = ["lo", "mid", "hi"]


def predict(df, xs, train_pool, target, method, aug, seed, index, device, epochs, folder):
    ox = method in METHODS
    models = []
    cal = []
    loss = []
    splits = []
    tests = METHODS if method == "sort" else [method]
    t = df[(df.cell == target) & (df.role == "test") & df.method.isin(tests)].copy()
    valid = t.valid == 1
    for i, held in enumerate(train_pool):
        train = [c for c in train_pool if c != held]
        assert target not in train_pool and held not in train
        ix, y = train_rows(df, method, train, aug)
        s = seed + index * 1000 + i
        net, mu, sd, trace = fit(xs[ix], y, device, epochs, s)
        mask = (df.cell == held) & (df.method == method) & (df.valid == 1)
        if ox:
            mask &= ((df.role == "test") & (df.condition == "clean")) | (df.role == "cal")
        else:
            mask &= df.qc == 1
        c = df[mask].copy()
        c[P] = infer(net, xs[c.idx], mu, sd, device)
        cal.append(c)
        models.append(infer(net, xs[t.loc[valid, "idx"]], mu, sd, device))
        loss.append(
            pd.DataFrame(dict(epoch=np.arange(1, epochs + 1), loss=trace, cal=held, method=method))
        )
        splits.append(
            dict(
                test=target,
                train="|".join(train),
                cal=held,
                method=method,
                model_seed=s,
                n_train=len(y),
                n_cal=len(c),
            )
        )
        torch.save(
            dict(weights=net.state_dict(), mu=torch.tensor(mu), sd=torch.tensor(sd)),
            folder / f"{method}_{held}.pt",
        )
    t[P] = np.nan
    t.loc[valid, P] = np.mean(models, axis=0)
    pd.concat(loss).to_csv(folder / f"loss_{method}.csv", index=False)
    pd.DataFrame(splits).to_csv(folder / f"split_{method}.csv", index=False)
    oof = pd.concat(cal, ignore_index=True)
    oof.to_csv(folder / f"oof_{method}.csv", index=False)
    return t, oof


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


def routed(df):
    # No SOH, jump flags, or labels used in choosing the branch.
    return df[
        ((df.vmin <= 3.7) & (df.method == "main")) | ((df.vmin > 3.7) & (df.method == "high"))
    ].copy()


def fold(df, xs, train_pool, target, variant, seed, index, device, epochs, folder):
    log = []
    all_out = []

    def get(m):
        return predict(
            df,
            xs,
            train_pool,
            target,
            m,
            variant == "augmented",
            seed,
            index,
            device,
            epochs,
            folder,
        )

    if variant == "windows":
        main, a = get("main")
        high, b = get("high")
        common = set(main.loc[main.qc == 1, "record"]) & set(high.loc[high.qc == 1, "record"])
        for method, t, c in [
            ("main", main, a),
            ("high", high, b),
            ("route", routed(pd.concat([main, high])), routed(pd.concat([a, b]))),
        ]:
            assert t.record.is_unique and len(t) == len(main)
            t = t.copy()
            t["branch"] = t.method
            t["common"] = t.record.isin(common).astype(int)
            all_out.append(intervals(t, c, "normalized", log, method))
    else:
        t, c = get("sort" if variant == "frozen" else "iso")
        for m, g in t.groupby("method"):
            kinds = (
                ["normalized"]
                if variant == "frozen"
                else ["QR", "standard", "normalized", "mixed", "quality", "balanced"]
            )
            for kind in kinds:
                all_out.append(intervals(g, c, kind, log, m))
    result = pd.concat(all_out, ignore_index=True)
    result["variant"] = variant
    result["seed"] = seed
    result["dataset"] = (
        "oxford"
        if variant != "windows"
        else "external" if target in ("CS2_33", "CS2_34") else "calce"
    )
    pd.DataFrame(log).to_csv(folder / "margins.csv", index=False)
    return result
