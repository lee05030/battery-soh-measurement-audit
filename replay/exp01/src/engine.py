"""Fold execution. The outer test cell is never used to fit models or calibration."""

import random
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import Ridge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from src.baselines import TCNQuantileNet, LSTMQuantileNet, MCDropoutCNN, extract_tabular_features
from src.no_dilation import NoDilationTCNQuantileNet
from src.models import MSCNNQuantileNet, count_parameters
from src.conformal import CQRCalibrator, PinballLoss
from src.data import VOLTAGE

NETS = {
    "LightTCN": TCNQuantileNet,
    "no_IC": lambda: TCNQuantileNet(2),
    "no_dilation": NoDilationTCNQuantileNet,
    "LSTM": LSTMQuantileNet,
    "MS-CNN-ECA": MSCNNQuantileNet,
    "MC-Dropout": MCDropoutCNN,
}
TABULAR = ["Ridge", "GPR", "XGBoost"]
MAIN = "LightTCN-CQR-r"


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def mc_eval(model):
    model.eval()
    for layer in model.modules():
        if isinstance(layer, nn.Dropout):
            layer.train()
    assert all(not m.training for m in model.modules() if isinstance(m, nn.BatchNorm1d))


def fit_net(name, x, y, device, epochs, seed):
    seed_all(seed)
    t0 = time.perf_counter()
    mu = x.mean((0, 2), keepdims=True)
    sd = x.std((0, 2), keepdims=True) + 1e-8
    x = torch.as_tensor((x - mu) / sd, device=device)
    y = torch.as_tensor(y, device=device)
    model = NETS[name]().to(device)
    mc = name == "MC-Dropout"
    criterion = (nn.MSELoss() if mc else PinballLoss()).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=1e-5)
    schedule = None if mc else torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    model.train()
    trace = []
    for epoch in range(epochs):
        running = torch.zeros((), device=device)
        for ix in torch.randperm(len(x), device=device).split(64):
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(x[ix]), y[ix])
            loss.backward()
            opt.step()
            running += loss.detach() * len(ix)
        trace.append(running / len(x))
        if schedule:
            schedule.step()
        if (epoch + 1) % 100 == 0:
            print(f"    epoch {epoch+1}/{epochs}", flush=True)
    losses = torch.stack(trace).cpu().numpy()
    if not np.isfinite(losses).all():
        raise FloatingPointError("Nonfinite training loss")
    model.eval()
    return model, mu, sd, losses, time.perf_counter() - t0


@torch.no_grad()
def infer(model, x, mu, sd, device, mc=False):
    t = torch.as_tensor((x - mu) / sd, device=device)
    if mc:
        mc_eval(model)
        samples = torch.stack([model(t) for _ in range(50)]).cpu().numpy()
        p = samples.mean(0)
        d = samples.std(0) * 1.95996
        return np.stack([p - d, p, p + d], axis=1)
    return np.sort(model(t).cpu().numpy(), axis=1)


def conventional(name, x, y, z, seed):
    scaler = StandardScaler()
    a = scaler.fit_transform(extract_tabular_features(x))
    b = scaler.transform(extract_tabular_features(z))
    if name == "GPR":
        gpr = GaussianProcessRegressor(
            kernel=Matern(nu=1.5) + WhiteKernel(noise_level=1e-4),
            normalize_y=True,
            random_state=seed,
        )
        pred, sd = gpr.fit(a, y).predict(b, return_std=True)
        return pred, pred - 1.95996 * sd, pred + 1.95996 * sd
    model = (
        Ridge(alpha=1.0)
        if name == "Ridge"
        else XGBRegressor(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            random_state=seed,
            n_jobs=1,
            tree_method="hist",
        )
    )
    return model.fit(a, y).predict(b), None, None


def run_fold(job, cells, folder, device, epochs, save_weights):
    ds, key, task, name, seed, test = job
    testdata = cells[test]
    tr = [c for c in cells if c != test]

    def X(cell):
        a = cells[cell]["X"]
        return a[:, [0, 2], :] if name == "no_IC" else a

    def pool(names):
        assert test not in names
        return np.concatenate([X(c) for c in names]), np.concatenate([cells[c]["y"] for c in names])

    info = dict(dataset=ds, window=key, task=task, network=name, seed=seed, cell=test)
    predicted, splits, calibration, curves = [], [], [], []

    def add(method, p, l=None, h=None, cond="clean", mask=None, qhat=None):
        if mask is None:
            mask = np.ones(len(testdata["y"]), bool)
        if not np.isfinite(p).all() or (
            l is not None and (not np.isfinite([l, h]).all() or np.any(h < l))
        ):
            raise FloatingPointError("Invalid prediction")
        a = pd.DataFrame(
            dict(
                **info,
                method=method,
                condition=cond,
                record=testdata["id"],
                y=testdata["y"],
                pred=np.nan,
                low=np.nan,
                high=np.nan,
                extracted=mask,
                q_hat=qhat,
            )
        )
        a.loc[mask, "pred"] = p.astype(float)
        if l is not None:
            a.loc[mask, "low"] = l.astype(float)
            a.loc[mask, "high"] = h.astype(float)
        predicted.append(a)

    simple = name in TABULAR or name == "MC-Dropout"
    folds = [None] if simple else tr
    held = {"clean": X(test)}
    if task == "voltage":
        held.update({k: testdata[k] for k in VOLTAGE if k != "clean"})
    if task == "main" and name == "LightTCN":
        noise = np.random.default_rng([seed, list(cells).index(test)]).normal(
            size=held["clean"][:, :2].shape
        )
        for snr in (40, 30, 20):
            a = X(test).copy()
            a[:, :2] += noise * np.sqrt(
                np.mean(a[:, :2] ** 2, axis=2, keepdims=True) / 10 ** (snr / 10)
            )
            held[f"features_{snr}dB"] = a
    masks = {k: np.isfinite(x).all((1, 2)) for k, x in held.items()}
    tests = {k: [] for k in held}
    for i, cal in enumerate(folds):
        train = [c for c in tr if c != cal]
        assert train and cal != test and cal not in train
        x, y = pool(train)
        local_seed = seed + 1000 * list(cells).index(test) + i
        meta = dict(
            **info,
            calibration=cal or "-",
            train="|".join(train),
            n_train=len(y),
            n_test=len(X(test)),
            n_cal=len(X(cal)) if cal else 0,
            fit_seed=local_seed,
        )
        t0 = time.perf_counter()
        if name in TABULAR:
            add(name, *conventional(name, x, y, X(test), local_seed))
            splits.append(dict(**meta, seconds=time.perf_counter() - t0))
            break
        print(f"  calibration={cal}, training cells={train}", flush=True)
        net, mu, sd, losses, secs = fit_net(name, x, y, device, epochs, local_seed)
        splits.append(dict(**meta, seconds=secs, epochs=epochs, params=count_parameters(net)))
        curves.append(
            pd.DataFrame(
                dict(**info, calibration=cal or "-", epoch=np.arange(1, epochs + 1), loss=losses)
            )
        )
        if simple:
            l, p, h = infer(net, X(test), mu, sd, device, mc=True).T
            add(name, p, l, h)
            break
        if save_weights and name == "LightTCN" and task == "main":
            torch.save(
                {
                    "weights": net.state_dict(),
                    "mean": torch.from_numpy(mu),
                    "std": torch.from_numpy(sd),
                    "metadata": meta,
                },
                folder / f"{cal}.pt",
            )
        lo, mid, hi = infer(net, X(cal), mu, sd, device).T
        calibration.append(
            pd.DataFrame(
                dict(
                    **info,
                    calibration=cal,
                    record=cells[cal]["id"],
                    y=cells[cal]["y"],
                    q025=lo,
                    q500=mid,
                    q975=hi,
                )
            )
        )
        for k, a in held.items():
            if masks[k].any():
                tests[k].append(infer(net, a[masks[k]], mu, sd, device))

    if calibration:
        oof = pd.concat(calibration, ignore_index=True)
        oof.to_csv(folder / "calibration.csv.gz", index=False)
        calibrators = {}
        for norm in (True, False):
            obj = CQRCalibrator(0.05, norm)
            obj.fit(*(oof[k].to_numpy() for k in ("q025", "q975", "y")))
            calibrators[norm] = obj
        for k, outputs in tests.items():
            l, p, h = np.mean(outputs, axis=0).T if outputs else np.empty((3, 0))
            low, high = calibrators[True].predict(l, h)
            add(name + "-CQR-r", p, low, high, k, masks[k], calibrators[True].q_hat)
            if task == "main" and k == "clean":
                add(name + "-QR", p, l, h)
                if name == "LightTCN":
                    add(
                        name + "-CQR-std",
                        p,
                        *calibrators[False].predict(l, h),
                        qhat=calibrators[False].q_hat,
                    )
    pd.concat(predicted, ignore_index=True).to_csv(folder / "predictions.csv.gz", index=False)
    pd.DataFrame(splits).to_csv(folder / "splits.csv", index=False)
    if curves:
        pd.concat(curves, ignore_index=True).to_csv(folder / "loss.csv.gz", index=False)


def benchmark(smoke):
    seed_all(42)
    torch.set_num_threads(1)
    x = torch.randn(1, 3, 100)
    rows = []
    with torch.inference_mode():
        for name in ("LightTCN", "MS-CNN-ECA", "LSTM", "MC-Dropout"):
            mc = name == "MC-Dropout"
            for k in [1] if mc else [1, 3, 7]:
                nets = [NETS[name]().cpu().eval() for _ in range(k)]
                if mc:
                    mc_eval(nets[0])

                def step():
                    if mc:
                        samples = torch.stack([nets[0](x) for _ in range(50)])
                        return samples.mean(0), samples.std(0, unbiased=False)
                    return torch.stack([net(x).sort(1).values for net in nets]).mean(0)

                for _ in range(2 if smoke else 20):
                    step()
                times = []
                for _ in range(5 if smoke else 100):
                    t = time.perf_counter_ns()
                    step()
                    times.append((time.perf_counter_ns() - t) / 1e6)
                rows.append(
                    dict(
                        network=name,
                        K=k,
                        passes=50 if mc else k,
                        params=sum(map(count_parameters, nets)),
                        threads=1,
                        repeats=len(times),
                        ms_mean=np.mean(times),
                        ms_median=np.median(times),
                        ms_p95=np.percentile(times, 95),
                    )
                )
    return pd.DataFrame(rows)
