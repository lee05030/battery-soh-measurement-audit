"""Standalone entry point for a new server run."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MPLBACKEND", "Agg")
import argparse
import hashlib
from pathlib import Path
import json
import platform
import sys
import traceback
import re
from importlib.metadata import version
import zipfile
from datetime import datetime, timezone
import time
import numpy as np
import pandas as pd
import torch
from src.data import CELLS, MAT

ROOT = Path(__file__).resolve().parent
EXPECTED = json.loads((ROOT / "raw_sha256.json").read_text())
PACKAGES = [
    "torch",
    "numpy",
    "scipy",
    "pandas",
    "scikit-learn",
    "openpyxl",
]


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024**2), b""):
            h.update(b)
    return h.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf8")
    tmp.replace(path)


class Tee:
    def __init__(self, stream, file):
        self.stream, self.file = stream, file

    def write(self, x):
        self.file.write(x)
        self.file.flush()
        return self.stream.write(x)

    def flush(self):
        self.stream.flush()
        self.file.flush()

    def __getattr__(self, k):
        return getattr(self.stream, k)


from src.measure import EXTRA, build, diagnostics
from src.engine import read, fold
from src.report import report_fold, summarize


def valid(folder, marker="done.json"):
    try:
        hashes = json.loads((folder / marker).read_text())
        return bool(hashes) and all(digest(folder / n) == h for n, h in hashes.items())
    except (OSError, ValueError):
        return False


def seal(folder, marker="done.json"):
    save(
        folder / marker,
        {
            p.name: digest(p)
            for p in folder.iterdir()
            if p.is_file() and p.name not in (marker, "ready")
        },
    )


def pack(out, complete):
    path = out.parent / (out.name + ("_COMPLETE.zip" if complete else "_PARTIAL.zip"))
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        for p in sorted(out.rglob("*")):
            if not p.is_file() or p.suffix in (".pt", ".npy", ".tmp") or p.name == "ready":
                continue
            z.write(p, p.relative_to(out.parent).as_posix())
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise IOError("ZIP integrity failure")
    tmp.replace(path)
    print("Return", path, "SHA256", digest(path))


def run(a, out):
    smoke = a.mode == "smoke"
    ext = not a.no_external
    ox = CELLS["oxford"][:3] if smoke else CELLS["oxford"]
    ca = CELLS["calce"][:3] if smoke else CELLS["calce"]
    targets = ca + (EXTRA if ext else [])
    seeds = [42] if smoke else [42, 43, 44]
    cache = out / "input"
    folders = []
    total = (3 * len(ox) + len(targets)) * len(seeds)
    for cells in (ox, targets):
        isox = cells == ox
        pending = []
        for c in cells:
            folder = cache / c
            if not valid(folder, "cache.json"):
                (folder / "ready").unlink(missing_ok=True)
                pending.append(c)
        build(a.data, cache, pending, smoke, a.external)
        for c in pending:
            seal(cache / c, "cache.json")
        if isox:
            diagnostics(cache, ox)
        df, xs = read(cache, cells)
        if not smoke:
            n = df[
                (df.role == "test")
                & (df.condition == "clean")
                & (df.method == ("sort" if isox else "main"))
                & df.cell.isin(ox if isox else ca)
            ]
            count = n.valid.sum() if isox else n.qc.sum()
            if count != (517 if isox else 2401):
                raise ValueError(f"Exp01 reference count mismatch {count}")
        for seed in seeds:
            for variant in ["frozen", "retrained", "augmented"] if isox else ["windows"]:
                for j, c in enumerate(cells):
                    name = f"{variant}_{seed}_{c}"
                    f = out / "folds" / name
                    folders.append(f)
                    if valid(f):
                        print("Verified", name)
                        continue
                    f.mkdir(exist_ok=True, parents=True)
                    print(now(), f"[{len(folders)}/{total}]", name, flush=True)
                    train = [v for v in (ox if isox else ca) if v != c]
                    assert not set(train) & set(EXTRA)
                    pred = fold(
                        df,
                        xs,
                        train,
                        c,
                        variant,
                        seed,
                        len(ca) if c in EXTRA else j,
                        a.device,
                        1 if smoke else 200 if isox else 250,
                        f,
                    )
                    if not (pred.cell == c).all():
                        raise ValueError("unexpected test cell")
                    pred.to_csv(f / "predictions.csv", index=False)
                    report_fold(pred).to_csv(f / "metrics.csv", index=False)
                    seal(f)
                    save(out / "status.json", dict(finished=len(folders), total=total, time=now()))
        del xs, df
    if len(folders) != total or not all(valid(f) for f in folders):
        raise ValueError("incomplete folds")
    summarize(out, folders)
    save(
        out / "status.json",
        dict(finished=total, total=total, time=now(), complete=True, mode=a.mode),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke", "full"])
    parser.add_argument("--data", type=Path, default=ROOT.parent / "datasets")
    parser.add_argument("--external", type=Path, default=ROOT / "external")
    parser.add_argument("--no-external", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"])
    a = parser.parse_args()
    a.device = a.device or ("cuda" if a.mode == "full" else "cpu")
    if a.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Check server PyTorch.")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    out = a.output.resolve() / (
        ("smoke_" if a.mode == "smoke" else "") + "exp02" + ("_core" if a.no_external else "")
    )
    if out.exists() and not a.resume:
        parser.error(f"{out} exists. Use --resume or a new --output.")
    files = {a.data / n: h for n, h in EXPECTED.items()}
    if not a.no_external:
        files.update(
            {
                a.external / n: h
                for n, h in json.loads((ROOT / "external_sha256.json").read_text()).items()
            }
        )
    for path, h in files.items():
        if not path.is_file():
            parser.error(f"Missing {path}")
        if digest(path) != h:
            parser.error(f"Raw SHA256 mismatch {path}")
    code = [
        ROOT / "run.py",
        *sorted((ROOT / "src").glob("*.py")),
        ROOT / "requirements.txt",
        ROOT / "raw_sha256.json",
        ROOT / "external_sha256.json",
    ]
    config = dict(
        mode=a.mode,
        raw={p.name: h for p, h in files.items()},
        device=a.device,
        hardware=torch.cuda.get_device_name() if a.device == "cuda" else platform.processor(),
        python=platform.python_version(),
        libraries={k: version(k) for k in PACKAGES},
        cuda=torch.version.cuda,
        code={p.relative_to(ROOT).as_posix(): digest(p) for p in code},
    )
    manifest = out / "manifest.json"
    if out.exists() and (
        not manifest.exists() or config != json.loads(manifest.read_text(encoding="utf8"))
    ):
        parser.error("Configuration or code mismatch. Use a new --output.")
    out.mkdir(exist_ok=True, parents=True)
    save(manifest, config)
    with zipfile.ZipFile(out / "source.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in code:
            z.write(p, p.relative_to(ROOT).as_posix())
    with (out / "run.log").open("a", encoding="utf8") as stream:
        old = sys.stdout
        sys.stdout = Tee(old, stream)
        try:
            print(now(), a.mode, a.device, config["hardware"], flush=True)
            run(a, out)
            pack(out, True)
        except BaseException:
            traceback.print_exc(file=sys.stdout)
            pack(out, False)
            raise
        finally:
            sys.stdout = old


if __name__ == "__main__":
    main()
