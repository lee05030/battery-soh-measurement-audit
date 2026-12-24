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
from src.data import CELLS, WINDOWS, MAT, prepare, read_cells
from src.engine import NETS, TABULAR, run_fold, benchmark

ROOT = Path(__file__).resolve().parent
EXPECTED = json.loads((ROOT / "raw_sha256.json").read_text())
PACKAGES = [
    "torch",
    "numpy",
    "scipy",
    "pandas",
    "scikit-learn",
    "openpyxl",
    "xgboost",
    "matplotlib",
    "Pillow",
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


def jobs(smoke):
    for ds, names in CELLS.items():
        cells = names[:3] if smoke else names
        for net in TABULAR:
            for cell in cells:
                yield ds, "main", "main", net, 42, cell
        for seed in [42] if smoke else [42, 43, 44]:
            for net in NETS:
                for cell in cells:
                    yield ds, "main", "main", net, seed, cell
def slug(job):
    return "_".join(map(str, job))


def verify_done(folder):
    p = folder / "done.json"
    if not p.is_file():
        return False
    items = json.loads(p.read_text())
    return bool(items) and all(
        (folder / k).is_file() and digest(folder / k) == v for k, v in items.items()
    )


def bundle(out, complete):
    kind = "COMPLETE" if complete else "PARTIAL"
    target = out.parent / (out.name + "_" + kind + ".zip")
    files = [
        p
        for p in out.rglob("*")
        if p.is_file() and p.suffix not in (".part", ".tmp", ".pt", ".lock")
    ]
    files = [
        p
        for p in files
        if "folds" not in p.relative_to(out).parts or (p.parent / "done.json").exists()
    ]
    tmp = target.with_suffix(".part")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for p in sorted(files):
            z.write(p, p.relative_to(out).as_posix())
    with zipfile.ZipFile(tmp) as z:
        bad = z.testzip()
        if bad:
            raise IOError(bad)
    tmp.replace(target)
    print("Archive", target, flush=True)


def source_files():
    return [
        ROOT / "run.py",
        ROOT / "verify.py",
        ROOT / "raw_sha256.json",
        ROOT / "requirements.txt",
        *sorted((ROOT / "src").glob("*.py")),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["check", "smoke", "full", "collect"])
    parser.add_argument("--data", type=Path, default=ROOT.parent / "datasets")
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    parser.add_argument("--id", default="calce_baselines")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-different-data", action="store_true")
    parser.add_argument("--save-weights", action="store_true")
    a = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", a.id):
        parser.error("Use an ASCII run ID without spaces.")
    out = a.output.resolve() / a.id
    if a.mode == "collect":
        if not (out / "manifest.json").exists():
            parser.error("No run manifest for this ID")
        status = (
            json.loads((out / "status.json").read_text()) if (out / "status.json").exists() else {}
        )
        plan = json.loads((out / "manifest.json").read_text())["jobs"]
        complete = status.get("state") == "complete" and all(
            verify_done(out / "folds" / k) for k in plan
        )
        bundle(out, complete)
        return
    smoke = a.mode == "smoke"
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Check the PyTorch build and GPU visibility.")
    if device == "cuda":
        torch.ones(1, device=device).sum().item()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    device_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    cpu = platform.processor()
    if Path("/proc/cpuinfo").is_file():
        cpu = next(
            (
                l.split(":", 1)[1].strip()
                for l in Path("/proc/cpuinfo").read_text().splitlines()
                if l.startswith("model name")
            ),
            cpu,
        )
    env = dict(
        python=platform.python_version(),
        os=platform.platform(),
        cpu=cpu,
        libraries={n: version(n) for n in PACKAGES},
        device=device,
        hardware=device_name,
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        torch_build=torch.__config__.show(),
    )
    print("Device", device_name, "|", env["libraries"], flush=True)
    raw = {}
    for file, ref in EXPECTED.items():
        src = a.data / file
        if not src.is_file():
            raise FileNotFoundError(src)
        raw[file] = digest(src)
        print(file, "OK" if raw[file] == ref else "DIFFERENT", flush=True)
    if raw != EXPECTED and not a.allow_different_data:
        parser.error("Source hashes differ. Check uploads before using --allow-different-data.")
    if a.mode == "check":
        print("Preflight passed.")
        return
    if out.exists() and not a.resume:
        parser.error(f"Output exists: {out}. Use a new --id or --resume.")
    if a.resume and not (out / "manifest.json").is_file():
        parser.error("Cannot resume without a manifest")
    out.mkdir(parents=True, exist_ok=True)
    todo = list(jobs(smoke))
    protocol = dict(
        mode=a.mode,
        run_id=a.id,
        raw=raw,
        environment=env,
        save_weights=a.save_weights,
        epochs=1 if smoke else 250,
        voltage_epochs=1 if smoke else 200,
        seeds=[42] if smoke else [42, 43, 44],
        alpha=0.05,
        batch_size=64,
        windows={k: list(v) for k, v in WINDOWS.items()},
        code={p.relative_to(ROOT).as_posix(): digest(p) for p in source_files()},
        jobs=[slug(j) for j in todo],
    )
    if a.resume and protocol != json.loads((out / "manifest.json").read_text(encoding="utf8")):
        parser.error(
            "Cannot mix runs with different code, data, environment or settings. Use a new --id."
        )
    save(out / "manifest.json", protocol)
    for p in source_files() + [ROOT / "README.md"]:
        dest = out / "source" / p.relative_to(ROOT)
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_bytes(p.read_bytes())
    log = (out / "run.log").open("a", encoding="utf8")
    sys.stdout, sys.stderr = Tee(sys.stdout, log), Tee(sys.stderr, log)
    status = out / "status.json"
    print(now(), a.mode, a.id, device_name, "fold jobs", len(todo))
    try:
        save(status, dict(state="preparing", time=now(), total=len(todo)))
        cache = out / "features.npz"
        stamp = out / "preprocess.json"
        if not stamp.is_file():
            prepare(a.data, out, smoke)
            save(stamp, {n: digest(out / n) for n in ["features.npz", "counts.csv", "records.csv"]})
        for n, h in json.loads(stamp.read_text()).items():
            if digest(out / n) != h:
                raise RuntimeError(f"Damaged cache: {n}. Start with a new ID.")
        with np.load(cache, allow_pickle=False) as data:
            all_cells = {(ds, key): read_cells(data, ds, key) for ds in CELLS for key in WINDOWS}
        if not smoke:
            expected = {'CS2_35': '448ce2bc64cf63e52d8e9b3549ee601fca772a45d3027c15d9d4293f94e7017b', 'CS2_36': 'e5e43312c35ab4a465e68ca50930abd736f19212663fc14a0c7bf4451c6d0519', 'CS2_37': 'd7a742b9436de2179dcf2a9d4591a2d24ab983d05d494c72b3a740d799dfa0df', 'CS2_38': 'c1c26e60c6bb90f876117dbc1ba39a6db28fdc187a24a4d5e6fb32afa0f7d0d2'}
            for cell, h in expected.items():
                c = all_cells[("calce","main")][cell]
                data_bytes=c["id"].astype("<i8").tobytes()+c["y"].astype("<f4").tobytes()
                if hashlib.sha256(data_bytes).hexdigest()!=h:
                    raise ValueError(f"Records or labels differ from the reference run for {cell}")
            print("Matched the 2401 main-window reference records and targets.")
        for i, j in enumerate(todo):
            folder = out / "folds" / slug(j)
            if verify_done(folder):
                continue
            folder.mkdir(exist_ok=True, parents=True)
            if (folder / "done.json").exists():
                (folder / "done.json").unlink()
            save(
                status,
                dict(state="training", time=now(), index=i + 1, total=len(todo), job=slug(j)),
            )
            print(now(), f"[{i+1}/{len(todo)}]", slug(j), flush=True)
            t0 = time.monotonic()
            epochs = protocol["voltage_epochs" if j[2] == "voltage" else "epochs"]
            run_fold(j, all_cells[j[:2]], folder, torch.device(device), epochs, a.save_weights)
            save(
                folder / "done.json",
                {p.name: digest(p) for p in folder.iterdir() if p.name != "done.json"},
            )
            print(f"  done in {time.monotonic()-t0:.1f}s", flush=True)
        save(status, dict(state="summarizing", time=now(), total=len(todo)))
        if not all(verify_done(out / "folds" / slug(j)) for j in todo):
            raise RuntimeError("Incomplete fold(s)")
        from src.report import summarize

        summarize(out, protocol)
        print("Analysis complete", now(), flush=True)
        save(status, dict(state="complete", time=now(), mode=a.mode, completed=len(todo)))
        bundle(out, True)
        from verify import verify

        verify(out.parent / (out.name + "_COMPLETE.zip"))
    except BaseException:
        traceback.print_exc()
        save(status, dict(state="interrupted", time=now(), total=len(todo)))
        raise


if __name__ == "__main__":
    main()
