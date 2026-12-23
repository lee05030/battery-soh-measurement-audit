"""End-to-end training, sensor-perturbation caching, and nested LOCO cross-conformal pipeline.

Usage:
    python scripts/run_full_pipeline.py smoke --data datasets --output outputs/runs --device cpu
    python scripts/run_full_pipeline.py full  --data datasets --output outputs/runs --device cuda

Verifies SHA-256 checksums of the raw Oxford and CALCE CS2 datasets against raw_sha256.json,
locks cell-level record cohorts against cohort.json, runs nested outer/inner LOCO training
(seeds 42, 43, 44; 250 epochs CALCE / 200 epochs Oxford) and conformal calibration, and seals
an integrity-verified output archive.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import hashlib
import json
import platform
import sys
import traceback
import zipfile
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.study import run, verify_archive

EXPECTED = json.loads((ROOT / "raw_sha256.json").read_text(encoding="utf-8"))
PACKAGES = [
    "torch",
    "numpy",
    "scipy",
    "pandas",
    "scikit-learn",
    "openpyxl",
]


def digest(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024**2), b""):
            h.update(b)
    return h.hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save(path: Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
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


def valid(folder: Path, marker: str = "done.json") -> bool:
    try:
        hashes = json.loads((folder / marker).read_text(encoding="utf-8"))
        return bool(hashes) and all(digest(folder / n) == h for n, h in hashes.items())
    except (OSError, ValueError):
        return False


def seal(folder: Path, marker: str = "done.json") -> None:
    save(
        folder / marker,
        {
            p.name: digest(p)
            for p in folder.iterdir()
            if p.is_file() and p.name not in (marker, "ready")
        },
    )


def pack(out: Path, complete: bool) -> None:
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
    if complete:
        verify_archive(tmp)
    tmp.replace(path)
    print("Archive saved:", path, "SHA256:", digest(path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end measurement-error training and calibration pipeline.")
    parser.add_argument("mode", choices=["smoke", "full"], help="smoke: fast verification; full: 3-seed nested LOCO.")
    parser.add_argument("--data", type=Path, default=ROOT / "datasets", help="Directory containing Oxford .mat and CALCE CS2_*.zip files.")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "runs", help="Output directory for run artifacts.")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted run in the same output directory.")
    parser.add_argument("--device", choices=["cpu", "cuda"], help="Compute device (defaults to cuda for full, cpu for smoke).")
    a = parser.parse_args()
    a.device = a.device or ("cuda" if a.mode == "full" else "cpu")
    if a.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Pass --device cpu or run on a GPU host.")

    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)

    out = a.output.resolve() / (("smoke_" if a.mode == "smoke" else "") + "pipeline_run")
    if out.exists() and not a.resume:
        parser.error(f"{out} exists. Use --resume or a new --output.")

    files = {a.data / n: h for n, h in EXPECTED.items()}
    for path, h in files.items():
        if not path.is_file():
            parser.error(f"Missing raw dataset file: {path}")
        if digest(path) != h:
            parser.error(f"Raw SHA-256 mismatch for {path}")

    code = [
        ROOT / "scripts" / "run_full_pipeline.py",
        *sorted((ROOT / "src").glob("*.py")),
        ROOT / "requirements.txt",
        ROOT / "raw_sha256.json",
        ROOT / "cohort.json",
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
    if out.exists() and (not manifest.exists() or config != json.loads(manifest.read_text(encoding="utf-8"))):
        parser.error("Configuration or code mismatch. Use a new --output.")

    out.mkdir(exist_ok=True, parents=True)
    save(manifest, config)
    with zipfile.ZipFile(out / "source.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in code:
            z.write(p, p.relative_to(ROOT).as_posix())

    with (out / "run.log").open("a", encoding="utf-8") as stream:
        old = sys.stdout
        sys.stdout = Tee(old, stream)
        try:
            print(now(), a.mode, a.device, config["hardware"], flush=True)
            run(a, out, valid, seal, save)
            pack(out, True)
        except BaseException:
            traceback.print_exc(file=sys.stdout)
            pack(out, False)
            raise
        finally:
            sys.stdout = old


if __name__ == "__main__":
    main()
