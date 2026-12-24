"""Read-only return archive check. Uses only the Python standard library."""

import csv
import gzip
import hashlib
import io
import json
import math
import sys
from zipfile import ZipFile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(path):
    with ZipFile(path) as z:
        names = set(z.namelist())
        require(z.testzip() is None, "CRC error")
        status = json.loads(z.read("status.json"))
        manifest = json.loads(z.read("manifest.json"))
        jobs = manifest["jobs"]
        mode = manifest["mode"]
        require(
            status["state"] == "complete" and status["completed"] == len(jobs), "Incomplete run"
        )
        require(
            mode in ("smoke", "full") and len(jobs) == (75 if mode == "smoke" else 368),
            "Unexpected run size",
        )
        for key, h in manifest["code"].items():
            require(hashlib.sha256(z.read("source/" + key)).hexdigest() == h, key)
        for key, h in json.loads(z.read("preprocess.json")).items():
            require(hashlib.sha256(z.read(key)).hexdigest() == h, key)
        for job in jobs:
            base = "folds/" + job + "/"
            hashes = json.loads(z.read(base + "done.json"))
            require({"splits.csv", "predictions.csv.gz"} <= hashes.keys(), job)
            for file, h in hashes.items():
                if not file.endswith(".pt"):
                    require(hashlib.sha256(z.read(base + file)).hexdigest() == h, base + file)
        for prefix in ("Fig2_", "Fig3_calce", "Fig3_oxford", "Fig4_", "Fig5_"):
            for ext in (".pdf", ".png"):
                require(
                    any(s.startswith("figures/" + prefix) and s.endswith(ext) for s in names),
                    prefix + ext,
                )
        for f in (
            "records",
            "counts",
            "efficiency",
            "stages",
            "per_cell",
            "window_paired",
            "feature_noise",
            "summary",
        ):
            require(z.getinfo(f + ".csv").file_size > 0, f)

        def rows(file):
            return csv.DictReader(io.StringIO(z.read(file).decode("utf8")))

        require(len(list(rows("main.csv"))) == 30, "Expected 15 main methods per dataset")
        require(len(list(rows("voltage.csv"))) == 9, "Missing voltage conditions")
        for r in rows("splits.csv"):
            train = r["train"].split("|")
            require(
                r["cell"] not in train
                and r["calibration"] not in train
                and r["cell"] != r["calibration"],
                "Overlapping cells",
            )

        def key(r):
            return tuple(
                r[k] for k in ("dataset", "task", "window", "cell", "seed", "method", "condition")
            )

        metrics = {key(r): r for r in rows("metrics_per_fold.csv")}
        sums = {}
        with gzip.GzipFile(fileobj=z.open("predictions.csv.gz")) as compressed:
            for r in csv.DictReader(io.TextIOWrapper(compressed, encoding="utf8")):
                s = sums.setdefault(key(r), [0, 0.0, 0, 0])
                s[3] += 1
                if r["extracted"] != "True":
                    continue
                y, p = float(r["y"]), float(r["pred"])
                s[0] += 1
                s[1] += (p - y) ** 2
                if r["low"]:
                    s[2] += float(r["low"]) <= y <= float(r["high"])
        require(sums.keys() == metrics.keys(), "Unmatched prediction groups")
        for k, (n, sse, hits, total) in sums.items():
            m = metrics[k]
            require(n == int(m["N"]) and total == int(m["N_total"]), str(k))
            if n:
                require(math.isclose(math.sqrt(sse / n), float(m["RMSE"]), abs_tol=1e-8), str(k))
                if m["PICP"]:
                    require(math.isclose(hits / n, float(m["PICP"]), abs_tol=1e-8), str(k))
        print(f"Verified {mode}: {len(jobs)} jobs, {len(sums)} metric groups. {path}", flush=True)


if __name__ == "__main__":
    verify(sys.argv[1])
