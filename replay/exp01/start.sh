#!/usr/bin/env bash
# Run inside a Python environment with PyTorch and requirements.txt installed.
set -euo pipefail
if [[ $# -lt 1 ]]; then
    echo 'Usage: bash start.sh /path/to/datasets [run_id] [--resume]' >&2
    exit 2
fi
here="$(cd -- "$(dirname -- "$0")" && pwd)"
data="$1"
id="${2:-exp01}"
mode="${3:-}"
if [[ $# -gt 3 || ( -n "$mode" && "$mode" != "--resume" ) ]]; then
    echo 'Unexpected option. Use --resume as third argument only.' >&2
    exit 2
fi
device="${DEVICE:-cuda}"
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
args=(--data "$data" --device "$device")
python "$here/run.py" check "${args[@]}"
if [[ "$mode" == "--resume" ]]; then
    python "$here/run.py" full "${args[@]}" --id "$id" --resume
else
    python "$here/run.py" smoke "${args[@]}" --id "smoke_${id}"
    python "$here/run.py" full "${args[@]}" --id "$id"
fi
echo "Return this file: $here/runs/${id}_COMPLETE.zip"
