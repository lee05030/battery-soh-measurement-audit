#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 MPLBACKEND=Agg
DATA="${1:-../datasets}"
python -c 'import torch; print(torch.__version__,torch.cuda.get_device_name(0))'
python -Bu run.py smoke --device cuda --data "$DATA" --resume
python -Bu run.py full --device cuda --data "$DATA" --resume
python -Bu verify.py runs/exp04_COMPLETE.zip
echo 'Verified. Return MST_Exp04/runs/exp04_COMPLETE.zip'
