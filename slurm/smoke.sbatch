#!/bin/bash
#SBATCH -J dr-smoke
#SBATCH -N 1
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
# Unit tests, then a GPU smoke test per model (weights load, AMP fwd/bwd, 1 short epoch + evaluation path).
#   MODELS="resnet50 efficientnet_b0" sbatch -A <account> -p <gpu-partition> slurm/smoke.sbatch
source "${SLURM_SUBMIT_DIR:-.}/slurm/common.sh"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -m pytest -q tests
for m in ${MODELS:-resnet50 efficientnet_b0}; do
  python -m dr_project.train --config configs/$m.yaml --seed 42 --data-root "$DATA_ROOT" \
      --splits data/splits.csv --out-root results/runs --max-epochs 1 --max-batches 20 --tag _smoke
done
