#!/bin/bash
#SBATCH -J dr-train
#SBATCH -N 1
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH -t 01:30:00
#SBATCH --array=0-5
#SBATCH -o logs/%x-%A_%a.out
#SBATCH -e logs/%x-%A_%a.err
# One task per (model, seed); seeds 42, 123, 2026. Default = required pair ResNet50 + EfficientNet-B0.
#   sbatch -A <account> -p <gpu-partition> slurm/train_array.sbatch
#   MODELS="densenet121 vgg16_bn vit_b_16" sbatch -A <account> -p <gpu-partition> --array=0-8 slurm/train_array.sbatch
source "${SLURM_SUBMIT_DIR:-.}/slurm/common.sh"
read -r -a MODELS_ARR <<< "${MODELS:-resnet50 efficientnet_b0}"
SEEDS=(42 123 2026)
i=$SLURM_ARRAY_TASK_ID
MODEL=${MODELS_ARR[$(( i / 3 ))]}
SEED=${SEEDS[$(( i % 3 ))]}
echo "task=$i model=$MODEL seed=$SEED"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -m dr_project.train --config configs/$MODEL.yaml --seed "$SEED" --data-root "$DATA_ROOT" \
    --splits data/splits.csv --out-root results/runs
