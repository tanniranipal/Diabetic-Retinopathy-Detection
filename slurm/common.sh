# Sourced by every sbatch script: conda env, paths, caches.
# Override any of these with environment variables at submission time, e.g.
#   CONDA_ENV=dr-detection DATA_ROOT=/path/to/ODIR_Data sbatch -A <account> -p <partition> slurm/train_array.sbatch
set -euo pipefail
export PROJECT_DIR=${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}
export DATA_ROOT=${DATA_ROOT:-$PROJECT_DIR/data/raw/ODIR_Data}
export CONDA_ENV=${CONDA_ENV:-dr-detection}
export CACHE_DIR=${CACHE_DIR:-$PROJECT_DIR/.cache}
export TORCH_HOME=${TORCH_HOME:-$CACHE_DIR/torch}
export MPLCONFIGDIR=${MPLCONFIGDIR:-$CACHE_DIR/matplotlib}
mkdir -p "$TORCH_HOME" "$MPLCONFIGDIR" "$PROJECT_DIR/logs"

eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"
cd "$PROJECT_DIR"
export PYTHONPATH=$PROJECT_DIR/src
export PYTHONHASHSEED=0
echo "host=$(hostname) job=${SLURM_JOB_ID:-none} python=$(which python)"
