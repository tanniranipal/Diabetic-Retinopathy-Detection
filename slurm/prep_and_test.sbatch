#!/bin/bash
#SBATCH -J dr-prep
#SBATCH -N 1
#SBATCH -n 8
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
# CPU job: unit tests, data audit (manifest), deterministic patient-grouped splits.
# Submit from the repo root:  sbatch -A <account> -p <cpu-partition> slurm/prep_and_test.sbatch
source "${SLURM_SUBMIT_DIR:-.}/slurm/common.sh"

python -m pytest -q tests
python -m dr_project.make_manifest --data-root "$DATA_ROOT" \
    --out-manifest data/manifest.csv --out-audit results/summaries/data_audit.json
python -m dr_project.make_splits --manifest data/manifest.csv --out data/splits.csv \
    --out-summary results/summaries/split_summary.json --seed 42
sha256sum data/manifest.csv data/splits.csv
# optional label cross-check against an ODIR per-eye keyword CSV
if [ -f data/ref/odir_keywords.csv ]; then
  python -m dr_project.crosscheck_odir --manifest data/manifest.csv --odir-csv data/ref/odir_keywords.csv \
      --out results/summaries/label_crosscheck.json
fi
