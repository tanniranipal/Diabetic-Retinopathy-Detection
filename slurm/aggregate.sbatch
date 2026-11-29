#!/bin/bash
#SBATCH -J dr-aggregate
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
# Experiment registry, results tables and figures from completed (non-smoke) runs.
#   sbatch -A <account> -p <cpu-partition> slurm/aggregate.sbatch
source "${SLURM_SUBMIT_DIR:-.}/slurm/common.sh"
python -m dr_project.aggregate --runs results/runs --out results
python -m dr_project.plot_results --runs results/runs --out results/figures
python -m dr_project.architecture_figure --out results/figures
ls -la results/tables results/figures
