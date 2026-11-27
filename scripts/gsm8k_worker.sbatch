#!/bin/bash
#SBATCH --job-name=agopt-gsm8k-w
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err
# Parallel GSM8K worker: tunes the families in $FAMS (if any), then waits for all tuning to be complete
# and joins the shared final-run plan (runs are claimed in results/gsm8k_claims.jsonl).
set -euo pipefail
source scripts/common_env.sh
if [ -n "${FAMS:-}" ]; then python src/gsm8k_experiment.py --stage tune --families "$FAMS"; fi
python src/gsm8k_experiment.py --stage final
