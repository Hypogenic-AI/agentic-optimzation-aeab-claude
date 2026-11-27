#!/bin/bash
#SBATCH --job-name=agopt-gsm8k-x
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err
# Helper worker: shares the GSM8K final-run plan with the main job via results/gsm8k_claims.jsonl.
# Submitted only after the main job's LR tuning has finished (results/gsm8k_claims.jsonl exists).
set -euo pipefail
source scripts/common_env.sh
python src/gsm8k_experiment.py --stage final
