#!/bin/bash
#SBATCH --job-name=agopt-gsm8k-v2
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err
# Agent v2 on GSM8K: parallel workers share this plan via results/gsm8k_claims.jsonl
# (agentic x3 seeds, control_snapshot_select x2 seeds, each with 1,319-question greedy test generation).
set -euo pipefail
source scripts/common_env.sh
sleep $(( ${WORKER_DELAY:-0} ))
python src/gsm8k_experiment.py --stage final \
  --plan "0:agentic;1:agentic;2:agentic;0:control_snapshot_select;1:control_snapshot_select"
