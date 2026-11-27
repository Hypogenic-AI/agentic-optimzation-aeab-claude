#!/bin/bash
#SBATCH --job-name=agopt-gsm8k-v3
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --exclude=j004-ds,j002-ds
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err
# Agent v3 on GSM8K: agentic x3 seeds (+ 1,319-question greedy test generation from the selected candidate).
# Parallel workers share the plan via results/gsm8k_claims.jsonl.
set -euo pipefail
source scripts/common_env.sh
sleep $(( ${WORKER_DELAY:-0} ))
python src/gsm8k_experiment.py --stage final --agent_version v3 --plan "0:agentic;1:agentic;2:agentic"
