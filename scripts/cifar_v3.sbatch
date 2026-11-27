#!/bin/bash
#SBATCH --job-name=agopt-cifar-v3
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --exclude=j004-ds,j002-ds
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err
# Agent v3 on CIFAR-10: agentic x5 seeds only (static runs and controls are reused, not re-run).
# Resumable: runs already recorded in results/cifar10_runs.jsonl are skipped.
set -euo pipefail
source scripts/common_env.sh
python src/cifar_experiment.py --stage final --seeds 5 --methods agentic --agent_version v3
