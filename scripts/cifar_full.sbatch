#!/bin/bash
#SBATCH --job-name=agopt-cifar
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --requeue
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err
# Resumable: each stage skips runs already recorded in results/*.jsonl
set -euo pipefail
source scripts/common_env.sh
python src/cifar_experiment.py --stage tune
python src/cifar_experiment.py --stage final --seeds 5
