#!/bin/bash
#SBATCH --job-name=agopt-smoke
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err
set -euo pipefail
source scripts/common_env.sh
python src/cifar_experiment.py --stage tune --smoke
python src/cifar_experiment.py --stage final --smoke --methods sgd,adamw,agentic,control_random_switch,control_adamw_to_sgd
python -c "
import sys,numpy as np; sys.path.insert(0,'src'); import importlib.util
spec=importlib.util.spec_from_file_location('cp','src/cifar_predict.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
z=np.load('data/cifar10_uint8.npz'); x=z['test_x'][:2000]; y=z['test_y'][:2000]
for dev in ['cuda','cpu']:
    lg=m.predict_logits('results/ckpt/cifar10_agentic_s0_smoke.pt',x,dev); print(dev,lg.shape,lg.dtype,(lg.argmax(1)==y).mean())
"
python src/gsm8k_experiment.py --stage tune --smoke
python src/gsm8k_experiment.py --stage final --smoke
