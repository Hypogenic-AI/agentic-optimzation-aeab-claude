#!/bin/bash
#SBATCH --job-name=agopt-integrity
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --exclude=j004-ds,j002-ds
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err
# Integrity check (validation split only, no test): does every CIFAR checkpoint listed in the scoring manifest
# reproduce the final_val_acc recorded for it in results/cifar10_runs.jsonl?
set -euo pipefail
source scripts/common_env.sh
python - <<'PY'
import json, importlib.util, numpy as np
spec = importlib.util.spec_from_file_location("cp", "src/cifar_predict.py"); cp = importlib.util.module_from_spec(spec); spec.loader.exec_module(cp)
raw = np.load("data/cifar10_uint8.npz"); vi = np.random.default_rng(1234).permutation(len(raw["train_y"]))[:5000]
xv, yv = raw["train_x"][vi], raw["train_y"][vi]
rows = {(r["method"], r["seed"]): r for r in map(json.loads, open("results/cifar10_runs.jsonl"))}
man = json.load(open("results/scoring_manifest.json"))["cifar10"]["runs"]
bad = 0
for e in man:
    lg = np.concatenate([cp.predict_logits(e["checkpoint"], xv[i:i + 1000], "cuda") for i in range(0, 5000, 1000)])
    acc = float((lg.argmax(1) == yv).mean()); rv = rows[(e["method"], e["seed"])]["final_val_acc"]
    ok = abs(acc - rv) < 0.0011; bad += not ok
    print(f"{e['method']:26s} s{e['seed']}: ckpt val {acc:.4f} row {rv:.4f} {'ok' if ok else 'MISMATCH'}")
    cp._CACHE.clear()
print("MISMATCHES", bad, "of", len(man))
PY
