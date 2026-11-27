#!/bin/bash
#SBATCH --job-name=agopt-v7-screen
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:30:00
#SBATCH --requeue
#SBATCH --exclude=j004-ds,j002-ds
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err
# Agent v7, job 1: (1) unit checks (static AdamW bit-identical before/after the per-group refactor, earlier prompts /
# parsers / run_v2 paths unchanged, v7 per-group setters + rollback + absolute logging), (2) CIFAR smoke of screen7 +
# agentic_v7 + control_hparam_policy_v7 (_smoke artifacts deleted), (3) the PRE-REGISTERED two-stage screen:
# 8 per-group policies x discovery seeds 100-123, then A + top-2 (+ fallback B) x fresh seeds 200-223.
# Validation only, no checkpoints, no test evaluation.
set -euo pipefail
source scripts/common_env.sh
REF=$(mktemp -d)
git show a7a96e3:src/optim_lib.py > "$REF/optim_ref.py"
git show a7a96e3:src/agent.py > "$REF/agent_ref3.py"
git show aeff914:src/agent.py > "$REF/agent_ref6.py"
REF="$REF" python scripts/v7_unit_checks.py
echo "=== SMOKE ==="
python src/cifar_experiment.py --stage screen7 --smoke
python src/cifar_experiment.py --stage final --smoke --seeds 1 --methods smoketest_scripted,agentic_v7,control_hparam_policy_v7
python - <<'PY'
import json, importlib.util, numpy as np, torch
for m in ["smoketest_scripted", "agentic_v7", "control_hparam_policy_v7"]:
    recs = [json.loads(l) for l in open(f"results/logs/cifar10_{m}_s0_smoke_decisions.jsonl")]
    print(m, [(r["step"], r["action"], r.get("lr"), r.get("weight_decay"), r.get("nb_weight_decay"), r.get("nb_lr")) for r in recs])
    if m != "smoketest_scripted":
        assert all(all(k in r for k in ("step", "optimizer", "action", "lr", "weight_decay", "nb_weight_decay", "nb_lr")) for r in recs[:-1])
    if m == "agentic_v7":
        p = recs[0]["prompt"]; assert "Hyperparameter screen" in p and "ANCHORS" in p and "nb_lr_mult" in p and "set_nb" in p
        print("PROMPT0 >>>\n" + p + "\n<<< RESPONSE0 >>>\n" + recs[0]["response"])
runs = [json.loads(l) for l in open("results/cifar10_runs_v7_pending_smoke.jsonl")]
assert {r["method"] for r in runs} == {"agentic_v7", "control_hparam_policy_v7"} and all(r["optimizer_steps"] == 60 for r in runs)
assert not any(json.loads(l)["method"] in ("agentic_v7", "control_hparam_policy_v7") for l in open("results/cifar10_runs_smoke.jsonl"))
spec = importlib.util.spec_from_file_location("cp", "src/cifar_predict.py"); cp = importlib.util.module_from_spec(spec); spec.loader.exec_module(cp)
z = np.load("data/cifar10_uint8.npz"); x = z["train_x"][:200]
ref = torch.load("results/ckpt/cifar10_adamw_s0.pt", map_location="cpu", weights_only=True)["model"]
for ck in ["cifar10_agentic_v7_s0_smoke", "cifar10_control_hparam_policy_v7_s0_smoke"]:
    sd = torch.load(f"results/ckpt/{ck}.pt", map_location="cpu", weights_only=True)["model"]
    assert list(sd) == list(ref) and all(sd[k].shape == ref[k].shape for k in sd)
    for dev in ["cuda", "cpu"]:
        assert cp.predict_logits(f"results/ckpt/{ck}.pt", x, dev).shape == (200, 10)
print("CIFAR V7 SMOKE OK")
PY
rm -f results/ckpt/*_smoke.pt results/logs/*_smoke_decisions.jsonl results/cifar10_runs_smoke.jsonl \
      results/cifar10_runs_v7_pending_smoke.jsonl results/cifar10_hparam_screen_v7_smoke.jsonl
echo "=== REAL TWO-STAGE SCREEN (pre-registered) ==="
python src/cifar_experiment.py --stage screen7
echo SCREEN7 DONE
