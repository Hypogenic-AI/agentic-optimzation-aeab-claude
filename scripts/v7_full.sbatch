#!/bin/bash
#SBATCH --job-name=agopt-v7-full
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:30:00
#SBATCH --requeue
#SBATCH --exclude=j004-ds,j002-ds
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err
# Agent v7, job 2 (afterok job 1): (1) integrity check of what is on disk (val only), (2) if the two-stage screen
# adopted a policy: agentic_v7 + control_hparam_policy_v7 on seeds 0-4 (rows -> results/cifar10_runs_v7_pending.jsonl,
# temp ckpt names), load check on CPU + CUDA via src/cifar_predict.py, (3) pre-registered val-only guard vs the
# on-disk canonical agentic ckpts (--stage promote7); on pass: manifest rebuild, post integrity check, analysis.
set -euo pipefail
source scripts/common_env.sh
python src/cifar_experiment.py --stage integrity --integrity_tag pre
ADOPTED=$(python -c "import json;r=[json.loads(l) for l in open('results/cifar10_hparam_screen_v7.jsonl') if json.loads(l).get('kind')=='decision7'][-1];print(r['adopted'] or 'NONE')")
echo "SCREEN7 ADOPTED=$ADOPTED"
if [ "$ADOPTED" = "NONE" ]; then echo "STOP: no policy adopted; no scored file changes"; exit 0; fi
python src/cifar_experiment.py --stage final --seeds 5 --methods agentic_v7,control_hparam_policy_v7
python - <<'PY'
import json, importlib.util, numpy as np, torch
spec = importlib.util.spec_from_file_location("cp", "src/cifar_predict.py"); cp = importlib.util.module_from_spec(spec); spec.loader.exec_module(cp)
z = np.load("data/cifar10_uint8.npz"); x = z["train_x"][:256]
ref = torch.load("results/ckpt/cifar10_adamw_s0.pt", map_location="cpu", weights_only=True)["model"]
rows = [json.loads(l) for l in open("results/cifar10_runs_v7_pending.jsonl")]
assert sorted((r["method"], r["seed"]) for r in rows) == sorted((m, s) for m in ("agentic_v7", "control_hparam_policy_v7") for s in range(5))
for r in rows:
    assert r["optimizer_steps"] == 1080, r["optimizer_steps"]
    assert "cifar10_agentic_s" not in r["checkpoint"], "v7 must not write canonical agentic names"
    sd = torch.load(r["checkpoint"], map_location="cpu", weights_only=True)["model"]
    assert list(sd) == list(ref) and all(sd[k].shape == ref[k].shape and sd[k].dtype == ref[k].dtype for k in sd)
    a, b = cp.predict_logits(r["checkpoint"], x, "cuda"), cp.predict_logits(r["checkpoint"], x, "cpu")
    assert a.shape == b.shape == (256, 10) and np.isfinite(a).all() and (a.argmax(1) == b.argmax(1)).mean() > 0.98
    print("LOADCHECK OK", r["checkpoint"])
PY
python src/cifar_experiment.py --stage promote7
PASSED=$(python -c "import json;r=[json.loads(l) for l in open('results/cifar10_hparam_screen_v7.jsonl')][-1];assert r['kind']=='guard7';print(int(r['passed']))")
echo "GUARD7 PASSED=$PASSED"
if [ "$PASSED" = "1" ]; then
  python src/build_manifest.py
  python -c "import json;m=json.load(open('results/scoring_manifest.json'));assert all(e['optimizer_steps']==1080 for e in m['cifar10']['runs']);print('manifest cifar steps all 1080')"
  python src/cifar_experiment.py --stage integrity --integrity_tag post
  python src/analyze.py
fi
echo V7 FULL DONE
