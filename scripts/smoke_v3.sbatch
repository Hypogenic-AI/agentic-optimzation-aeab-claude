#!/bin/bash
#SBATCH --job-name=agopt-smoke-v3
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --requeue
#SBATCH --exclude=j004-ds,j002-ds
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err
# Agent v3 smoke test: select-gate / EMA unit checks + reduced-step CIFAR and GSM8K runs (outputs carry a _smoke suffix).
set -euo pipefail
source scripts/common_env.sh
python - <<'PY'
import sys, numpy as np, torch
sys.path.insert(0, "src")
from agent import select_gate, select_candidate_text, build_select_prompt_v3, build_user_prompt_v2, compute_gates
rng = np.random.default_rng(0)
base = (rng.random(300) < 0.6).astype(float)
ft = base.copy(); ft[np.where(base == 1)[0][:20]] = 0          # 20 fewer correct than base (> 2 paired SE)
tie = base.copy(); tie[np.where(base == 1)[0][:3]] = 0          # within noise, lower
mk = lambda n, c, vl: dict(name=n, metric=c.mean(), se=0.03, correct=c, val_loss=vl, trained_steps=0, optimizer="x")
cands = [mk("step_0", base, 0.8), mk("step_384", tie, 0.5), mk("step_448", ft, 0.5)]
print(select_candidate_text(cands, "val EM"))
a = select_gate(cands, "step_384"); print(a); assert a[0] == "step_0" and a[1] == "overridden"
a = select_gate(cands, "step_0"); print(a); assert a[0] == "step_0" and a[1] == "applied"
a = select_gate(cands, "bogus"); assert a[0] == "step_0" and a[1] == "overridden"
same = [mk("a", base, 0.9), mk("b", base, 0.5)]; assert select_gate(same, "a")[0] == "b"   # tie -> lower val loss
p = build_select_prompt_v3("task", select_candidate_text(cands, "val EM"), "desc"); assert "DEFAULT" in p and "within noise" in p
g = compute_gates(128, 64, {"optimizer": "adamw", "lr_mult": 1.0}, 0, {"metric": ft.mean(), "correct": ft}, None,
                  [{"name": "step_0", "step": 0, "metric": base.mean(), "correct": base}], {f: (0.5, 0.03) for f in ["sgd","adamw","lion","muon"]},
                  ["sgd","adamw","lion","muon"], False)
u = build_user_prompt_v2("t", ["sgd"], "tab", "st", "sn", "hi", g, 100, v3=True, stop_hint=True, ema_decays=(0.995,))
assert "prefer `stop`" in u and "FREE" in u and "EMA" in u
# EMA bias-correction check against a direct weighted average
import cifar_experiment as ce
class E: pass
e = E(); w = torch.nn.Parameter(torch.zeros(3)); e.named = [("w", w)]; e.ema_decays = (0.9,)
for k in ("ema_init", "ema_update", "ema_load", "ema_clear"): setattr(e, k, getattr(ce.CifarEnv, k).__get__(e))
e._ema_post_load = lambda: None
e.ema_init(); vals = [1.0, 2.0, 3.0, 4.0]
for v in vals:
    with torch.no_grad(): w.fill_(v)
    e.ema_update()
wts = np.array([0.9 ** (len(vals) - 1 - i) for i in range(len(vals))]); ref = (wts * vals).sum() / wts.sum()
e.ema_load(0.9); print("ema", w[0].item(), "ref", ref); assert abs(w[0].item() - ref) < 1e-5
print("V3 UNIT CHECKS OK")
PY
python src/cifar_experiment.py --stage final --smoke --seeds 1 --methods smoketest_scripted,agentic
python - <<'PY'
import json, sys, importlib.util, numpy as np, torch
for m in ["smoketest_scripted", "agentic"]:
    recs = [json.loads(l) for l in open(f"results/logs/cifar10_{m}_s0_smoke_decisions.jsonl")]
    sel = recs[-1]; print(m, {k: sel.get(k) for k in ("action", "requested_select", "selected", "select_gate", "default_candidate", "select_gate_reason")})
    print("  candidates:", [(c["name"], round(c["metric"], 4)) for c in sel["candidates"]])
    assert sel["action"] == "select" and "select_gate" in sel and any(c["name"].startswith("ema_") for c in sel["candidates"])
    assert all(("step" in r and "optimizer" in r and "action" in r) for r in recs)
    if m == "agentic": print("  stop_hint in any decision:", any(r.get("stop_hint") for r in recs))
spec = importlib.util.spec_from_file_location("cp", "src/cifar_predict.py"); cp = importlib.util.module_from_spec(spec); spec.loader.exec_module(cp)
z = np.load("data/cifar10_uint8.npz"); x = z["test_x"][:2000]; y = z["test_y"][:2000]
ref = torch.load("results/ckpt/cifar10_adamw_s0.pt", map_location="cpu", weights_only=True)["model"]
for ck in ["cifar10_agentic_s0_smoke", "cifar10_smoketest_scripted_s0_smoke"]:
    sd = torch.load(f"results/ckpt/{ck}.pt", map_location="cpu", weights_only=True)["model"]
    assert list(sd) == list(ref) and all(sd[k].shape == ref[k].shape for k in sd), "state-dict keys/shapes differ"
    for dev in ["cuda", "cpu"]:
        lg = cp.predict_logits(f"results/ckpt/{ck}.pt", x, dev); print(ck, dev, lg.shape, "acc(2k test, smoke only)", (lg.argmax(1) == y).mean())
print("CIFAR V3 SMOKE OK")
PY
python src/gsm8k_experiment.py --stage final --smoke --smoke_methods smoketest_scripted,agentic
python - <<'PY'
import json
for m in ["smoketest_scripted", "agentic"]:
    recs = [json.loads(l) for l in open(f"results/logs/gsm8k_{m}_s0_smoke_decisions.jsonl")]
    sel = recs[-1]; print(m, {k: sel.get(k) for k in ("requested_select", "selected", "select_gate", "default_candidate")})
    print("  candidates:", [(c["name"], round(c["metric"], 3)) for c in sel["candidates"]])
    assert any(c["name"] == "ema_0.995" for c in sel["candidates"])
print("GSM8K V3 SMOKE OK")
PY
echo SMOKE DONE
