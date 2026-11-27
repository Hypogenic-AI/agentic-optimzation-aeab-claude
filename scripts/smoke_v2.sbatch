#!/bin/bash
#SBATCH --job-name=agopt-smoke-v2
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --requeue
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err
# Agent v2 smoke test: unit checks + reduced-step CIFAR and GSM8K runs (all outputs carry a _smoke suffix).
set -euo pipefail
source scripts/common_env.sh
python - <<'PY'
import sys, torch, numpy as np
sys.path.insert(0, "src")
from optim_lib import build_optimizer, transfer_state, set_lr
from agent import compute_gates, enforce_gates, parse_decision_v2, paired_se
torch.manual_seed(0)
net = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3), torch.nn.Flatten(), torch.nn.Linear(8 * 30 * 30, 10))
named = list(net.named_parameters()); mf = lambda n, p: p.ndim == 4
def stepit(opt):
    x = torch.randn(4, 3, 32, 32); net(x).pow(2).mean().backward(); opt.step(); opt.zero_grad()
a = build_optimizer("adamw", named, 1e-3, 0.0, mf)
for _ in range(3): stepit(a)
m = build_optimizer("muon", named, 1e-3, 0.0, mf)
print("adamw->muon carried:", transfer_state(a, m))
aux = m.opts[1]
for p in aux.param_groups[0]["params"]:
    assert torch.equal(aux.state[p]["exp_avg_sq"], a.state[p]["exp_avg_sq"]), "aux AdamW second moment not carried"
assert "buf" in m.opts[0].state[net[0].weight], "muon momentum not carried"
stepit(m)
a2 = build_optimizer("adamw", named, 1e-3, 0.0, mf)
c = transfer_state(m, a2); print("muon->adamw carried:", c)
assert c["adam_moments"] == len(aux.param_groups[0]["params"]) and net[0].weight not in a2.state
s = build_optimizer("sgd", named, 1e-2, 0.0, mf); print("adamw->sgd carried:", transfer_state(a2 if a2.state else a, s))
stepit(s); stepit(a2)
print("parse:", parse_decision_v2('blah {"action": "rollback", "optimizer": "adamw", "lr_mult": 1, "target": "step_64", "reason": "x"}',
      ["sgd","adamw","lion","muon"], {"optimizer": "adamw", "lr_mult": 1.0}))
ok = np.ones(300); bad = ok.copy(); bad[:40] = 0
g = compute_gates(128, 64, {"optimizer": "adamw", "lr_mult": 1.0}, 0, {"metric": bad.mean(), "correct": bad}, None,
                  [{"name": "step_0", "step": 0, "metric": 1.0, "correct": ok}, {"name": "step_128", "step": 128, "metric": bad.mean(), "correct": bad}],
                  {"adamw": (0.53, 0.029), "muon": (0.56, 0.029), "sgd": (0.55, 0.029), "lion": (0.53, 0.029)}, ["sgd","adamw","lion","muon"], False)
print("gates:", g); assert g["rollback_allowed"] == ["step_0"] and g["stop_allowed"] and not g["switch_allowed"]
g2 = compute_gates(64, 64, {"optimizer": "adamw", "lr_mult": 1.0}, 0, {"metric": 0.5, "correct": bad}, None, [], {"adamw": (0.1, 0.01), "muon": (0.9, 0.01), "sgd": (0.1, .01), "lion": (.1, .01)}, ["sgd","adamw","lion","muon"], False)
assert not g2["switch_allowed"], "dwell not enforced"
print("UNIT CHECKS OK")
PY
python - <<'PY'
import sys, torch
sys.path.insert(0, "src")
import cifar_experiment as ce
d = ce.Data("cuda"); tuned, _ = ce.load_tuning("results/cifar10_tuning.jsonl")
env = ce.CifarEnv(d, 0, 60, 10, tuned, "cuda")
opt = env.new_optimizer("adamw")
for s in range(5): env.train_step(s, opt, 1.0)
w = env.snapshot(); e0 = env.evaluate()
for s in range(5, 10): env.train_step(s, opt, 1.0)
env.restore(w); e1 = env.evaluate()
assert all(torch.equal(v.cpu(), w[k]) for k, v in env.model.state_dict().items()) and e0["metric"] == e1["metric"]
env.avg_start(); [ (env.train_step(s, opt, 1.0), env.avg_update()) for s in range(10, 14)]
env.load_average(); print("avg+BN recal val", env.evaluate()["metric"])
print("SNAPSHOT/RESTORE OK")
PY
python src/cifar_experiment.py --stage final --smoke --seeds 1 --methods smoketest_scripted,control_snapshot_select,agentic
python -c "
import sys,numpy as np, importlib.util
spec=importlib.util.spec_from_file_location('cp','src/cifar_predict.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
z=np.load('data/cifar10_uint8.npz'); x=z['test_x'][:2000]
for ck in ['cifar10_agentic_s0_smoke','cifar10_control_snapshot_select_s0_smoke','cifar10_smoketest_scripted_s0_smoke']:
    for dev in ['cuda','cpu']:
        lg=m.predict_logits(f'results/ckpt/{ck}.pt',x,dev); print(ck,dev,lg.shape,lg.dtype)
"
python src/gsm8k_experiment.py --stage final --smoke
echo SMOKE DONE
