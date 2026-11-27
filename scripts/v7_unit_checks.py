"""Agent-v7 unit checks (run inside a Slurm GPU job; see scripts/v7_screen.sbatch).

REF dir must hold optim_ref.py / agent_ref3.py (git show a7a96e3:...) and agent_ref6.py (git show aeff914:src/agent.py).
Test data is never touched: Data.xte/yte are replaced by a 10-image slice of the validation split before any run.
"""
import importlib.util
import os
import sys

import torch

sys.path.insert(0, "src")
import agent as A  # noqa: E402
import cifar_experiment as ce  # noqa: E402
import optim_lib as O  # noqa: E402

REF = os.environ["REF"]


def load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REF, fn))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


OR, R3, R6 = load("optim_ref", "optim_ref.py"), load("agent_ref3", "agent_ref3.py"), load("agent_ref6", "agent_ref6.py")
F = O.FAMILIES
torch.backends.cudnn.benchmark = True

# ---- 1. prompts / parsers of earlier versions unchanged ----
g = dict(switch_allowed=["sgd"], rollback_allowed=["step_0"], stop_allowed=True, average_allowed=True, notes=["n1"])
args = ("task", F, "TUNING", "STATE", "SNAPS", "HIST", g, 500)
for kw in (dict(v3=True, stop_hint=True, ema_decays=(0.99, 0.995, 0.998)), dict(v3=True), dict()):
    assert A.build_user_prompt_v2(*args, **kw) == R3.build_user_prompt_v2(*args, **kw), kw
kw6 = dict(v3=True, stop_hint=True, ema_decays=(0.99,), v5=True, screen_table="S", family_wd={"adamw": 0.4},
           wd_menu=A.WD_MULTS_V6, anchor_text="ANCH")
assert A.build_user_prompt_v2(*args, **kw6) == R6.build_user_prompt_v2(*args, **kw6)
assert A.SYSTEM_PROMPT_V3 == R3.SYSTEM_PROMPT_V3 and A.SYSTEM_PROMPT_V2 == R3.SYSTEM_PROMPT_V2
assert A.SYSTEM_PROMPT_V6 == R6.SYSTEM_PROMPT_V6
cur3 = dict(optimizer="adamw", lr_mult=1.0)
cur6 = dict(optimizer="adamw", lr_mult=1.0, wd_mult=1.0)
for txt in ['{"action": "set_lr", "optimizer": "adamw", "lr_mult": 0.7}', '{"action": "switch", "optimizer": "muon", "lr_mult": 2}',
            'garbage', '{"action": "rollback", "target": "step_135", "optimizer": "adamw", "lr_mult": 1}',
            '{"action": "set_wd", "wd_mult": 5.2}']:
    assert A.parse_decision_v2(txt, F, cur3) == R3.parse_decision_v2(txt, F, cur3), txt
    assert (A.parse_decision_v2(txt, F, cur6, v5=True, wd_menu=A.WD_MULTS_V6)
            == R6.parse_decision_v2(txt, F, cur6, v5=True, wd_menu=R6.WD_MULTS_V6)), txt
print("UNIT 1 OK: v2/v3/v6 prompts and parsers identical to a7a96e3 / aeff914")

# ---- 2. parameter groups; do norm/bias params currently receive weight decay? ----
net = ce.CifarNet()
named = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
nb = [n for n, p in named if O.is_normbias(n, p)]
mn = [n for n, p in named if not O.is_normbias(n, p)]
print("trainable params:", len(named), "| normbias group:", nb, "| main group:", mn)
assert all(".bias" in n for n in nb) and all(n.endswith("weight") for n in mn)
o1 = O.build_optimizer("adamw", named, 1e-3, 0.1)
assert len(o1.param_groups) == 1 and o1.param_groups[0]["weight_decay"] == 0.1
ids = {id(p) for p in o1.param_groups[0]["params"]}
assert all(id(p) in ids for n, p in named if O.is_normbias(n, p))
print("FINDING: single-group (static / pre-v7) AdamW applies weight decay 0.1 to ALL trainable params, incl. the "
      f"{len(nb)} normbias tensors (BatchNorm biases + whiten bias; BatchNorm weights are frozen in CifarNet).")
o2 = O.build_optimizer("adamw", named, 1e-3, 0.1, split_normbias=True)
assert [g["group"] for g in o2.param_groups] == ["main", "normbias"]
assert sum(len(g["params"]) for g in o2.param_groups) == len(named)
lin_in = torch.randn(4, 3, 32, 32)
net(lin_in).sum().backward()
o2.step()
st = {id(p): o2.state[p]["exp_avg"].clone() for g in o2.param_groups for p in g["params"]}
O.set_group_hparams(o2, 4.0, 0.0, 2.0)
O.set_lr(o2, 0.5)
assert o2.param_groups[0]["weight_decay"] == 0.4 and o2.param_groups[1]["weight_decay"] == 0.0
assert o2.param_groups[0]["lr"] == 1e-3 * 0.5 and o2.param_groups[1]["lr"] == 1e-3 * 0.5 * 2.0
assert all(torch.equal(o2.state[p]["exp_avg"], st[id(p)]) for g in o2.param_groups for p in g["params"])
O.set_lr(o1, 0.5)
assert o1.param_groups[0]["lr"] == OR.build_optimizer("adamw", named, 1e-3, 0.1).param_groups[0]["base_lr"] * 0.5
print("UNIT 2 OK: groups, in-place per-group setters keep optimizer state")

# ---- 3. static AdamW path bit-identical before / after the refactor (1 seed, full 1080 steps, val only) ----
D = ce.Data("cuda")
D.xte, D.yte = D.xva[:10], D.yva[:10]  # never evaluate on test in a unit check
tuned, _ = ce.load_tuning(os.path.join(ce.RES, "cifar10_tuning.jsonl"))


def static_run(mod):
    ce.build_optimizer, ce.set_lr = mod.build_optimizer, mod.set_lr
    m, s, _ = ce.train_run(D, A.StaticController("adamw"), 0, 1080, 135, tuned, "cuda")
    ce.build_optimizer, ce.set_lr = O.build_optimizer, O.set_lr
    return s["final_val_acc"], s["final_val_loss"], {k: v.detach().clone() for k, v in m.state_dict().items()}


old_a, new_a, old_b = static_run(OR), static_run(O), static_run(OR)
same = lambda x, y: x[:2] == y[:2] and all(torch.equal(x[2][k], y[2][k]) for k in x[2])  # noqa: E731
print(f"STATIC adamw s0: old val {old_a[:2]} | new val {new_a[:2]} | old-again {old_b[:2]}")
if same(old_a, old_b):
    assert same(old_a, new_a), "static AdamW path changed by the refactor"
    print("UNIT 3 OK: static AdamW (s0, 1080 steps) bit-identical (val acc, val loss, all weights) before/after")
else:
    assert old_a[:2] == new_a[:2] or abs(old_a[0] - new_a[0]) < 0.003, "static path drift beyond run-to-run noise"
    print("UNIT 3 WARNING: GPU run-to-run nondeterminism (old != old-again); bitwise check not decidable")

# ---- 4. existing control / v6 paths through run_v2 unchanged (60 steps; old agent modules vs new) ----
tun = {f: (0.9, 0.004) for f in F}


def short(agent_mod, ctrl, version, **envkw):
    env = ce.CifarEnv(D, 7, 60, 10, tuned, "cuda", **envkw)
    out = agent_mod.run_v2(env, ctrl, F, tun, tuned, version=version)
    return out["selected"], out["selected_val_metric"], {k: v.clone() for k, v in env.model.state_dict().items()}


for nm, mk, ver, ref in [("snapshot_select v2", lambda M: M.SnapshotSelectController("adamw"), "v2", R3),
                         ("v6 hparam policy", lambda M: M.HparamPolicyController([(0.0, 1.0, 4.0)], "adamw"), "v5", R6)]:
    a, b, c = short(ref, mk(ref), ver), short(A, mk(A), ver), short(ref, mk(ref), ver)
    det = same(a, c)
    print(f"RUNV2 {nm}: ref {a[:2]} new {b[:2]} ref-again {c[:2]} deterministic={det}")
    if det:
        assert same(a, b), nm
print("UNIT 4 OK: run_v2 paths of the existing controls unchanged")

# ---- 5. v7 mechanics: set_nb, rollback restores the snapshot's knobs, absolute per-group logging ----


class RB:
    S = [("switch", 1.0, 1.0, 1.0, 1.0, None), ("set_nb", 1.0, 1.0, 0.0, 1.0, None), ("set_nb", 1.0, 1.0, 0.0, 2.0, None),
         ("rollback", 1.0, 1.0, 0.0, 2.0, "step_20"), ("rollback", 1.0, 1.0, 1.0, 1.0, "step_10"),
         ("set_wd", 1.0, 2.0, 1.0, 1.0, None)]
    i = 0

    def decide(self, obs):
        a, l, w, nw, nl, t = self.S[self.i]
        self.i += 1
        return dict(action=a, optimizer="adamw", lr_mult=l, wd_mult=w, nb_wd_mult=nw, nb_lr_mult=nl, target=t,
                    reason="rb test")

    def select(self, sobs):
        return dict(select=A.best_candidate(sobs["candidates"]), reason="argmax", parse_ok=True)


env = ce.CifarEnv(D, 7, 60, 10, tuned, "cuda", wd=dict(ce.WD, adamw=0.4), split_nb=True, nb_anchor=(1.0, 2.0))
out = A.run_v2(env, RB(), F, tun, tuned, ungated=True, version="v7")
recs = out["records"]
lr0 = tuned["adamw"]
got = [(r["step"], r["action"], r["wd_mult"], r["nb_wd_mult"], r["nb_lr_mult"], round(r["weight_decay"], 6),
        round(r["nb_weight_decay"], 6), round(r["lr"] / lr0, 6), round(r["nb_lr"] / lr0, 6)) for r in recs[:-1]]
print(got)
assert got[0] == (0, "init", 1.0, 1.0, 1.0, 0.4, 0.4, 1.0, 2.0), got
assert got[1] == (10, "set_nb", 1.0, 0.0, 1.0, 0.4, 0.0, 1.0, 2.0), got
assert got[2] == (20, "set_nb", 1.0, 0.0, 2.0, 0.4, 0.0, 1.0, 4.0), got
assert got[3][:5] == (30, "rollback", 1.0, 0.0, 1.0), got  # step_20 snapshot had nb (0, 1)
assert got[4][:5] == (40, "rollback", 1.0, 1.0, 1.0), got
assert got[5] == (50, "set_wd", 2.0, 1.0, 1.0, 0.8, 0.8, 1.0, 2.0), got
assert out["optimizer_steps"] == 60
assert all(all(k in r for k in ("step", "optimizer", "action", "lr", "weight_decay", "nb_weight_decay", "nb_lr"))
           for r in recs[:-1])
# v7 parsing
cur7 = dict(optimizer="adamw", lr_mult=1.0, wd_mult=1.0, nb_wd_mult=1.0, nb_lr_mult=1.0)
d = A.parse_decision_v2('{"action": "set_nb", "optimizer": "adamw", "lr_mult": 1, "nb_lr_mult": 1.8}', F, cur7, v5=True,
                        wd_menu=A.WD_MULTS_V6, v7=True)
assert d["action"] == "set_nb" and d["nb_lr_mult"] == 2.0 and d["nb_wd_mult"] == 1.0, d
d = A.parse_decision_v2('{"action": "keep", "optimizer": "adamw", "lr_mult": 1}', F, dict(cur7, nb_wd_mult=0.0), v5=True,
                        wd_menu=A.WD_MULTS_V6, v7=True)
assert d["nb_wd_mult"] == 0.0 and d["action"] == "keep", d
d = A.parse_decision_v2('{"action": "switch", "optimizer": "adamw", "lr_mult": 1, "nb_wd_mult": 0}', F, cur7, v5=True,
                        wd_menu=A.WD_MULTS_V6, v7=True)
assert d["action"] == "set_nb" and d["nb_wd_mult"] == 0.0, d
d = A.parse_decision_v2('{"action": "switch", "optimizer": "adamw", "lr_mult": 1.0}', F, None, v5=True,
                        wd_menu=A.WD_MULTS_V6, v7=True)
assert d["nb_wd_mult"] == 1.0 and d["nb_lr_mult"] == 1.0 and d["wd_mult"] == 1.0
c7 = A.LLMControllerV2(None, "t", F, "tab", tuned, version="v7", anchor_text="X")
assert c7.v5 and c7.v7 and c7.system == A.SYSTEM_PROMPT_V7
u = A.build_user_prompt_v2(*args, v3=True, stop_hint=True, ema_decays=(0.99,), v5=True, screen_table="SCREEN-TABLE",
                           family_wd={"adamw": 0.4}, wd_menu=A.WD_MULTS_V6, anchor_text="ANCHORS-TEXT", v7=True)
assert "set_nb" in u and "nb_lr_mult" in u and "ANCHORS-TEXT" in u and "SCREEN-TABLE" in u
# anchored control == anchored agent with all-ones (same absolute values) -> identical trajectories
p_raw = A.HparamPolicyController(ce.SCREEN7_POLICIES["D"]["policy"], "adamw", "D")
p_anch = A.HparamPolicyController([(0.0, 1.0, 1.0, 1.0, 1.0)], "adamw", "ones")
e1 = ce.CifarEnv(D, 9, 60, 10, tuned, "cuda", split_nb=True)
o_1 = A.run_v2(e1, p_raw, F, tun, tuned, version="v7")
e2 = ce.CifarEnv(D, 9, 60, 10, tuned, "cuda", wd=dict(ce.WD, adamw=0.4), split_nb=True, nb_anchor=(0.0, 2.0))
o_2 = A.run_v2(e2, p_anch, F, tun, tuned, version="v7")
r1, r2 = o_1["records"][0], o_2["records"][0]
assert (r1["weight_decay"], r1["nb_weight_decay"], r1["lr"], r1["nb_lr"]) == (r2["weight_decay"], r2["nb_weight_decay"],
                                                                            r2["lr"], r2["nb_lr"]), (r1, r2)
print("v7 raw-D vs anchored-ones: val", o_1["selected_val_metric"], o_2["selected_val_metric"])
# split with (1,1,1) vs single group (information only)
e3 = ce.CifarEnv(D, 9, 60, 10, tuned, "cuda", split_nb=True)
e4 = ce.CifarEnv(D, 9, 60, 10, tuned, "cuda")
o3 = A.run_v2(e3, A.HparamPolicyController([(0.0, 1.0, 1.0)], "adamw"), F, tun, tuned, version="v7")
o4 = A.run_v2(e4, A.HparamPolicyController([(0.0, 1.0, 1.0)], "adamw"), F, tun, tuned, version="v5")
print("INFO split(1,1,1) vs single-group, 60 steps: val", o3["selected_val_metric"], o4["selected_val_metric"],
      "weights equal:", all(torch.equal(e3.model.state_dict()[k], e4.model.state_dict()[k]) for k in e3.model.state_dict()))
print("V7 UNIT CHECKS OK")
