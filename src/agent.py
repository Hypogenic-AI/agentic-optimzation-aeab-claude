"""Optimizer controllers.

A controller is called at each decision point with an observation dict and returns a
decision dict {action, optimizer, lr_mult, reason, ...}.  `action` is one of
"keep" | "set_lr" | "switch".  LR actually used = tuned_lr[optimizer] * lr_mult * schedule(step).

- StaticController: never changes (static baselines).
- LLMController: real LLM (local Qwen2.5-7B-Instruct via transformers) reads a textual
  state summary and outputs a JSON action.
- RandomController: same menu, random decisions (control_random_switch).
- FixedSwitchController: hand-written switch schedule (control_adamw_to_sgd).
"""
import json
import re

import numpy as np

LR_MULTS = [0.25, 0.5, 1.0, 2.0, 4.0]
# Agent v5 (CIFAR only): finer LR menu and a weight-decay multiplier (in-place hyperparameter changes).
LR_MULTS_V5 = [0.25, 0.5, 0.7, 1.0, 1.4, 2.0, 4.0]
WD_MULTS = [0.0, 0.5, 1.0, 2.0, 4.0]
# Agent v6 (CIFAR only): same actions as v5, but lr_mult / wd_mult are relative to ANCHORS set to the winner of the
# pre-registered design-time screen (so the habitual "x1" adopts it); wider weight-decay menu.
WD_MULTS_V6 = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0]
# Agent v7 (CIFAR only): v6 + per-parameter-group knobs for the AdamW 'normbias' group (BatchNorm affine params and
# biases): nb_wd_mult and nb_lr_mult, both in ANCHORED units (1 = the confirmed screen winner's normbias setting).
NB_WD_MULTS_V7 = [0.0, 1.0]
NB_LR_MULTS_V7 = [0.5, 1.0, 2.0]


class StaticController:
    def __init__(self, family):
        self.family = family

    def decide(self, obs):
        return dict(action="keep", optimizer=self.family, lr_mult=1.0, reason="static")


class FixedSwitchController:
    """switch_points: list of (fraction_of_budget, family, lr_mult)."""

    def __init__(self, start_family, switch_points):
        self.start = start_family
        self.points = sorted(switch_points)

    def decide(self, obs):
        frac = obs["step"] / obs["total_steps"]
        fam, mult = self.start, 1.0
        for f, fm, m in self.points:
            if frac >= f - 1e-9:
                fam, mult = fm, m
        cur = obs.get("current")
        if cur is None:
            return dict(action="switch", optimizer=fam, lr_mult=mult, reason="fixed schedule start")
        if cur["optimizer"] != fam:
            return dict(action="switch", optimizer=fam, lr_mult=mult, reason="fixed schedule switch")
        return dict(action="keep", optimizer=fam, lr_mult=cur["lr_mult"], reason="fixed schedule")


class RandomController:
    """At step 0 picks a random family; afterwards with p=0.5 keep, else random
    (family, lr_mult) from the same menu as the LLM agent."""

    def __init__(self, families, seed):
        self.families = list(families)
        self.rng = np.random.default_rng(10_000 + seed)

    def decide(self, obs):
        cur = obs.get("current")
        if cur is None or self.rng.random() < 0.5:
            fam = str(self.rng.choice(self.families)) if cur is None else cur["optimizer"]
            if cur is None:
                return dict(action="switch", optimizer=fam, lr_mult=1.0, reason="random init")
            return dict(action="keep", optimizer=fam, lr_mult=cur["lr_mult"], reason="random keep")
        fam = str(self.rng.choice(self.families))
        mult = float(self.rng.choice(LR_MULTS))
        act = "switch" if fam != cur["optimizer"] else "set_lr"
        return dict(action=act, optimizer=fam, lr_mult=mult, reason="random")


SYSTEM_PROMPT = (
    "You are an expert deep-learning optimization engineer acting as an automatic training "
    "controller. At each checkpoint you read the state of a training run and decide whether to "
    "keep the current optimizer, change its learning-rate multiplier, or switch to a different "
    "optimizer family. Your only goal is the best FINAL held-out performance at the end of the "
    "fixed step budget. Be decisive but avoid unnecessary changes: switching optimizers resets "
    "optimizer state (momentum / second moments) and costs a short re-warmup."
)


def build_user_prompt(task_desc, menu, tuning_table, state_text, history_text, steps_left):
    return f"""## Task
{task_desc}

## Action menu
- action: "keep" (no change), "set_lr" (same optimizer, new lr_mult), or "switch" (new optimizer family; optimizer state is re-initialised).
- optimizer: one of {menu['families']}
- lr_mult: one of {LR_MULTS}. lr_mult is a RELATIVE multiplier, NOT a learning rate: lr_mult 1.0 means exactly the tuned learning rate of that optimizer (the setting that won the static tuning), 0.5 means half of it, 2.0 double. The learning rate used is tuned_lr[optimizer] * lr_mult * global_schedule(step), where global_schedule is a fixed warmup+linear-decay schedule shared by all runs (the decay is applied automatically; you do not need to lower lr_mult just to anneal).

## Static tuning results (each optimizer run alone for the full budget at several LRs; validation metric; tuned_lr = best)
{tuning_table}

## Run history (one row per decision point so far)
{history_text}

## Current state
{state_text}
Steps remaining in budget: {steps_left}

## Your answer
Think briefly (at most 5 short sentences) about what the training dynamics indicate, then output ONE JSON object on the last line, exactly in this form:
{{"action": "keep|set_lr|switch", "optimizer": "<family>", "lr_mult": <number>, "reason": "<short>"}}"""


def parse_decision(text, families, cur, tuned_lr=None):
    """Extract the last JSON object; validate; fall back to keep."""
    cands = re.findall(r"\{[^{}]*\}", text, flags=re.S)
    for c in reversed(cands):
        try:
            d = json.loads(c)
        except Exception:
            try:
                d = json.loads(c.replace("'", '"'))
            except Exception:
                continue
        act = str(d.get("action", "keep")).strip().lower()
        fam = str(d.get("optimizer", cur["optimizer"] if cur else families[0])).strip().lower()
        if fam not in families:
            fam = cur["optimizer"] if cur else families[0]
        try:
            mult = float(d.get("lr_mult", cur["lr_mult"] if cur else 1.0))
        except Exception:
            mult = cur["lr_mult"] if cur else 1.0
        raw_mult = mult
        if tuned_lr and all(abs(mult - m) > 1e-9 for m in LR_MULTS) and mult < 0.2:
            # the model wrote an absolute learning rate instead of a multiplier: convert it
            mult = mult / tuned_lr[fam]
        mult = min(LR_MULTS, key=lambda m: abs(np.log(m) - np.log(max(mult, 1e-6))))
        if act not in ("keep", "set_lr", "switch"):
            act = "keep"
        if cur is None:
            act = "switch"  # step 0: initial optimizer selection
        else:
            if act == "keep":
                fam, mult = cur["optimizer"], cur["lr_mult"]
            elif act == "set_lr":
                fam = cur["optimizer"]
            if act == "switch" and fam == cur["optimizer"]:
                act = "set_lr" if mult != cur["lr_mult"] else "keep"
        return dict(action=act, optimizer=fam, lr_mult=mult, reason=str(d.get("reason", ""))[:300],
                    parse_ok=True, raw_lr_mult=raw_mult)
    if cur is None:
        return dict(action="switch", optimizer=families[0], lr_mult=1.0, reason="parse failure", parse_ok=False)
    return dict(action="keep", optimizer=cur["optimizer"], lr_mult=cur["lr_mult"], reason="parse failure",
                parse_ok=False)


class LocalLLM:
    """Greedy chat generation with a local HF model (bf16 on GPU)."""

    def __init__(self, path, device="cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(device).eval()
        self.device = device
        self.name = path

    def chat(self, system, user, max_new_tokens=400):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = self.tok(text, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                                      temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                                      pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)


class LLMController:
    def __init__(self, llm, task_desc, families, tuning_table, tuned_lr=None):
        self.tuned_lr = tuned_lr
        self.llm = llm
        self.task_desc = task_desc
        self.families = list(families)
        self.tuning_table = tuning_table

    def decide(self, obs):
        cur = obs.get("current")
        user = build_user_prompt(self.task_desc, {"families": self.families}, self.tuning_table,
                                 obs["state_text"], obs["history_text"], obs["total_steps"] - obs["step"])
        resp = self.llm.chat(SYSTEM_PROMPT, user)
        d = parse_decision(resp, self.families, cur, self.tuned_lr)
        d["prompt"] = user
        d["response"] = resp
        return d


# =============================================================================================
# Agent v2: checkpoint-aware, noise-aware, state-preserving controller.
#
# New actions: rollback (restore an in-memory snapshot, fresh optimizer), stop (end training early),
# start_average (uniform running average of the weights from now on), and a final `select` decision
# that picks the submitted model among {snapshots, final weights, average}, using only train-carved
# validation.  Gates are enforced by the training loop (not by the LLM):
#   - family switch: needs >= 2 decision intervals since the last family change AND evidence larger
#     than 2 standard errors (tuning-table gap between the families, or an in-run validation drop
#     since the previous decision point, paired SE);
#   - rollback to snapshot S: S must beat the current weights on validation by > 2 paired SE;
#   - stop: some earlier snapshot beats the current weights by > 2 paired SE (training is hurting);
#   - start_average: once, after step 0.
# =============================================================================================
V2_ACTIONS = ("keep", "set_lr", "switch", "rollback", "stop", "start_average")
V5_ACTIONS = V2_ACTIONS + ("set_wd",)
V7_ACTIONS = V5_ACTIONS + ("set_nb",)
DWELL_INTERVALS = 2
GATE_Z = 2.0


def binom_se(p, n):
    return float(np.sqrt(max(p * (1 - p), 0.0) / max(n, 1)))


def paired_se(c1, c2):
    """SE of mean(c1) - mean(c2) for per-example scores measured on the same examples."""
    d = np.asarray(c1, float) - np.asarray(c2, float)
    return float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("inf")


def compute_gates(step, dec_every, cur, last_change_step, cur_eval, prev_eval, snapshots, tuning, families,
                  avg_active, ungated=False):
    """cur_eval/prev_eval/snapshots[i]: dicts with 'metric' (higher=better) and 'correct' (per-example 0/1).
    tuning: {family: (metric, se)}.  Returns a dict describing which actions are allowed and why."""
    g = dict(switch_allowed=[], rollback_allowed=[], stop_allowed=False, average_allowed=False, notes=[])
    if cur is None:  # initial choice: any family
        g["switch_allowed"] = list(families)
        g["notes"].append("initial choice: pick any optimizer family (action \"switch\")")
        return g
    dwell = step - last_change_step >= DWELL_INTERVALS * dec_every
    degr, degr_txt = False, ""
    if prev_eval is not None:
        gap = prev_eval["metric"] - cur_eval["metric"]
        se = paired_se(prev_eval["correct"], cur_eval["correct"])
        degr = gap > GATE_Z * se
        degr_txt = f"val change since previous decision point: {-gap:+.4f} (paired SE {se:.4f})"
    cm, cs = tuning[cur["optimizer"]]
    for f in families:
        if f == cur["optimizer"]:
            continue
        tm, ts = tuning[f]
        tgap, tse = tm - cm, float(np.sqrt(ts ** 2 + cs ** 2))
        ok_evidence = (tgap > GATE_Z * tse) or degr
        if ungated or (dwell and ok_evidence):
            g["switch_allowed"].append(f)
    if not dwell:
        g["notes"].append(f"family switch blocked: minimum dwell of {DWELL_INTERVALS} decision intervals since the "
                          f"last family change (step {last_change_step}) not reached")
    elif not g["switch_allowed"]:
        g["notes"].append("family switch blocked: no evidence > 2 SE (neither a tuning-table gap > 2 SE in favour "
                          "of another family nor a significant validation drop since the previous decision point)")
    if degr_txt:
        g["notes"].append(degr_txt + (" -> SIGNIFICANT drop" if degr else " -> within noise"))
    for s in snapshots:
        if s["step"] == step:
            continue
        gap = s["metric"] - cur_eval["metric"]
        se = paired_se(s["correct"], cur_eval["correct"])
        if ungated or gap > GATE_Z * se:
            g["rollback_allowed"].append(s["name"])
    g["stop_allowed"] = step > 0 and (ungated or bool(g["rollback_allowed"]))
    if not g["rollback_allowed"]:
        g["notes"].append("rollback/stop blocked: no earlier snapshot is better than the current weights by > 2 "
                          "paired SE")
    g["average_allowed"] = step > 0 and not avg_active
    return g


def enforce_gates(dec, gates, cur, snapshots_by_name):
    """Turn a requested decision into the applied one. Returns (applied, gated_reason_or_None)."""
    applied, why = _enforce_gates(dec, gates, cur, snapshots_by_name)
    # v5: the weight-decay multiplier follows the lr_mult logic: taken from the decision whenever the applied action
    # takes lr_mult from the decision (initial choice, set_lr/set_wd, switch), else the current value is kept.
    cur_wd = (cur or {}).get("wd_mult", 1.0)
    from_dec = applied["action"] in ("switch", "set_lr", "set_wd", "set_nb") or cur is None
    applied["wd_mult"] = float(dec.get("wd_mult", cur_wd)) if from_dec else cur_wd
    for k in ("nb_wd_mult", "nb_lr_mult"):  # v7 per-group knobs: same rule (unused by earlier versions)
        cv = (cur or {}).get(k, 1.0)
        applied[k] = float(dec.get(k, cv)) if (from_dec or applied["action"] == "set_nb") else cv
    return applied, why


def _enforce_gates(dec, gates, cur, snapshots_by_name):
    act = dec["action"]
    if cur is None:
        fam = dec["optimizer"] if dec["optimizer"] in gates["switch_allowed"] else gates["switch_allowed"][0]
        return dict(action="switch", optimizer=fam, lr_mult=dec["lr_mult"], target=None), None
    keep = dict(action="keep", optimizer=cur["optimizer"], lr_mult=cur["lr_mult"], target=None)
    if act == "keep":
        return keep, None
    if act in ("set_lr", "set_wd", "set_nb"):  # never gated: in-place hyperparameter change, no optimizer step
        return dict(action=act, optimizer=cur["optimizer"], lr_mult=dec["lr_mult"], target=None), None
    if act == "switch":
        if dec["optimizer"] in gates["switch_allowed"]:
            return dict(action="switch", optimizer=dec["optimizer"], lr_mult=dec["lr_mult"], target=None), None
        return keep, f"switch to {dec['optimizer']} not allowed now"
    if act == "rollback":
        t = dec.get("target")
        if t in gates["rollback_allowed"] and t in snapshots_by_name:
            fam = dec["optimizer"] if dec["optimizer"] in gates["switch_allowed"] else cur["optimizer"]
            return dict(action="rollback", optimizer=fam, lr_mult=dec["lr_mult"], target=t), None
        return keep, f"rollback to {t} not allowed (not significantly better than current weights)"
    if act == "stop":
        if gates["stop_allowed"]:
            return dict(action="stop", optimizer=cur["optimizer"], lr_mult=cur["lr_mult"], target=None), None
        return keep, "stop not allowed (no evidence that training is hurting)"
    if act == "start_average":
        if gates["average_allowed"]:
            return dict(action="start_average", optimizer=cur["optimizer"], lr_mult=cur["lr_mult"], target=None), None
        return keep, "averaging already active (or step 0)"
    return keep, f"unknown action {act}"


SYSTEM_PROMPT_V2 = (
    "You are an expert deep-learning optimization engineer acting as an automatic training controller. You "
    "control ONE training run with a fixed budget of optimizer steps. At each checkpoint you read the training "
    "state and choose one action. Your only goal is the best held-out performance of the model that is finally "
    "SUBMITTED. At the end you choose which saved model is submitted: any earlier snapshot, the final weights, or "
    "the running weight average. Validation numbers are noisy: always compare differences against their "
    "standard errors (SE) and treat differences smaller than 2 SE as noise. Avoid unnecessary changes: a "
    "family switch costs a short re-warmup and only partially keeps optimizer state."
)


SYSTEM_PROMPT_V3 = (
    "You are an expert deep-learning optimization engineer acting as an automatic training controller. You "
    "control ONE training run with a fixed budget of optimizer steps. At each checkpoint you read the training "
    "state and choose one action. Your only goal is the best held-out performance of the model that is finally "
    "SUBMITTED. At the end you choose which saved model is submitted: any earlier snapshot, the final weights, the "
    "running weight average (if you started one) or one of the automatically kept exponential moving averages (EMA) "
    "of the weights. Validation numbers are noisy: when deciding whether to CHANGE training, compare differences "
    "against their standard errors (SE). Avoid unnecessary changes: a family switch costs a short re-warmup and only "
    "partially keeps optimizer state."
)
SYSTEM_PROMPT_V5 = SYSTEM_PROMPT_V3 + (
    " Besides switching optimizer families you can change two hyperparameters of the current optimizer in place at "
    "any decision point: its learning-rate multiplier (lr_mult) and its weight-decay multiplier (wd_mult). Such "
    "changes keep the optimizer state and cost no optimizer steps.")
SYSTEM_PROMPT_V6 = SYSTEM_PROMPT_V5 + (
    " Both multipliers are relative to ANCHOR values: lr_mult = 1 and wd_mult = 1 are the validated optimum of a "
    "design-time hyperparameter screen on independent development seeds; deviate from 1 only with evidence.")
SYSTEM_PROMPT_V7 = SYSTEM_PROMPT_V6 + (
    " For AdamW you can additionally set, in place, the weight-decay and learning-rate multipliers of the "
    "'normbias' parameter group (BatchNorm affine parameters and biases; nb_wd_mult, nb_lr_mult), also relative to "
    "ANCHORS whose value 1 is the validated optimum of the same screen.")
STOP_HINT = ("If you roll back and training again degrades the metric, prefer `stop` \u2014 unused budget is not "
             "penalized.")


def build_user_prompt_v2(task_desc, families, tuning_table, state_text, snapshot_text, history_text, gates,
                         steps_left, v3=False, stop_hint=False, ema_decays=(), v5=False, screen_table="",
                         family_wd=None, wd_menu=None, anchor_text="", v7=False):
    allowed = ["keep", "set_lr"] + (["set_wd"] if v5 else []) + (["set_nb"] if v7 else [])
    if gates["switch_allowed"]:
        allowed.append(f"switch (to one of {gates['switch_allowed']})")
    if gates["rollback_allowed"]:
        allowed.append(f"rollback (target one of {gates['rollback_allowed']})")
    if gates["stop_allowed"]:
        allowed.append("stop")
    if gates["average_allowed"]:
        allowed.append("start_average")
    notes = "\n".join(f"- {n}" for n in gates["notes"]) or "- (none)"
    if v3 and stop_hint:
        notes += "\n- " + STOP_HINT
    avg_txt = ("- \"start_average\": from now on keep a uniform running average of the weights (tail averaging); the "
               "average becomes an extra candidate for the final submission. Costs no optimizer steps. Can be used once.")
    if v3:
        avg_txt = ("- \"start_average\": FREE (costs no optimizer steps and does not change training): from now on keep a "
                   "uniform running average of the weights (tail averaging); it creates an extra candidate for the final "
                   "submission. Can be used once (a rollback discards it; you may then start it again).")
        if ema_decays:
            avg_txt += ("\n- In addition, exponential moving averages (EMA) of the weights with decays "
                        f"{list(ema_decays)} are kept automatically (free, reset on rollback) and are also offered as "
                        "candidates for the final submission.")
    lr_menu = LR_MULTS_V5 if v5 else LR_MULTS
    set_txt = '- "set_lr": same optimizer, new lr_mult.'
    hp_txt, screen_txt, json_wd, act_list = "", "", "", "keep|set_lr|switch|rollback|stop|start_average"
    if v5:
        set_txt = ('- "set_lr": same optimizer, new lr_mult (optional: also a new wd_mult in the same decision).\n'
                   '- "set_wd": same optimizer, new wd_mult (optional: also a new lr_mult in the same decision).\n'
                   '- set_lr / set_wd are applied IN PLACE from the next step on: the optimizer state (momentum / second '
                   'moments) is kept, there is no re-warmup, and they cost NO optimizer steps. They are always allowed.')
        wd_list = ", ".join(f"{k}: {v:g}" for k, v in (family_wd or {}).items())
        hp_txt = (f"\n- wd_mult: one of {WD_MULTS}. RELATIVE multiplier of the optimizer's (untuned, fixed) weight decay "
                  f"({wd_list}): weight decay used = family_wd[optimizer] * wd_mult (decoupled, scaled by the current "
                  f"lr). 1.0 = the default used by all static runs, 0 = no weight decay. It persists until you change it "
                  f"(also across a switch); a rollback restores the lr_mult and wd_mult that were in effect at the "
                  f"restored snapshot.")
        if anchor_text:  # v6: multipliers are relative to the screen-winner anchors
            hp_txt = (f"\n- wd_mult: one of {wd_menu or WD_MULTS}. RELATIVE multiplier of the optimizer's weight-decay "
                      f"ANCHOR (see ANCHORS below): weight decay used = wd_anchor[optimizer] * wd_mult (decoupled, scaled "
                      f"by the current lr). wd_mult = 1 is the recommended value. It persists until you change it (also "
                      f"across a switch); a rollback restores the lr_mult and wd_mult that were in effect at the restored "
                      f"snapshot. If you omit lr_mult / wd_mult, the current value is kept (1 at the start).\n"
                      f"{anchor_text}")
        screen_txt = f"\n\n## Hyperparameter screen (design-time evidence)\n{screen_table}"
        json_wd = ', "wd_mult": <number>'
        act_list = "keep|set_lr|set_wd|switch|rollback|stop|start_average"
        if v7:
            set_txt += ('\n- "set_nb": same optimizer, new nb_wd_mult and/or nb_lr_mult for the AdamW normbias group '
                        '(in place, like set_lr / set_wd; always allowed).')
            hp_txt += (f"\n- nb_wd_mult: one of {NB_WD_MULTS_V7}; nb_lr_mult: one of {NB_LR_MULTS_V7}. AdamW only: "
                       f"multipliers of the normbias-group ANCHORS (BatchNorm affine parameters and all biases; see "
                       f"ANCHORS). normbias weight decay used = weight decay of the main group x nb_wd_anchor x "
                       f"nb_wd_mult; normbias lr = lr of the main group x nb_lr_anchor x nb_lr_mult. 1 = the "
                       f"recommended value (0 for nb_wd_mult = no weight decay on the normbias group). They persist "
                       f"like wd_mult and are restored by a rollback; if omitted, the current value is kept (1 at the "
                       f"start). They have no effect for the other families.")
            json_wd = ', "wd_mult": <number>, "nb_wd_mult": <number>, "nb_lr_mult": <number>'
            act_list = "keep|set_lr|set_wd|set_nb|switch|rollback|stop|start_average"
    lr_txt = (f"- lr_mult: one of {lr_menu}. lr_mult is a RELATIVE multiplier, NOT a learning rate: lr_mult 1.0 means "
              f"exactly the tuned learning rate of that optimizer (the setting that won the static tuning), 0.5 means "
              f"half of it, 2.0 double. The learning rate used is tuned_lr[optimizer] * lr_mult * global_schedule(step); "
              f"the shared warmup + decay schedule is applied automatically (you do not need to lower lr_mult just to "
              f"anneal). The tuning table below already shows what other learning rates give for a full run "
              f"(lr_mult = lr / tuned_lr).")
    if anchor_text:
        lr_txt = (f"- lr_mult: one of {lr_menu}. lr_mult is a RELATIVE multiplier, NOT a learning rate: lr_mult 1.0 means "
                  f"exactly the ANCHOR learning rate of that optimizer (see ANCHORS below), 0.5 means half of it, 2.0 "
                  f"double. The learning rate used is anchor_lr[optimizer] * lr_mult * global_schedule(step); the shared "
                  f"warmup + decay schedule is applied automatically (you do not need to lower lr_mult just to anneal). "
                  f"lr_mult = 1 is the recommended value.")
    return f"""## Task
{task_desc}

## Action menu
- "keep": no change.
{set_txt}
- "switch": new optimizer family (first/second moments are carried over where compatible, 5-step re-warmup). Only allowed after at least {DWELL_INTERVALS} decision intervals on the current family AND when there is evidence larger than 2 SE.
- "rollback": restore the weights of an earlier snapshot (field "target", e.g. "step_64") and continue training from it with a fresh optimizer. The steps already spent stay spent. Only allowed if that snapshot is better than the current weights by > 2 SE.
- "stop": end training now and keep the remaining budget unused (only allowed when an earlier snapshot is significantly better than the current weights, i.e. training is demonstrably hurting).
{avg_txt}
- optimizer: one of {families}.
{lr_txt}{hp_txt}
- There is no separate exploration budget: this single run (or one of its snapshots) IS the submission.

## Static tuning results (seed 0, each optimizer alone for the full budget; value ± SE of the validation estimate)
{tuning_table}{screen_txt}

## Snapshots kept in memory (candidates for rollback and for the final submission)
{snapshot_text}

## Run history
{history_text}

## Current state
{state_text}
Steps remaining in budget: {steps_left}

## Rules check (computed by the training system)
{notes}
Actions allowed right now: {', '.join(allowed)}

## Your answer
Think briefly (at most 5 short sentences): is the observed difference larger than 2 SE, and does the action help the FINAL submitted model? Then output ONE JSON object on the last line, exactly in this form:
{{"action": "{act_list}", "optimizer": "<family>", "lr_mult": <number>{json_wd}, "target": "<snapshot name or null>", "reason": "<short>"}}"""


def _norm_target(t):
    if t is None:
        return None
    t = str(t).strip().lower()
    m = re.search(r"(\d+)", t)
    if t.startswith("step") or (m and t == m.group(1)):
        return f"step_{m.group(1)}" if m else t
    return t


def parse_wd_mult(val, cur_wd, menu=None):
    """v5: an invalid / off-menu wd_mult means NO change (returns (cur_wd, False)).
    v6 (menu given): a positive number is snapped to the nearest menu value on a log scale; non-numeric or <= 0
    means no change."""
    try:
        v = float(val)
    except Exception:
        return cur_wd, False
    if menu is not None:
        if not np.isfinite(v) or v <= 0:
            return cur_wd, False
        return min(menu, key=lambda m: abs(np.log(m) - np.log(v))), True
    for m in WD_MULTS:
        if abs(v - m) < 1e-6:
            return m, True
    return cur_wd, False


def parse_nb_mult(val, cur_v, menu, log=True):
    """v7: snap a numeric normbias multiplier to its menu (log scale for nb_lr, linear for nb_wd); invalid -> keep."""
    try:
        v = float(val)
    except Exception:
        return cur_v, False
    if not np.isfinite(v) or v < 0 or (log and v <= 0):
        return cur_v, False
    if log:
        return min(menu, key=lambda m: abs(np.log(m) - np.log(v))), True
    return min(menu, key=lambda m: abs(m - v)), True


def parse_decision_v2(text, families, cur, tuned_lr=None, v5=False, wd_menu=None, v7=False):
    lr_menu, acts = (LR_MULTS_V5, V5_ACTIONS) if v5 else (LR_MULTS, V2_ACTIONS)
    if v7:
        acts = V7_ACTIONS
    cur_wd = (cur or {}).get("wd_mult", 1.0)
    cands = re.findall(r"\{[^{}]*\}", text, flags=re.S)
    for c in reversed(cands):
        d = None
        for s in (c, c.replace("'", '"'), re.sub(r":\s*null", ': "null"', c)):
            try:
                d = json.loads(s)
                break
            except Exception:
                continue
        if d is None:
            continue
        act = str(d.get("action", "keep")).strip().lower()
        if act not in acts:
            act = "keep"
        fam = str(d.get("optimizer", cur["optimizer"] if cur else families[0])).strip().lower()
        if fam not in families:
            fam = cur["optimizer"] if cur else families[0]
        try:
            mult = float(d.get("lr_mult", cur["lr_mult"] if cur else 1.0))
        except Exception:
            mult = cur["lr_mult"] if cur else 1.0
        raw_mult = mult
        if tuned_lr and all(abs(mult - m) > 1e-9 for m in lr_menu) and mult < 0.2:
            mult = mult / tuned_lr[fam]
        mult = min(lr_menu, key=lambda m: abs(np.log(m) - np.log(max(mult, 1e-6))))
        extra = {}
        if v5:
            wd, wd_ok = parse_wd_mult(d.get("wd_mult", cur_wd), cur_wd, wd_menu)
            extra = dict(wd_mult=wd, raw_wd_mult=d.get("wd_mult"), wd_parse_ok=wd_ok)
        if v7:
            for k, menu, lg in (("nb_wd_mult", NB_WD_MULTS_V7, False), ("nb_lr_mult", NB_LR_MULTS_V7, True)):
                cv = (cur or {}).get(k, 1.0)
                v, ok = parse_nb_mult(d.get(k, cv), cv, menu, lg)
                extra.update({k: v, f"raw_{k}": d.get(k), f"{k}_parse_ok": ok})
        if cur is not None and act == "switch" and fam == cur["optimizer"]:
            if mult != cur["lr_mult"]:
                act = "set_lr"
            elif v5 and extra["wd_mult"] != cur_wd:
                act = "set_wd"
            elif v7 and any(extra[k] != cur.get(k, 1.0) for k in ("nb_wd_mult", "nb_lr_mult")):
                act = "set_nb"
            else:
                act = "keep"
        tgt = d.get("target")
        tgt = None if tgt in (None, "null", "") else _norm_target(tgt)
        return dict(action=act, optimizer=fam, lr_mult=mult, target=tgt, reason=str(d.get("reason", ""))[:300],
                    parse_ok=True, raw_lr_mult=raw_mult, **extra)
    extra = dict(wd_mult=cur_wd) if v5 else {}
    if v7:
        extra.update(nb_wd_mult=(cur or {}).get("nb_wd_mult", 1.0), nb_lr_mult=(cur or {}).get("nb_lr_mult", 1.0))
    if cur is None:
        return dict(action="switch", optimizer=families[0], lr_mult=1.0, target=None, reason="parse failure",
                    parse_ok=False, **extra)
    return dict(action="keep", optimizer=cur["optimizer"], lr_mult=cur["lr_mult"], target=None,
                reason="parse failure", parse_ok=False, **extra)


def build_select_prompt(task_desc, candidate_text, metric_desc):
    return f"""## Task
{task_desc}

## Final decision: choose the model to SUBMIT
Training is over. The submitted model will be evaluated on unseen held-out data from the same distribution as the validation set. Candidates (all numbers are on the train-carved validation set; {metric_desc}):
{candidate_text}

Differences smaller than 2 SE are noise. Choose the candidate with the best expected held-out performance.

## Your answer
Think briefly (at most 4 short sentences), then output ONE JSON object on the last line, exactly in this form:
{{"select": "<candidate name>", "reason": "<short>"}}"""


SELECT_RULE_V3 = ("Submit the DEFAULT (highest validation metric) unless another candidate is \u2265 2 paired SE "
                  "better on the metric. Being 'within noise' is not a reason to prefer a lower-scoring candidate.")


def rank_candidates(cands):
    """Candidates sorted by validation metric (desc), ties -> lower validation loss (same rule as best_candidate)."""
    return sorted(cands, key=lambda c: (round(c["metric"], 6), -c["val_loss"]), reverse=True)


def select_candidate_text(cands, metric_short):
    ranked = rank_candidates(cands)
    top = ranked[0]
    lines = [f"rank | name | trained steps | how obtained | {metric_short} ± SE | diff vs DEFAULT ({top['name']}) ± "
             f"paired SE | val loss"]
    for i, c in enumerate(ranked):
        d, se = c["metric"] - top["metric"], paired_se(c["correct"], top["correct"])
        lines.append(f"{i + 1} | {c['name']}{'  <-- DEFAULT' if i == 0 else ''} | {c['trained_steps']} | {c['optimizer']} | "
                     f"{_fmt_pm(c['metric'], c['se'])} | {d:+.4f} ± {se:.4f} | {c['val_loss']:.4f}")
    return "\n".join(lines)


def build_select_prompt_v3(task_desc, candidate_text, metric_desc):
    return f"""## Task
{task_desc}

## Final decision: choose the model to SUBMIT
Training is over. The submitted model will be evaluated on unseen held-out data from the same distribution as the validation set. Candidates, ranked by validation metric (all numbers are on the train-carved validation set; {metric_desc}):
{candidate_text}

{SELECT_RULE_V3}

## Your answer
Think briefly (at most 4 short sentences), then output ONE JSON object on the last line, exactly in this form:
{{"select": "<candidate name>", "reason": "<short>"}}"""


def select_gate(cands, requested):
    """v3 select gate (same style as the training gates): the validation argmax (ties -> lower val loss) is the
    DEFAULT; a different requested candidate is applied only if it is >= 2 paired SE better than the DEFAULT on the
    validation metric, otherwise the DEFAULT is applied. Returns (applied_name, gate_status, gate_reason, default)."""
    default = best_candidate(cands)
    if requested == default:
        return default, "applied", "requested = DEFAULT (validation argmax)", default
    by = {c["name"]: c for c in cands}
    r, b = by.get(requested), by[default]
    if r is None:
        return default, "overridden", f"requested {requested!r} is not a candidate", default
    gap, se = r["metric"] - b["metric"], paired_se(r["correct"], b["correct"])
    if gap > 0 and gap >= GATE_Z * se:
        return requested, "applied", f"requested is {gap:+.4f} (>= 2 x paired SE {se:.4f}) better than DEFAULT", default
    return default, "overridden", (f"requested {requested} is {gap:+.4f} vs DEFAULT {default} (paired SE {se:.4f}): "
                                   f"not >= 2 paired SE better -> DEFAULT applied"), default


def parse_select(text, names, aliases=None):
    """aliases: e.g. {"final": "step_1080", "avg": "average"}."""
    aliases = dict(aliases or {})
    for c in reversed(re.findall(r"\{[^{}]*\}", text, flags=re.S)):
        try:
            d = json.loads(c)
        except Exception:
            try:
                d = json.loads(c.replace("'", '"'))
            except Exception:
                continue
        s = str(d.get("select", "")).strip().lower()
        s = aliases.get(s, s)
        if s not in names:
            s = aliases.get(_norm_target(s), _norm_target(s))
        if s in names:
            return dict(select=s, reason=str(d.get("reason", ""))[:300], parse_ok=True)
    return None


def best_candidate(cands):
    """Fixed rule: highest validation metric; ties -> lower validation loss."""
    return max(cands, key=lambda c: (round(c["metric"], 6), -c["val_loss"]))["name"]


class LLMControllerV2:
    """version="v2": original agent v2.  version="v3": argmax-anchored select prompt (+ select gate applied by
    run_v2), stop hint, free-candidate (average / EMA) hints."""

    def __init__(self, llm, task_desc, families, tuning_table, tuned_lr=None, metric_desc="", version="v2",
                 screen_table="", family_wd=None, anchor_text=""):
        self.llm, self.task_desc, self.families = llm, task_desc, list(families)
        self.tuning_table, self.tuned_lr, self.metric_desc = tuning_table, tuned_lr, metric_desc
        self.version = version
        self.v5 = version in ("v5", "v6", "v7")
        self.v7 = version == "v7"
        self.wd_menu = WD_MULTS_V6 if version in ("v6", "v7") else None
        self.anchor_text = anchor_text if version in ("v6", "v7") else ""
        self.screen_table, self.family_wd = screen_table, family_wd
        self.system = {"v3": SYSTEM_PROMPT_V3, "v5": SYSTEM_PROMPT_V5, "v6": SYSTEM_PROMPT_V6,
                       "v7": SYSTEM_PROMPT_V7}.get(version, SYSTEM_PROMPT_V2)

    def decide(self, obs):
        user = build_user_prompt_v2(self.task_desc, self.families, self.tuning_table, obs["state_text"],
                                    obs["snapshot_text"], obs["history_text"], obs["gates"],
                                    obs["total_steps"] - obs["step"], v3=(self.version in ("v3", "v5", "v6", "v7")),
                                    stop_hint=obs.get("stop_hint", False), ema_decays=obs.get("ema_decays", ()),
                                    v5=self.v5, screen_table=self.screen_table, family_wd=self.family_wd,
                                    wd_menu=self.wd_menu, anchor_text=self.anchor_text, v7=self.v7)
        resp = self.llm.chat(self.system, user)
        d = parse_decision_v2(resp, self.families, obs.get("current"), self.tuned_lr, v5=self.v5, wd_menu=self.wd_menu,
                              v7=self.v7)
        d["prompt"], d["response"] = user, resp
        return d

    def select(self, sobs):
        if self.version in ("v3", "v5", "v6", "v7"):
            user = build_select_prompt_v3(self.task_desc, sobs["candidate_text_v3"], self.metric_desc)
        else:
            user = build_select_prompt(self.task_desc, sobs["candidate_text"], self.metric_desc)
        resp = self.llm.chat(self.system, user, max_new_tokens=300)
        names = [c["name"] for c in sobs["candidates"]]
        d = parse_select(resp, names, sobs.get("aliases"))
        if d is None:
            d = dict(select=best_candidate(sobs["candidates"]), reason="parse failure -> best validation candidate",
                     parse_ok=False)
        d["prompt"], d["response"] = user, resp
        return d


class SnapshotSelectController:
    """control_snapshot_select: static `family` at its tuned LR for the whole run, plus the same
    snapshot / average / select mechanism driven by a fixed rule (no LLM): start the running average
    at the first decision point at or after `avg_start_frac` of the budget; never roll back or stop;
    submit the candidate with the best validation metric."""

    def __init__(self, family, avg_start_frac=2 / 3):
        self.family, self.frac, self.started = family, avg_start_frac, False

    def decide(self, obs):
        if obs.get("current") is None:
            return dict(action="switch", optimizer=self.family, lr_mult=1.0, target=None, reason="fixed rule: static")
        if not self.started and obs["step"] >= self.frac * obs["total_steps"] - 1e-9:
            self.started = True
            return dict(action="start_average", optimizer=self.family, lr_mult=1.0, target=None,
                        reason="fixed rule: start tail average at 2/3 of budget")
        return dict(action="keep", optimizer=self.family, lr_mult=1.0, target=None, reason="fixed rule: keep")

    def select(self, sobs):
        return dict(select=best_candidate(sobs["candidates"]), reason="fixed rule: best validation candidate",
                    parse_ok=True)


class HparamPolicyController:
    """Agent-v5 hyperparameter screen / control_hparam_policy: one family (AdamW) at its tuned LR for the whole run,
    with a fixed (lr_mult, wd_mult) schedule. policy = [(start_fraction_of_budget, lr_mult, wd_mult), ...]; applied
    at the first decision point at or after each start fraction. Never switches, rolls back, stops or averages
    (the shadow EMAs are kept by run_v2 as for the agent); submits the validation argmax (same rule as the select
    gate's DEFAULT)."""

    # v7: policy entries may have 5 fields (frac, lr_mult, wd_mult, nb_wd_mult, nb_lr_mult); 3-field entries mean
    # nb_wd_mult = nb_lr_mult = 1 (identical to the v5/v6 behaviour).

    def __init__(self, policy, family="adamw", name="policy"):
        self.policy = sorted(tuple(p) + (1.0, 1.0)[:5 - len(p)] for p in policy)
        self.family, self.name = family, name

    def target5(self, step, total):
        t = (1.0, 1.0, 1.0, 1.0)
        for f, *rest in self.policy:
            if step >= f * total - 1e-9:
                t = tuple(float(x) for x in rest)
        return t

    def target(self, step, total):
        return self.target5(step, total)[:2]

    def decide(self, obs):
        lr, wd, nbw, nbl = self.target5(obs["step"], obs["total_steps"])
        cur = obs.get("current")
        if cur is None:
            act = "switch"
        elif lr != cur["lr_mult"]:
            act = "set_lr"
        elif wd != cur.get("wd_mult", 1.0):
            act = "set_wd"
        elif nbw != cur.get("nb_wd_mult", 1.0) or nbl != cur.get("nb_lr_mult", 1.0):
            act = "set_nb"
        else:
            act = "keep"
        return dict(action=act, optimizer=self.family, lr_mult=lr, wd_mult=wd, nb_wd_mult=nbw, nb_lr_mult=nbl,
                    target=None, reason=f"fixed hyperparameter policy {self.name}")

    def select(self, sobs):
        return dict(select=best_candidate(sobs["candidates"]), reason="fixed rule: best validation candidate",
                    parse_ok=True)


class ScriptedTestController:
    """Smoke-test only: exercises every v2 action in a fixed order (gates disabled by the loop)."""
    SCRIPT = [("switch", "adamw", None), ("start_average", "adamw", None), ("switch", "muon", None),
              ("rollback", "muon", "step_0"), ("switch", "adamw", None), ("stop", "adamw", None)]

    def __init__(self):
        self.i = 0

    def decide(self, obs):
        act, fam, tgt = self.SCRIPT[min(self.i, len(self.SCRIPT) - 1)]
        self.i += 1
        return dict(action=act, optimizer=fam, lr_mult=1.0, target=tgt, reason="scripted smoke test")

    def select(self, sobs):
        # requests the first candidate (step_0) so that the v3 select gate's override path is exercised
        return dict(select=sobs["candidates"][0]["name"], reason="scripted: request step_0", parse_ok=True)


# ---------------------------------------------------------------------------------------------
# Generic v2 training driver.  `env` supplies the task: total, dec_every, metric_short, metric_desc,
# base_reference (bool), describe_step(step), evaluate(), snapshot(), restore(w), new_optimizer(fam),
# schedule(step), train_step(step, opt, factor) -> dict(loss, gn, ur|None), avg_start(), avg_update(),
# load_average(), extra_state_lines(ev).
# v3 only: ema_decays (tuple), ema_init() (start/reset all shadow EMAs from the current weights), ema_update(),
# ema_load(decay) (load the bias-corrected EMA into the model; CIFAR also recalibrates BatchNorm), ema_clear().
# ---------------------------------------------------------------------------------------------
def _fmt_pm(m, s, nd=4):
    return f"{m:.{nd}f} ± {s:.{nd}f}"


def _snapshot_text(snaps, ev, metric_short):
    if not snaps:
        return "(none yet)"
    lines = [f"name | trained steps | optimizer used to reach it | {metric_short} ± SE | vs current weights "
             f"(diff ± paired SE) | val loss"]
    for s in snaps:
        d = s["metric"] - ev["metric"]
        se = paired_se(s["correct"], ev["correct"])
        lines.append(f"{s['name']} | {s['trained_steps']} | {s['optimizer']} | {_fmt_pm(s['metric'], s['se'])} | "
                     f"{d:+.4f} ± {se:.4f} | {s['val_loss']:.4f}")
    return "\n".join(lines)


def _history_text(hist, metric_short, v5=False, v7=False):
    if not hist:
        return "(no decisions yet)"
    if v7:
        lines = [f"step | optimizer | lr_mult | wd_mult | nb_wd_mult | nb_lr_mult | train_loss(last window) | "
                 f"{metric_short} ± SE | val_loss | action"]
        for h in hist:
            lines.append(f"{h['step']} | {h['optimizer']} | {h['lr_mult']} | {h['wd_mult']:g} | {h['nb_wd_mult']:g} | "
                         f"{h['nb_lr_mult']:g} | {h['train_loss']} | {_fmt_pm(h['metric'], h['se'])} | "
                         f"{h['val_loss']:.4f} | {h['action']}")
        return "\n".join(lines)
    if v5:
        lines = [f"step | optimizer | lr_mult | wd_mult | train_loss(last window) | {metric_short} ± SE | val_loss | "
                 f"action"]
        for h in hist:
            lines.append(f"{h['step']} | {h['optimizer']} | {h['lr_mult']} | {h['wd_mult']:g} | {h['train_loss']} | "
                         f"{_fmt_pm(h['metric'], h['se'])} | {h['val_loss']:.4f} | {h['action']}")
        return "\n".join(lines)
    lines = [f"step | optimizer | lr_mult | train_loss(last window) | {metric_short} ± SE | val_loss | action"]
    for h in hist:
        lines.append(f"{h['step']} | {h['optimizer']} | {h['lr_mult']} | {h['train_loss']} | "
                     f"{_fmt_pm(h['metric'], h['se'])} | {h['val_loss']:.4f} | {h['action']}")
    return "\n".join(lines)


def run_v2(env, ctrl, families, tuning, tuned_lr, tag="", ungated=False, version="v2"):
    """Run one controlled training trajectory with snapshots / rollback / stop / averaging / select.

    version="v3" adds: shadow weight EMAs (env.ema_decays, free, reset on rollback) offered as final candidates,
    a stop hint in the decision prompt, a validation-ranked select prompt and the select gate (DEFAULT = validation
    argmax unless the requested candidate is >= 2 paired SE better).  Optimizer-step accounting is unchanged.

    Returns dict(records, curve, optimizer_steps, selected, candidates, stopped_at, action_counts)."""
    from optim_lib import REWARM_V2, group_hparams, set_group_hparams, set_wd_mult, transfer_state  # noqa
    total, dec_every, ms = env.total, env.dec_every, env.metric_short
    cur, opt, last_change, rewarm_start = None, None, 0, None
    snaps, hist, records, curve = [], [], [], []
    avg_active, avg_start_step, prev_eval, win = False, None, None, []
    steps_done, stopped_at, step = 0, None, 0
    v5 = version in ("v5", "v6", "v7")  # v5 = v3 + in-place lr_mult / wd_mult (set_lr, set_wd); v6 = v5 + anchors
    v7 = version == "v7"  # v7 = v6 + per-group normbias knobs (set_nb); env.nb_anchor = (nb_wd*, nb_lr*)
    v3 = version in ("v3", "v5", "v6", "v7")
    nb_anchor = tuple(getattr(env, "nb_anchor", (1.0, 1.0)))
    ema_decays = tuple(getattr(env, "ema_decays", ())) if v3 else ()
    ema_since = 0
    if ema_decays:
        env.ema_init()
    while step < total:
        if step % dec_every == 0:
            ev = env.evaluate()
            curve.append(dict(step=step, optimizer_steps=steps_done, metric=round(ev["metric"], 4),
                              val_loss=round(ev["val_loss"], 4)))
            snaps.append(dict(name=f"step_{step}", step=step, trained_steps=steps_done, metric=ev["metric"],
                              se=ev["se"], correct=ev["correct"], val_loss=ev["val_loss"],
                              optimizer=(cur["optimizer"] if cur else "none (initial weights)"),
                              lr_mult=(cur["lr_mult"] if cur else 1.0),
                              wd_mult=(cur.get("wd_mult", 1.0) if cur else 1.0),  # hparams in effect (v5 rollback)
                              nb_wd_mult=(cur.get("nb_wd_mult", 1.0) if cur else 1.0),
                              nb_lr_mult=(cur.get("nb_lr_mult", 1.0) if cur else 1.0),
                              weights=env.snapshot()))
            gates = compute_gates(step, dec_every, cur, last_change, ev, prev_eval, snaps, tuning, families,
                                  avg_active, ungated)
            lines = [env.describe_step(step)]
            if cur is None:
                lines.append("No optimizer chosen yet: this is the initial choice (use action \"switch\").")
            else:
                tl = [w["loss"] for w in win]
                urs = [w["ur"] for w in win if w.get("ur") is not None]
                lines += [f"current optimizer: {cur['optimizer']}, lr_mult {cur['lr_mult']} (effective lr "
                          f"{tuned_lr[cur['optimizer']] * cur['lr_mult'] * env.schedule(step):.3g})"
                          + (f", wd_mult {cur['wd_mult']:g} (weight decay {opt.param_groups[0]['weight_decay']:.3g})"
                             if v5 else "")
                          + (f", nb_wd_mult {cur['nb_wd_mult']:g}, nb_lr_mult {cur['nb_lr_mult']:g} (normbias weight "
                             f"decay {group_hparams(opt).get('normbias', {}).get('weight_decay', float('nan')):.3g})"
                             if v7 else ""),
                          f"train loss (mean of last {len(tl)} steps): {np.mean(tl):.4f}"
                          + (f"; previous window: {hist[-1]['train_loss']}" if hist and hist[-1]['train_loss'] != "n/a"
                             else ""),
                          f"grad norm (mean / last): {np.mean([w['gn'] for w in win]):.3f} / {win[-1]['gn']:.3f}",
                          f"update/param RMS ratio (mean): {np.mean(urs) if urs else float('nan'):.2e}"]
            lines.append(f"validation now: {ms} {_fmt_pm(ev['metric'], ev['se'])}; val loss {ev['val_loss']:.4f}"
                         + (f" ± {ev['loss_se']:.4f}" if ev.get("loss_se") is not None else ""))
            lines += env.extra_state_lines(ev)
            if env.base_reference and step > 0:
                b = snaps[0]
                d, se = ev["metric"] - b["metric"], paired_se(ev["correct"], b["correct"])
                verdict = ("YES, significantly better than the base model" if d > GATE_Z * se else
                           "NO, significantly WORSE than the base model" if -d > GATE_Z * se else
                           "unclear (difference within 2 SE)")
                lines.append(f"Is training helping? step-0 base model (no fine-tuning) {ms} "
                             f"{_fmt_pm(b['metric'], b['se'])}; current - base = {d:+.4f} (paired SE {se:.4f}) "
                             f"-> {verdict}")
            if avg_active:
                lines.append(f"running weight average active since step {avg_start_step}")
            if ema_decays:
                lines.append(f"shadow weight EMAs (decays {list(ema_decays)}) running since step {ema_since} "
                             f"(final-submission candidates; free)")
            obs = dict(step=step, total_steps=total, current=cur, state_text="\n".join(lines),
                       snapshot_text=_snapshot_text(snaps, ev, ms), history_text=_history_text(hist, ms, v5, v7), gates=gates,
                       stop_hint=(v3 and cur is not None and bool(gates["rollback_allowed"])), ema_decays=ema_decays)
            dec = ctrl.decide(obs)
            applied, gated = enforce_gates(dec, gates, cur, {s["name"]: s for s in snaps})
            fam, mult, act = applied["optimizer"], float(applied["lr_mult"]), applied["action"]
            wdm = float(applied.get("wd_mult", 1.0)) if v5 else 1.0
            nbw = float(applied.get("nb_wd_mult", 1.0)) if v7 else 1.0
            nbl = float(applied.get("nb_lr_mult", 1.0)) if v7 else 1.0
            carried, new_ref = None, ev
            if cur is None:
                opt = env.new_optimizer(fam)
                act, last_change, rewarm_start = "init", step, None
            elif act == "switch":
                new = env.new_optimizer(fam)
                carried = transfer_state(opt, new)
                del opt
                opt, last_change, rewarm_start = new, step, step
            elif act == "rollback":
                tgt = next(s for s in snaps if s["name"] == applied["target"])
                env.restore(tgt["weights"])
                if v5:  # restore the hyperparameters that were in effect at the snapshot
                    mult, wdm = float(tgt["lr_mult"]), float(tgt["wd_mult"])
                if v7:
                    nbw, nbl = float(tgt["nb_wd_mult"]), float(tgt["nb_lr_mult"])
                del opt
                opt = env.new_optimizer(fam)
                rewarm_start = step
                if fam != cur["optimizer"]:
                    last_change = step
                if avg_active:  # the average contains discarded weights: drop it (agent may restart it)
                    avg_active, avg_start_step = False, None
                    env.avg_reset()
                if ema_decays:  # same for the shadow EMAs: restart them from the restored weights
                    env.ema_init()
                    ema_since = step
                new_ref = tgt
            elif act == "stop":
                stopped_at = step
            elif act == "start_average":
                env.avg_start()
                avg_active, avg_start_step = True, step
            if v7:
                if act in ("keep", "set_lr", "set_wd", "set_nb"):  # label by what actually changed
                    act = ("set_lr" if mult != cur["lr_mult"] else
                           "set_wd" if wdm != cur["wd_mult"] else
                           "set_nb" if (nbw != cur["nb_wd_mult"] or nbl != cur["nb_lr_mult"]) else "keep")
                # in place; no optimizer step, optimizer state untouched; normbias knobs = anchor x agent multiplier
                set_group_hparams(opt, wdm, nb_anchor[0] * nbw, nb_anchor[1] * nbl)
            elif v5:
                if act in ("keep", "set_lr", "set_wd"):  # label by what actually changed
                    act = ("set_lr" if mult != cur["lr_mult"] else
                           "set_wd" if wdm != cur["wd_mult"] else "keep")
                set_wd_mult(opt, wdm)  # in place; no optimizer step, optimizer state untouched
            if v7:
                cur = dict(optimizer=fam, lr_mult=mult, wd_mult=wdm, nb_wd_mult=nbw, nb_lr_mult=nbl)
            else:
                cur = dict(optimizer=fam, lr_mult=mult, wd_mult=wdm) if v5 else dict(optimizer=fam, lr_mult=mult)
            hist.append(dict(step=step, optimizer=fam, lr_mult=mult, wd_mult=wdm, nb_wd_mult=nbw, nb_lr_mult=nbl,
                             train_loss=(round(float(np.mean([w["loss"] for w in win])), 4) if win else "n/a"),
                             metric=ev["metric"], se=ev["se"], val_loss=ev["val_loss"],
                             action=act + (f"({applied['target']})" if act == "rollback" else "")
                             + (f" [requested {dec['action']} -> blocked]" if gated else "")))
            rec = dict(step=step, optimizer=fam, action=act, lr_mult=mult, target=applied.get("target"),
                       stop_hint=obs["stop_hint"],
                       requested_action=dec["action"], requested_optimizer=dec.get("optimizer"),
                       requested_target=dec.get("target"), gated=gated, gates={k: v for k, v in gates.items()},
                       optimizer_steps_so_far=steps_done, val_metric=ev["metric"], val_se=ev["se"],
                       val_loss=ev["val_loss"], carried_state=carried, observation=obs["state_text"],
                       snapshots=obs["snapshot_text"], reason=dec.get("reason", ""))
            if v5:
                rec.update(wd_mult=wdm, weight_decay=opt.param_groups[0]["weight_decay"],
                           lr=opt.param_groups[0]["base_lr"] * mult,  # absolute peak lr (before the global schedule)
                           lr_now=opt.param_groups[0]["base_lr"] * mult * env.schedule(step),
                           requested_lr_mult=dec.get("lr_mult"), requested_wd_mult=dec.get("wd_mult"))
            if v7:  # absolute per-group values (peak lr, before the global schedule)
                gh = group_hparams(opt, mult)
                nbg = gh.get("normbias", gh.get("main", next(iter(gh.values()))))
                rec.update(nb_wd_mult=nbw, nb_lr_mult=nbl, nb_weight_decay=nbg["weight_decay"], nb_lr=nbg["lr"],
                           group_hparams=gh, requested_nb_wd_mult=dec.get("nb_wd_mult"),
                           requested_nb_lr_mult=dec.get("nb_lr_mult"))
            for k in ("prompt", "response", "parse_ok", "raw_lr_mult", "raw_wd_mult", "wd_parse_ok", "raw_nb_wd_mult",
                      "raw_nb_lr_mult", "nb_wd_mult_parse_ok", "nb_lr_mult_parse_ok"):
                if k in dec:
                    rec[k] = dec[k]
            records.append(rec)
            if tag:
                print(f"[{tag}] step {step} -> {act} {fam} x{mult}" + (f" wd x{wdm:g}" if v5 else "")
                      + (f" nb_wd x{nbw:g} nb_lr x{nbl:g}" if v7 else "") + (f" target {applied['target']}" if
                      applied.get("target") else "") + (f" (requested {dec['action']}: {gated})" if gated else "")
                      + f" | val {ev['metric']:.4f}±{ev['se']:.4f} | {dec.get('reason', '')[:100]}", flush=True)
            prev_eval, win = new_ref, []
            if stopped_at is not None:
                break
        rw = 1.0 if rewarm_start is None else min(1.0, (step - rewarm_start + 1) / REWARM_V2)
        win.append(env.train_step(step, opt, env.schedule(step) * cur["lr_mult"] * rw))
        steps_done += 1
        if avg_active:
            env.avg_update()
        if ema_decays:
            env.ema_update()
        step += 1
    del opt
    # ---------------- final candidates ----------------
    cands = [dict(name=s["name"], trained_steps=s["trained_steps"], optimizer=s["optimizer"], metric=s["metric"],
                  se=s["se"], val_loss=s["val_loss"], correct=s["correct"], weights=s["weights"]) for s in snaps]
    final_w = None
    if stopped_at is None:
        ev = env.evaluate()
        final_w = env.snapshot()
        curve.append(dict(step=step, optimizer_steps=steps_done, metric=round(ev["metric"], 4),
                          val_loss=round(ev["val_loss"], 4)))
        cands.append(dict(name=f"step_{step}", trained_steps=steps_done,
                          optimizer=f"{cur['optimizer']} (final weights at the end of training)", metric=ev["metric"],
                          se=ev["se"], val_loss=ev["val_loss"], correct=ev["correct"], weights=final_w))
    if avg_active or ema_decays:
        if final_w is None:
            final_w = env.snapshot()
    if avg_active:
        env.load_average()
        ev = env.evaluate()
        cands.append(dict(name="average", trained_steps=steps_done, optimizer=f"uniform average of weights from "
                          f"step {avg_start_step} to {steps_done}", metric=ev["metric"], se=ev["se"],
                          val_loss=ev["val_loss"], correct=ev["correct"], weights=env.snapshot()))
        env.restore(final_w)
        env.avg_reset()
    for dcy in ema_decays:
        env.ema_load(dcy)
        ev = env.evaluate()
        cands.append(dict(name=f"ema_{dcy:g}", trained_steps=steps_done,
                          optimizer=f"EMA (decay {dcy:g}, bias-corrected) of weights since step {ema_since}"
                          + getattr(env, "ema_note", ""), metric=ev["metric"], se=ev["se"],
                          val_loss=ev["val_loss"], correct=ev["correct"], weights=env.snapshot()))
        env.restore(final_w)
    if ema_decays:
        env.ema_clear()
    best = max(cands, key=lambda c: c["metric"])
    lines = [f"name | trained steps | how obtained | {ms} ± SE | diff vs best candidate ({best['name']}) ± paired SE "
             f"| val loss"]
    for c in cands:
        d, se = c["metric"] - best["metric"], paired_se(c["correct"], best["correct"])
        lines.append(f"{c['name']} | {c['trained_steps']} | {c['optimizer']} | {_fmt_pm(c['metric'], c['se'])} | "
                     f"{d:+.4f} ± {se:.4f} | {c['val_loss']:.4f}")
    aliases = {"average": "average", "avg": "average", "averaged": "average"}
    if stopped_at is None:
        aliases.update({"final": f"step_{step}", "last": f"step_{step}"})
    if len(ema_decays) == 1:
        aliases["ema"] = f"ema_{ema_decays[0]:g}"
    sobs = dict(candidates=cands, candidate_text="\n".join(lines), aliases=aliases)
    if v3:
        sobs["candidate_text_v3"] = select_candidate_text(cands, ms)
    sel = ctrl.select(sobs)
    gate_fields = {}
    if v3:
        applied_name, gstat, greason, default = select_gate(cands, sel["select"])
        gate_fields = dict(requested_select=sel["select"], select_gate=gstat, select_gate_reason=greason,
                           default_candidate=default)
    else:
        applied_name = sel["select"]
    chosen = next(c for c in cands if c["name"] == applied_name)
    env.restore(chosen["weights"])
    rec = dict(step=steps_done, optimizer=(cur["optimizer"] if cur else "none"), action="select",
               selected=chosen["name"], selected_val_metric=chosen["metric"], **gate_fields,
               optimizer_steps_so_far=steps_done,
               candidates=[{k: v for k, v in c.items() if k not in ("weights", "correct")} for c in cands],
               observation=sobs.get("candidate_text_v3", sobs["candidate_text"]), reason=sel.get("reason", ""),
               agent_version=version)
    if v5 and cur is not None:
        rec.update(lr_mult=cur["lr_mult"], wd_mult=cur["wd_mult"])
        if v7:
            rec.update(nb_wd_mult=cur["nb_wd_mult"], nb_lr_mult=cur["nb_lr_mult"])
    for k in ("prompt", "response", "parse_ok"):
        if k in sel:
            rec[k] = sel[k]
    records.append(rec)
    if tag:
        print(f"[{tag}] SELECT {chosen['name']} (val {chosen['metric']:.4f}); steps used {steps_done}/{total} | "
              + (f"requested {gate_fields['requested_select']} -> gate {gate_fields['select_gate']} | " if v3 else "")
              + f"{sel.get('reason', '')[:120]}\n" + sobs.get("candidate_text_v3", sobs["candidate_text"]), flush=True)
    from collections import Counter
    out = dict(records=records, curve=curve, optimizer_steps=steps_done, selected=chosen["name"],
               selected_val_metric=chosen["metric"], selected_val_loss=chosen["val_loss"], stopped_at=stopped_at,
               candidates=rec["candidates"], action_counts=dict(Counter(r["action"] for r in records)),
               select_gate={k: rec[k] for k in ("requested_select", "select_gate", "default_candidate") if k in rec},
               agent_version=version,
               decisions=[dict(step=r["step"], optimizer=r["optimizer"], lr_mult=r.get("lr_mult"), action=r["action"],
                               target=r.get("target") or r.get("selected"),
                               **({"wd_mult": r.get("wd_mult"), "lr": r.get("lr"), "weight_decay": r.get("weight_decay")}
                                  if v5 else {}),
                               **({"nb_wd_mult": r.get("nb_wd_mult"), "nb_lr_mult": r.get("nb_lr_mult"),
                                   "nb_weight_decay": r.get("nb_weight_decay"), "nb_lr": r.get("nb_lr")}
                                  if v7 else {})) for r in records])
    for s in snaps:
        s.pop("weights", None)
    del snaps, cands
    return out
