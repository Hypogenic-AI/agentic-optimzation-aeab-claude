"""CIFAR-10: static-optimizer LR tuning, static baselines, agentic controller and controls.

Stages (run inside a Slurm GPU job):
  python src/cifar_experiment.py --stage tune     # LR grid per family on 45k/5k split (seed 0)
  python src/cifar_experiment.py --stage final    # all methods x seeds, saves checkpoints
  python src/cifar_experiment.py --stage screen   # agent-v6 hparam screen (dev seeds 100-115, validation only)
  python src/cifar_experiment.py --stage promote  # agent-v6 validation-only replacement guard (v6 vs archived v3)
  python src/cifar_experiment.py --stage screen7   # agent-v7 two-stage per-group screen (discovery + confirmation)
  python src/cifar_experiment.py --stage integrity # val acc of every manifest ckpt vs its row (+ on-disk agentic val)
  python src/cifar_experiment.py --stage promote7  # agent-v7 guard vs the CURRENTLY ON-DISK agentic checkpoints
  add --smoke for a tiny end-to-end check.

Everything (training, tuning, agent decisions) uses only the CIFAR-10 *train* split
(45k train / 5k validation carved with a fixed permutation). The test split is only used
for a final job-side report number (the post-run scorer is authoritative).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent import (FixedSwitchController, HparamPolicyController, LLMController, LLMControllerV2,  # noqa: E402
                   LocalLLM, RandomController, ScriptedTestController, SnapshotSelectController, StaticController,
                   binom_se, run_v2)
from cifar_model import CifarNet, normalize_uint8_hwc, tta_logits  # noqa: E402
from optim_lib import FAMILIES, build_optimizer, set_lr  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "data", "cifar10_uint8.npz")
RES = os.path.join(ROOT, "results")
WD = {"sgd": 5e-4, "adamw": 0.1, "lion": 1.0, "muon": 0.1}
LR_GRID = {
    "sgd": [0.025, 0.05, 0.1, 0.2, 0.4],
    "adamw": [5e-4, 1e-3, 2e-3, 4e-3, 8e-3],
    "lion": [5e-5, 1e-4, 2e-4, 4e-4, 8e-4],
    "muon": [1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2],
}
BATCH = 500
EPOCHS = 12
REWARM = 20

# ---- Agent v6 hyperparameter screen (PRE-REGISTERED: grid, seeds and decision rule fixed before the job ran) ----
# Each policy: AdamW, constant (lr_mult, wd_mult) from step 0 relative to the static AdamW setting (tuned lr, wd 0.1),
# full 1080-step budget, fixed schedule. Format [(start_fraction_of_budget, lr_mult, wd_mult)].
SCREEN_POLICIES = {
    "a_baseline": dict(policy=[(0.0, 1.0, 1.0)], desc="lr x1, wd x1 (= static adamw trajectory)"),
    "b_wd2": dict(policy=[(0.0, 1.0, 2.0)], desc="lr x1, wd x2"),
    "c_wd3": dict(policy=[(0.0, 1.0, 3.0)], desc="lr x1, wd x3"),
    "d_wd4": dict(policy=[(0.0, 1.0, 4.0)], desc="lr x1, wd x4"),
    "e_wd6": dict(policy=[(0.0, 1.0, 6.0)], desc="lr x1, wd x6"),
    "f_lr0.7_wd3": dict(policy=[(0.0, 0.7, 3.0)], desc="lr x0.7, wd x3"),
    "g_lr0.7_wd6": dict(policy=[(0.0, 0.7, 6.0)], desc="lr x0.7, wd x6"),
    "h_lr1.4_wd2": dict(policy=[(0.0, 1.4, 2.0)], desc="lr x1.4, wd x2"),
}
SCREEN_SEEDS = list(range(100, 116))  # 16 development seeds; the scored seeds 0-4 are never screened
# Decision rule: the policy with the best mean paired argmax-candidate val gain vs a_baseline is RECOMMENDED only if
SCREEN_MIN_GAIN = 0.0015  # (i) gain >= +0.15 pp,
SCREEN_MIN_Z = 2.0        # (ii) gain / paired SE >= 2,
SCREEN_MIN_POS = 11       # (iii) positive in >= 11 of 16 seeds; otherwise STOP (no v6 full run).
# ---- Agent v6 validation-only replacement guard (PRE-REGISTERED) ----
# Promote v6 over the scored v3 agentic runs only if mean val acc of v6's submitted candidates on seeds 0-4 >=
# (v3 archived val mean on the same seeds) + GUARD_MIN_GAIN AND the paired v6 - v3 val difference is > 0 in >=
# GUARD_MIN_POS of 5 seeds. Test accuracy is never read by the guard.
GUARD_MIN_GAIN = 0.0010
GUARD_MIN_POS = 4
V6_METHODS = ("agentic_v6", "control_hparam_policy_v6")  # rows go to a pending file until the guard decides

# ---- Agent v7: per-parameter-group AdamW hyperparameters, TWO-STAGE screen (PRE-REGISTERED before submission) ----
# AdamW with two param groups: 'main' (>= 2-dim conv / linear weights) and 'normbias' (BatchNorm affine params and
# all biases). Policy = (wd x, nb_wd x, nb_lr x): wd x relative to the static AdamW weight decay 0.1 (all groups);
# nb_wd x / nb_lr x relative to the main group's weight decay / lr. Constant from step 0, lr x 1, 1080 steps, fixed
# schedule. Stored in HparamPolicyController format (frac, lr_mult, wd_mult, nb_wd_mult, nb_lr_mult).
SCREEN7_POLICIES = {
    "A": dict(policy=[(0.0, 1.0, 1.0, 1.0, 1.0)], desc="wd x1, nb_wd x1, nb_lr x1 (baseline = static adamw)"),
    "B": dict(policy=[(0.0, 1.0, 4.0, 1.0, 1.0)], desc="wd x4, nb_wd x1, nb_lr x1 (v6 winner)"),
    "C": dict(policy=[(0.0, 1.0, 4.0, 0.0, 1.0)], desc="wd x4, nb_wd x0, nb_lr x1"),
    "D": dict(policy=[(0.0, 1.0, 4.0, 0.0, 2.0)], desc="wd x4, nb_wd x0, nb_lr x2"),
    "E": dict(policy=[(0.0, 1.0, 4.0, 0.0, 4.0)], desc="wd x4, nb_wd x0, nb_lr x4"),
    "F": dict(policy=[(0.0, 1.0, 6.0, 0.0, 2.0)], desc="wd x6, nb_wd x0, nb_lr x2"),
    "G": dict(policy=[(0.0, 1.0, 8.0, 0.0, 2.0)], desc="wd x8, nb_wd x0, nb_lr x2"),
    "H": dict(policy=[(0.0, 1.0, 1.0, 0.0, 2.0)], desc="wd x1, nb_wd x0, nb_lr x2"),
}
SCREEN7_DISCOVERY_SEEDS = list(range(100, 124))     # 24 dev seeds
SCREEN7_CONFIRM_SEEDS = list(range(200, 224))       # 24 FRESH dev seeds (never the scored seeds 0-4)
SCREEN7_TOP_K = 2                                   # top-2 discovery policies (by mean paired argmax gain vs A)
SCREEN7_FALLBACK = "B"                              # always also run on the confirmation seeds (fallback rule)
SCREEN7_MIN_GAIN = 0.0025                           # winner: confirmation gain >= +0.25 pp
SCREEN7_MIN_Z = 2.5                                 #         gain / paired SE >= 2.5
SCREEN7_MIN_POS = 17                                #         positive in >= 17 of 24 confirmation seeds
SCREEN7_FB_MIN_GAIN = 0.0015                        # fallback B: confirmation gain >= +0.15 pp
SCREEN7_FB_MIN_Z = 2.0                              #             and >= 2 paired SE; otherwise STOP
# ---- Agent v7 validation-only promotion guard (PRE-REGISTERED) ----
GUARD7_MIN_MEAN = 0.9330   # mean val (cifar_predict, 5k train-carved split) of v7's submitted ckpts, seeds 0-4
GUARD7_MIN_POS = 4         # v7 val >= val of the currently ON-DISK canonical agentic ckpt in >= 4 of 5 seeds
V7_METHODS = ("agentic_v7", "control_hparam_policy_v7")


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_cifar():
    if not os.path.exists(CACHE):
        from datasets import load_from_disk
        ds = load_from_disk(os.path.join(ROOT, "datasets", "cifar10"))
        out = {}
        for split in ("train", "test"):
            d = ds[split]
            out[f"{split}_x"] = np.stack([np.asarray(im.convert("RGB"), dtype=np.uint8) for im in d["img"]])
            out[f"{split}_y"] = np.asarray(d["label"], dtype=np.int64)
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        np.savez(CACHE, **out)
    z = np.load(CACHE)
    return {k: z[k] for k in z.files}


class Data:
    def __init__(self, dev):
        raw = load_cifar()
        perm = np.random.default_rng(1234).permutation(len(raw["train_y"]))
        vi, ti = perm[:5000], perm[5000:]
        self.xtr = normalize_uint8_hwc(torch.from_numpy(raw["train_x"][ti]).to(dev))
        self.ytr = torch.from_numpy(raw["train_y"][ti]).to(dev)
        self.xva = normalize_uint8_hwc(torch.from_numpy(raw["train_x"][vi]).to(dev))
        self.yva = torch.from_numpy(raw["train_y"][vi]).to(dev)
        self.xte = normalize_uint8_hwc(torch.from_numpy(raw["test_x"]).to(dev))
        self.yte = torch.from_numpy(raw["test_y"]).to(dev)
        self.xtr_pad = F.pad(self.xtr, (2,) * 4, "reflect")
        print(f"data: train {tuple(self.xtr.shape)} val {tuple(self.xva.shape)} test {tuple(self.xte.shape)}",
              flush=True)


def aug_batch(d, idx, gen):
    """Random flip + random translate (+-2 px, reflect pad) for one batch."""
    xb = d.xtr_pad[idx]
    n = len(idx)
    sh = torch.randint(0, 5, (n, 2), device=xb.device, generator=gen)
    out = torch.empty((n, 3, 32, 32), device=xb.device, dtype=xb.dtype)
    for sy in range(5):
        for sx in range(5):
            m = (sh[:, 0] == sy) & (sh[:, 1] == sx)
            if m.any():
                out[m] = xb[m, :, sy:sy + 32, sx:sx + 32]
    flip = torch.rand(n, device=xb.device, generator=gen) < 0.5
    out[flip] = out[flip].flip(-1)
    return out


@torch.no_grad()
def evaluate(model, x, y):
    lg = tta_logits(model, x)
    return F.cross_entropy(lg, y).item(), (lg.argmax(1) == y).float().mean().item()


def schedule(step, total):
    warm = max(1, int(0.05 * total))
    return min(1.0, (step + 1) / warm) * max(0.0, 1.0 - step / total)


def fmt_history(hist):
    if not hist:
        return "(no decisions yet)"
    lines = ["step | optimizer | lr_mult | train_loss(last window) | val_loss | val_acc | action taken"]
    for h in hist:
        lines.append(f"{h['step']} | {h['optimizer']} | {h['lr_mult']} | {h['train_loss']} | "
                     f"{h['val_loss']:.4f} | {h['val_acc']:.4f} | {h['action']}")
    return "\n".join(lines)


def train_run(d, controller, seed, total_steps, decision_every, tuned_lr, dev, tag=""):
    """Train one CifarNet under a controller. Returns (model, summary, decision_records)."""
    set_seed(seed)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    model = CifarNet().to(dev)
    model.init_whiten(d.xtr[:5000])
    named = list(model.named_parameters())
    muon_filter = lambda n, p: p.ndim == 4  # noqa: E731
    steps_per_epoch = len(d.ytr) // BATCH
    opt, cur, rewarm_start = None, None, 0
    hist, records = [], []
    win_loss, win_acc, win_gn, win_ur = [], [], [], []
    prev_window_loss = None
    curve = []
    t0 = time.time()
    perm = None
    for step in range(total_steps + 1):
        is_decision = step < total_steps and step % decision_every == 0
        if is_decision or step == total_steps:
            vl, va = evaluate(model, d.xva, d.yva)
            curve.append(dict(step=step, val_loss=round(vl, 4), val_acc=round(va, 4)))
        if step == total_steps:
            break
        if is_decision:
            tl = float(np.mean(win_loss)) if win_loss else float("nan")
            state_lines = [
                f"step {step}/{total_steps} (epoch {step / steps_per_epoch:.1f} of {EPOCHS})",
                f"global_schedule factor now: {schedule(step, total_steps):.3f} (linear decay to 0 at the end)",
            ]
            if cur is None:
                state_lines.append("No optimizer chosen yet: this is the initial choice (use action \"switch\").")
            else:
                state_lines += [
                    f"current optimizer: {cur['optimizer']}, lr_mult {cur['lr_mult']} "
                    f"(effective lr {tuned_lr[cur['optimizer']] * cur['lr_mult'] * schedule(step, total_steps):.3g})",
                    f"train loss (mean of last {len(win_loss)} steps): {tl:.4f}"
                    + (f"; previous window: {prev_window_loss:.4f}" if prev_window_loss is not None else ""),
                    f"train acc (last window): {np.mean(win_acc):.4f}",
                    f"grad norm (mean / last): {np.mean(win_gn):.3f} / {win_gn[-1]:.3f}",
                    f"update/param RMS ratio (mean): {np.mean(win_ur) if win_ur else float('nan'):.2e}",
                ]
            state_lines.append(f"validation (5k held-out from train): loss {vl:.4f}, acc {va:.4f}")
            obs = dict(step=step, total_steps=total_steps, current=cur, state_text="\n".join(state_lines),
                       history_text=fmt_history(hist))
            dec = controller.decide(obs)
            new_fam, new_mult = dec["optimizer"], float(dec["lr_mult"])
            if cur is None or new_fam != cur["optimizer"]:
                opt = build_optimizer(new_fam, named, tuned_lr[new_fam], WD[new_fam], muon_filter)
                rewarm_start = step
                action = "switch" if cur is not None else "init"
            else:
                action = "set_lr" if new_mult != cur["lr_mult"] else "keep"
            cur = dict(optimizer=new_fam, lr_mult=new_mult)
            hist.append(dict(step=step, optimizer=new_fam, lr_mult=new_mult,
                             train_loss=(round(tl, 4) if win_loss else "n/a"), val_loss=vl, val_acc=va,
                             action=action))
            rec = dict(step=step, optimizer=new_fam, action=action, lr_mult=new_mult,
                       observation=obs["state_text"], val_loss=vl, val_acc=va, reason=dec.get("reason", ""))
            for k in ("prompt", "response", "parse_ok", "raw_lr_mult"):
                if k in dec:
                    rec[k] = dec[k]
            records.append(rec)
            if tag:
                print(f"[{tag}] step {step} -> {action} {new_fam} x{new_mult} (val_acc {va:.4f}) "
                      f"reason: {dec.get('reason', '')[:120]}", flush=True)
            prev_window_loss = tl if win_loss else None
            win_loss, win_acc, win_gn, win_ur = [], [], [], []
        # ---- one optimizer step ----
        if step % steps_per_epoch == 0:
            perm = torch.randperm(len(d.ytr), device=dev, generator=gen)
        bi = step % steps_per_epoch
        idx = perm[bi * BATCH:(bi + 1) * BATCH]
        xb, yb = aug_batch(d, idx, gen), d.ytr[idx]
        model.train()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
            out = model(xb)
        loss = F.cross_entropy(out.float(), yb, label_smoothing=0.2)
        loss.backward()
        rw = 1.0 if (rewarm_start == 0) else min(1.0, (step - rewarm_start + 1) / REWARM)
        set_lr(opt, schedule(step, total_steps) * cur["lr_mult"] * rw)
        measure = step % 10 == 0
        params = [p for p in model.parameters() if p.requires_grad]
        gn = torch.norm(torch.stack([p.grad.norm() for p in params])).item()
        if measure:
            before = [p.detach().clone() for p in params]
        opt.step()
        if measure:
            num = sum(((p.detach() - b) ** 2).sum().item() for p, b in zip(params, before))
            den = sum((b ** 2).sum().item() for b in before)
            win_ur.append(math.sqrt(num / max(den, 1e-12)))
        opt.zero_grad(set_to_none=True)
        win_loss.append(loss.item())
        win_acc.append((out.argmax(1) == yb).float().mean().item())
        win_gn.append(gn)
    tel, tea = evaluate(model, d.xte, d.yte)
    summ = dict(seed=seed, optimizer_steps=total_steps, final_val_loss=curve[-1]["val_loss"],
                final_val_acc=curve[-1]["val_acc"], test_acc_jobside=round(tea, 4),
                test_loss_jobside=round(tel, 4), curve=curve, seconds=round(time.time() - t0, 1),
                decisions=[dict(step=r["step"], optimizer=r["optimizer"], lr_mult=r["lr_mult"], action=r["action"])
                           for r in records])
    return model, summ, records


class CifarEnv:
    """Task environment for the v2 driver (agent.run_v2): one CifarNet trajectory with in-memory snapshots,
    a uniform running weight average and BatchNorm recalibration of the averaged weights."""
    metric_short = "val acc"
    metric_desc = "accuracy on 5,000 held-out train images with flip-TTA, higher is better; val loss = cross-entropy"
    base_reference = False
    ema_decays = (0.99, 0.995, 0.998)  # v3 shadow EMAs (BatchNorm statistics recomputed before evaluation)
    ema_note = "; BatchNorm statistics recomputed"

    def __init__(self, d, seed, total, dec_every, tuned_lr, dev, wd=None, split_nb=False, nb_anchor=(1.0, 1.0)):
        set_seed(seed)
        self.split_nb = split_nb  # agent v7: AdamW gets 'main' + 'normbias' param groups
        self.nb_anchor = tuple(float(x) for x in nb_anchor)  # v7: (nb_wd*, nb_lr*) that the agent's nb_* = 1 means
        self.d, self.seed, self.total, self.dec_every, self.tuned_lr, self.dev = d, seed, total, dec_every, tuned_lr, dev
        self.wd = dict(WD if wd is None else wd)  # agent v6: anchored weight decay (adamw: 0.1 x wd_star)
        self.gen = torch.Generator(device=dev)
        self.gen.manual_seed(seed)
        self.model = CifarNet().to(dev)
        self.model.init_whiten(d.xtr[:5000])
        self.named = list(self.model.named_parameters())
        self.spe = len(d.ytr) // BATCH
        self.perm, self.avg, self.avg_n = None, None, 0

    def describe_step(self, step):
        return (f"step {step}/{self.total} (epoch {step / self.spe:.1f} of {EPOCHS}); global_schedule factor now: "
                f"{schedule(step, self.total):.3f} (warmup then linear decay to 0 at the end)")

    def extra_state_lines(self, ev):
        return []

    def schedule(self, step):
        return schedule(step, self.total)

    @torch.no_grad()
    def evaluate(self):
        lg = tta_logits(self.model, self.d.xva)
        le = F.cross_entropy(lg, self.d.yva, reduction="none")
        c = (lg.argmax(1) == self.d.yva).float().cpu().numpy()
        acc = float(c.mean())
        return dict(metric=acc, se=binom_se(acc, len(c)), correct=c, val_loss=le.mean().item(),
                    loss_se=(le.std() / math.sqrt(len(le))).item())

    def snapshot(self):
        return {k: v.detach().to("cpu", copy=True) for k, v in self.model.state_dict().items()}

    def restore(self, w):
        self.model.load_state_dict(w)

    def new_optimizer(self, fam):
        return build_optimizer(fam, self.named, self.tuned_lr[fam], self.wd[fam], lambda n, p: p.ndim == 4,
                               split_normbias=(self.split_nb and fam == "adamw"))

    def train_step(self, step, opt, factor):
        d, model = self.d, self.model
        if step % self.spe == 0 or self.perm is None:
            self.perm = torch.randperm(len(d.ytr), device=self.dev, generator=self.gen)
        bi = step % self.spe
        idx = self.perm[bi * BATCH:(bi + 1) * BATCH]
        xb, yb = aug_batch(d, idx, self.gen), d.ytr[idx]
        model.train()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(self.dev == "cuda")):
            out = model(xb)
        loss = F.cross_entropy(out.float(), yb, label_smoothing=0.2)
        loss.backward()
        set_lr(opt, factor)
        params = [p for p in model.parameters() if p.requires_grad]
        gn = torch.norm(torch.stack([p.grad.norm() for p in params])).item()
        ur = None
        if step % 10 == 0:
            before = [p.detach().clone() for p in params]
        opt.step()
        if step % 10 == 0:
            num = sum(((p.detach() - b) ** 2).sum().item() for p, b in zip(params, before))
            den = sum((b ** 2).sum().item() for b in before)
            ur = math.sqrt(num / max(den, 1e-12))
        opt.zero_grad(set_to_none=True)
        return dict(loss=loss.item(), gn=gn, ur=ur)

    # ---- uniform running weight average (parameters only; BN statistics are recomputed) ----
    @torch.no_grad()
    def avg_start(self):
        self.avg = {n: p.detach().clone() for n, p in self.named}
        self.avg_n = 1

    @torch.no_grad()
    def avg_update(self):
        self.avg_n += 1
        for n, p in self.named:
            self.avg[n].lerp_(p.detach(), 1.0 / self.avg_n)

    def avg_reset(self):
        self.avg, self.avg_n = None, 0

    @torch.no_grad()
    def load_average(self):
        for n, p in self.named:
            p.copy_(self.avg[n])
        self.bn_recalibrate()

    # ---- v3: shadow EMAs of the parameters (zero-initialised, bias-corrected on load; no optimizer steps) ----
    @torch.no_grad()
    def ema_init(self):
        self._ema_p = [p for _, p in self.named]
        self.ema = {dcy: [torch.zeros_like(p, dtype=torch.float32) for p in self._ema_p] for dcy in self.ema_decays}
        self.ema_n = 0

    @torch.no_grad()
    def ema_update(self):
        self.ema_n += 1
        src = [p.detach().float() for p in self._ema_p]
        for dcy, buf in self.ema.items():
            torch._foreach_lerp_(buf, src, 1.0 - dcy)

    @torch.no_grad()
    def ema_load(self, dcy):
        if self.ema_n > 0:  # (if no step since the last reset the EMA equals the current weights)
            corr = 1.0 - dcy ** self.ema_n
            for p, e in zip(self._ema_p, self.ema[dcy]):
                p.copy_((e / corr).to(p.dtype))
        self._ema_post_load()

    def ema_clear(self):
        self.ema, self.ema_n = {}, 0

    def _ema_post_load(self):
        self.bn_recalibrate()

    @torch.no_grad()
    def bn_recalibrate(self):
        """Recompute BatchNorm running statistics of the current weights with forward passes (no optimizer
        steps) over one epoch of augmented train batches (exact cumulative average, momentum=None)."""
        bns = [m for m in self.model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
        moms = [m.momentum for m in bns]
        for m in bns:
            m.reset_running_stats()
            m.momentum = None
        g = torch.Generator(device=self.dev)
        g.manual_seed(10_000 + self.seed)
        perm = torch.randperm(len(self.d.ytr), device=self.dev, generator=g)
        self.model.train()
        for bi in range(self.spe):
            xb = aug_batch(self.d, perm[bi * BATCH:(bi + 1) * BATCH], g)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(self.dev == "cuda")):
                self.model(xb)
        for m, mo in zip(bns, moms):
            m.momentum = mo
        self.model.eval()


def run_controlled_v2(d, ctrl, seed, total, dec_every, tuned_lr, tuning, dev, tag="", ungated=False, version="v2",
                      wd=None, split_nb=False, nb_anchor=(1.0, 1.0)):
    t0 = time.time()
    env = CifarEnv(d, seed, total, dec_every, tuned_lr, dev, wd=wd, split_nb=split_nb, nb_anchor=nb_anchor)
    out = run_v2(env, ctrl, FAMILIES, tuning, tuned_lr, tag=tag, ungated=ungated, version=version)
    tel, tea = evaluate(env.model, d.xte, d.yte)  # job-side report only; never used for any decision
    summ = dict(seed=seed, optimizer_steps=out["optimizer_steps"], final_val_loss=round(out["selected_val_loss"], 4),
                final_val_acc=round(out["selected_val_metric"], 4), test_acc_jobside=round(tea, 4),
                test_loss_jobside=round(tel, 4), curve=[dict(step=c["step"], val_loss=c["val_loss"], val_acc=c["metric"],
                                                             optimizer_steps=c["optimizer_steps"]) for c in out["curve"]],
                seconds=round(time.time() - t0, 1), decisions=out["decisions"], selected=out["selected"],
                stopped_at=out["stopped_at"], candidates=out["candidates"], action_counts=out["action_counts"],
                agent_version=version, select_gate=out.get("select_gate"), budget=total)
    return env.model, summ, out["records"]


def screen_stage(d, dev, total, dec_every, tuned, tuning_v2, out_path, seeds):
    """Agent-v6 design-time screen. Uses ONLY the train-carved 5k validation split (no test evaluation at all) and
    development seeds disjoint from the scored seeds. No checkpoints are written; one JSONL holds runs + summary."""
    assert not set(seeds) & set(range(5)), "screen seeds must not overlap the scored seeds 0-4"
    done = {(r["policy"], r["seed"]) for r in read_jsonl(out_path) if r.get("kind") == "run"}
    for seed in seeds:
        for name, spec in SCREEN_POLICIES.items():
            if (name, seed) in done:
                continue
            t0 = time.time()
            env = CifarEnv(d, seed, total, dec_every, tuned, dev)
            out = run_v2(env, HparamPolicyController(spec["policy"], "adamw", name), FAMILIES, tuning_v2, tuned,
                         tag=f"screen/{name}/s{seed}", version="v5")
            fin = next(c for c in out["candidates"] if c["name"] == f"step_{total}")
            rec = dict(kind="run", policy=name, seed=seed, optimizer_steps=out["optimizer_steps"],
                       final_val_acc=fin["metric"], final_val_loss=fin["val_loss"],
                       argmax_val_acc=out["selected_val_metric"], selected=out["selected"],
                       candidates=[(c["name"], round(c["metric"], 4)) for c in out["candidates"]],
                       decisions=out["decisions"], seconds=round(time.time() - t0, 1))
            assert rec["optimizer_steps"] == total
            append_jsonl(out_path, rec)
            print(f"SCREEN {name} s{seed}: final {rec['final_val_acc']:.4f} argmax {rec['argmax_val_acc']:.4f} "
                  f"({rec['selected']}) {rec['seconds']}s", flush=True)
            del env
    summ = screen_summary([r for r in read_jsonl(out_path) if r.get("kind") == "run"], seeds)
    append_jsonl(out_path, summ)
    print(json.dumps(summ, indent=1), flush=True)
    return summ


def screen_summary(rows, seeds):
    by = {(r["policy"], r["seed"]): r for r in rows}
    pol = {}
    for name in SCREEN_POLICIES:
        if not all((name, s) in by for s in seeds):
            continue
        e = dict(desc=SCREEN_POLICIES[name]["desc"], policy=SCREEN_POLICIES[name]["policy"])
        for key in ("final_val_acc", "argmax_val_acc"):
            vals = np.array([by[(name, s)][key] for s in seeds])
            diffs = vals - np.array([by[("a_baseline", s)][key] for s in seeds])
            e[key] = dict(mean=float(vals.mean()), diff_mean=float(diffs.mean()),
                          diff_se=float(diffs.std(ddof=1) / np.sqrt(len(diffs))) if len(diffs) > 1 else float("nan"),
                          n_pos=int((diffs > 0).sum()), diffs=[round(float(x), 4) for x in diffs])
        pol[name] = e
    cand = {k: v for k, v in pol.items() if k != "a_baseline"}
    best = max(cand, key=lambda k: cand[k]["argmax_val_acc"]["diff_mean"]) if cand else None
    checks = {}
    if best:
        b = cand[best]["argmax_val_acc"]
        z = b["diff_mean"] / b["diff_se"] if b["diff_se"] and np.isfinite(b["diff_se"]) and b["diff_se"] > 0 else 0.0
        checks = dict(gain=b["diff_mean"], gain_ok=bool(b["diff_mean"] >= SCREEN_MIN_GAIN - 1e-12), z=float(z),
                      z_ok=bool(z >= SCREEN_MIN_Z), n_pos=b["n_pos"],
                      n_pos_ok=bool(b["n_pos"] >= min(SCREEN_MIN_POS, len(seeds))))
    ok = bool(best) and checks["gain_ok"] and checks["z_ok"] and checks["n_pos_ok"]
    return dict(kind="summary", seeds=list(seeds), policies=pol, best_policy=best, passed=ok, checks=checks,
                recommended=(best if ok else None),
                rule=(f"best policy (by mean paired argmax-candidate val diff vs a_baseline) must be >= "
                      f"+{SCREEN_MIN_GAIN * 100:.2f} pp, have gain/SE >= {SCREEN_MIN_Z:g}, and be positive in >= "
                      f"{SCREEN_MIN_POS} of {len(seeds)} seeds"))


def winner_mults(summ):
    """(lr_star, wd_star) of the recommended constant policy."""
    (_, lr_star, wd_star), = SCREEN_POLICIES[summ["recommended"]]["policy"]
    return float(lr_star), float(wd_star)


def load_screen(path, lr_star=1.0, wd_star=1.0):
    """Returns (summary or None, prompt table text). Multipliers are also shown in the agent-v6 anchored units
    (screen multiplier / winner multiplier), so that the winner reads (1, 1)."""
    summ = next((r for r in reversed(read_jsonl(path)) if r.get("kind") == "summary"), None)
    if summ is None:
        return None, "(no screen available)"
    n = len(summ["seeds"])
    lines = [f"Constant (lr_mult, wd_mult) policies for AdamW from step 0, {n} development seeds "
             f"({summ['seeds'][0]}-{summ['seeds'][-1]}; NOT the evaluation seeds), full budget, same validation set. "
             f"All multipliers below are ALREADY in your units, i.e. relative to the adamw ANCHORS (the recommended "
             f"policy is lr_mult 1, wd_mult 1). Gain = mean paired validation-accuracy difference vs the baseline "
             f"policy (= the static adamw setting) on the same seeds ± paired SE over seeds. 'best candidate' = the "
             f"validation argmax among snapshots, final weights and the shadow EMAs (the same candidate set you get).",
             "policy | lr_mult, wd_mult (your units) | final-weights gain ± SE | best-candidate gain ± SE | "
             "seeds with best-cand. gain > 0"]
    for name, e in summ["policies"].items():
        f, a = e["final_val_acc"], e["argmax_val_acc"]
        (_, l, w), = e["policy"]
        lab = name.split("_")[0] + (" (RECOMMENDED)" if name == summ.get("recommended") else
                                    " (baseline = static adamw)" if name == "a_baseline" else "")
        units = f"lr_mult {l / lr_star:.3g}, wd_mult {w / wd_star:.3g}"
        if name == "a_baseline":
            lines.append(f"{lab} | {units} | 0 (final {f['mean']:.4f}) | 0 (best cand. {a['mean']:.4f}) | -")
        else:
            lines.append(f"{lab} | {units} | {f['diff_mean']:+.4f} ± {f['diff_se']:.4f} | "
                         f"{a['diff_mean']:+.4f} ± {a['diff_se']:.4f} | {a['n_pos']}/{n}")
    lines.append(f"Decision rule fixed before the screen: {summ['rule']}. Outcome: "
                 + (f"PASSED, recommended policy = {summ['recommended'].split('_')[0]} (lr_mult 1, wd_mult 1)." if summ["passed"] else "not passed."))
    if summ["passed"]:
        lines.append(f"lr_mult/wd_mult = 1 is the validated optimum from the design-time screen (N={n} dev seeds).")
    return summ, "\n".join(lines)


def anchor_text(tuned, lr_star, wd_star, n_seeds):
    others = ", ".join(f"{f}: lr {tuned[f]:g}, weight decay {WD[f]:g}" for f in FAMILIES if f != "adamw")
    return (f"ANCHORS (what lr_mult = 1 and wd_mult = 1 mean):\n"
            f"  - adamw: lr {tuned['adamw'] * lr_star:.4g} (= tuned lr {tuned['adamw']:g} x {lr_star:g}), weight decay "
            f"{WD['adamw'] * wd_star:.4g} (= static default {WD['adamw']:g} x {wd_star:g}). This is the winner of the "
            f"design-time screen: lr_mult/wd_mult = 1 is the validated optimum from the design-time screen (N={n_seeds} "
            f"dev seeds).\n"
            f"  - other families (not screened): the static settings, {others}.\n"
            f"  The adamw row of the tuning table is in raw units (lr_mult = lr / {tuned['adamw'] * lr_star:.4g} for "
            f"adamw); the other rows have lr_mult = lr / tuned_lr.")


# ------------------------------------------------------------------------------------------------------------------
# Agent v7: two-stage per-group screen (validation only, no checkpoints, no test evaluation)
# ------------------------------------------------------------------------------------------------------------------
def screen7_run(d, dev, total, dec_every, tuned, tuning_v2, out_path, stage, policies, seeds):
    assert not set(seeds) & set(range(5)), "screen seeds must not overlap the scored seeds 0-4"
    done = {(r["stage"], r["policy"], r["seed"]) for r in read_jsonl(out_path) if r.get("kind") == "run7"}
    for seed in seeds:
        for name in policies:
            if (stage, name, seed) in done:
                continue
            t0 = time.time()
            env = CifarEnv(d, seed, total, dec_every, tuned, dev, split_nb=True)
            out = run_v2(env, HparamPolicyController(SCREEN7_POLICIES[name]["policy"], "adamw", name), FAMILIES,
                         tuning_v2, tuned, tag=f"screen7/{stage}/{name}/s{seed}", version="v7")
            fin = next(c for c in out["candidates"] if c["name"] == f"step_{total}")
            rec = dict(kind="run7", stage=stage, policy=name, seed=seed, optimizer_steps=out["optimizer_steps"],
                       final_val_acc=fin["metric"], final_val_loss=fin["val_loss"],
                       argmax_val_acc=out["selected_val_metric"], selected=out["selected"],
                       candidates=[(c["name"], round(c["metric"], 4)) for c in out["candidates"]],
                       decisions=out["decisions"], seconds=round(time.time() - t0, 1))
            assert rec["optimizer_steps"] == total
            append_jsonl(out_path, rec)
            print(f"SCREEN7 {stage} {name} s{seed}: final {rec['final_val_acc']:.4f} argmax {rec['argmax_val_acc']:.4f}"
                  f" ({rec['selected']}) {rec['seconds']}s", flush=True)
            del env


def screen7_table(rows, stage, policies, seeds):
    """Paired (vs A) gains per policy on one stage's seeds, for final weights and for the val-argmax candidate."""
    by = {(r["policy"], r["seed"]): r for r in rows if r.get("kind") == "run7" and r["stage"] == stage}
    pol = {}
    for name in policies:
        if not all((name, s) in by and ("A", s) in by for s in seeds):
            continue
        e = dict(desc=SCREEN7_POLICIES[name]["desc"], policy=SCREEN7_POLICIES[name]["policy"])
        for key in ("final_val_acc", "argmax_val_acc"):
            vals = np.array([by[(name, s)][key] for s in seeds])
            diffs = vals - np.array([by[("A", s)][key] for s in seeds])
            se = float(diffs.std(ddof=1) / np.sqrt(len(diffs))) if len(diffs) > 1 else float("nan")
            e[key] = dict(mean=float(vals.mean()), diff_mean=float(diffs.mean()), diff_se=se,
                          z=(float(diffs.mean() / se) if se and np.isfinite(se) and se > 0 else 0.0),
                          n_pos=int((diffs > 0).sum()), diffs=[round(float(x), 4) for x in diffs])
        pol[name] = e
    return pol


def screen7_decide(disc, conf, n_conf):
    """Apply the pre-registered two-stage rule. disc/conf: outputs of screen7_table."""
    ranked = sorted([k for k in disc if k != "A"], key=lambda k: -disc[k]["argmax_val_acc"]["diff_mean"])
    top = ranked[:SCREEN7_TOP_K]
    winner = max(top, key=lambda k: conf[k]["argmax_val_acc"]["diff_mean"])
    w = conf[winner]["argmax_val_acc"]
    checks = dict(gain=w["diff_mean"], gain_ok=bool(w["diff_mean"] >= SCREEN7_MIN_GAIN - 1e-12), z=w["z"],
                  z_ok=bool(w["z"] >= SCREEN7_MIN_Z), n_pos=w["n_pos"],
                  n_pos_ok=bool(w["n_pos"] >= min(SCREEN7_MIN_POS, n_conf)))
    passed = checks["gain_ok"] and checks["z_ok"] and checks["n_pos_ok"]
    fb = conf[SCREEN7_FALLBACK]["argmax_val_acc"]
    fb_checks = dict(gain=fb["diff_mean"], gain_ok=bool(fb["diff_mean"] >= SCREEN7_FB_MIN_GAIN - 1e-12), z=fb["z"],
                     z_ok=bool(fb["z"] >= SCREEN7_FB_MIN_Z))
    fb_passed = (not passed) and fb_checks["gain_ok"] and fb_checks["z_ok"]
    adopted = winner if passed else (SCREEN7_FALLBACK if fb_passed else None)
    return dict(kind="decision7", discovery_ranking=ranked, top=top, winner=winner, winner_checks=checks,
                winner_passed=passed, fallback=SCREEN7_FALLBACK, fallback_checks=fb_checks, fallback_passed=fb_passed,
                adopted=adopted, outcome=("WINNER" if passed else "FALLBACK_B" if fb_passed else "STOP"),
                rule=(f"discovery: top-{SCREEN7_TOP_K} by mean paired argmax-candidate val gain vs A on seeds "
                      f"{SCREEN7_DISCOVERY_SEEDS[0]}-{SCREEN7_DISCOVERY_SEEDS[-1]}; confirmation on fresh seeds "
                      f"{SCREEN7_CONFIRM_SEEDS[0]}-{SCREEN7_CONFIRM_SEEDS[-1]}: winner = higher confirmation gain, "
                      f"passes iff gain >= +{SCREEN7_MIN_GAIN * 100:.2f} pp, gain/SE >= {SCREEN7_MIN_Z:g}, positive in >= "
                      f"{SCREEN7_MIN_POS}/{len(SCREEN7_CONFIRM_SEEDS)}; else fallback {SCREEN7_FALLBACK} iff its "
                      f"confirmation gain >= +{SCREEN7_FB_MIN_GAIN * 100:.2f} pp and >= {SCREEN7_FB_MIN_Z:g} SE; else STOP"))


def screen7_stage(d, dev, total, dec_every, tuned, tuning_v2, out_path, disc_seeds, conf_seeds):
    pols = list(SCREEN7_POLICIES)
    screen7_run(d, dev, total, dec_every, tuned, tuning_v2, out_path, "discovery", pols, disc_seeds)
    disc = screen7_table(read_jsonl(out_path), "discovery", pols, disc_seeds)
    append_jsonl(out_path, dict(kind="discovery_summary7", seeds=disc_seeds, policies=disc))
    ranked = sorted([k for k in disc if k != "A"], key=lambda k: -disc[k]["argmax_val_acc"]["diff_mean"])
    conf_pols = ["A"] + ranked[:SCREEN7_TOP_K] + ([SCREEN7_FALLBACK] if SCREEN7_FALLBACK not in ranked[:SCREEN7_TOP_K]
                                                   else [])
    print("DISCOVERY ranking:", [(k, round(disc[k]["argmax_val_acc"]["diff_mean"] * 100, 3)) for k in ranked],
          "-> confirmation policies", conf_pols, flush=True)
    screen7_run(d, dev, total, dec_every, tuned, tuning_v2, out_path, "confirmation", conf_pols, conf_seeds)
    conf = screen7_table(read_jsonl(out_path), "confirmation", conf_pols, conf_seeds)
    append_jsonl(out_path, dict(kind="confirmation_summary7", seeds=conf_seeds, policies=conf))
    dec = screen7_decide(disc, conf, len(conf_seeds))
    dec.update(discovery_seeds=disc_seeds, confirmation_seeds=conf_seeds)
    append_jsonl(out_path, dec)
    print(json.dumps(dec, indent=1), flush=True)
    return dec


def load_screen7(path):
    """Returns (decision, discovery summary, confirmation summary) or (None, None, None)."""
    rows = read_jsonl(path)
    last = lambda k: next((r for r in reversed(rows) if r.get("kind") == k), None)  # noqa: E731
    return last("decision7"), last("discovery_summary7"), last("confirmation_summary7")


def winner7(dec):
    """(wd*, nb_wd*, nb_lr*) of the adopted policy (lr* is 1 for every v7 policy)."""
    (_, lr, wd, nbw, nbl), = SCREEN7_POLICIES[dec["adopted"]]["policy"]
    assert lr == 1.0
    return float(wd), float(nbw), float(nbl)


def _anch(v, a):
    """A raw multiplier v expressed in anchored units (anchor a)."""
    if a == 0:
        return "1 (= anchor: no decay)" if v == 0 else "not reachable (decay on; anchor is 0)"
    return f"{v / a:.3g}"


def screen7_prompt_table(dec, disc, conf):
    """Screen table for the agent-v7 prompt, ONLY in anchored units (raw multipliers caused double application, T14)."""
    wd_s, nbw_s, nbl_s = winner7(dec)
    lines = [f"Constant AdamW per-group policies from step 0 (main group = conv/linear weights; normbias group = "
             f"BatchNorm affine params and biases), full budget, same validation set, development seeds only (NOT the "
             f"evaluation seeds). Discovery: {len(disc['seeds'])} seeds; the top policies were re-tested on "
             f"{len(conf['seeds'])} FRESH confirmation seeds. All multipliers below are ALREADY in your units, i.e. "
             f"relative to the ANCHORS (the recommended policy is wd_mult 1, nb_wd_mult 1, nb_lr_mult 1; lr_mult is 1 "
             f"in every policy). Gain = mean paired validation-accuracy difference of the best candidate (validation "
             f"argmax among snapshots, final weights and the shadow EMAs) vs the baseline policy (= the static adamw "
             f"setting) ± paired SE over seeds.",
             "policy | wd_mult, nb_wd_mult, nb_lr_mult (your units) | discovery gain ± SE (seeds > 0) | "
             "confirmation gain ± SE (seeds > 0)"]
    for name, e in disc["policies"].items():
        (_, _, w, nbw, nbl), = e["policy"]
        lab = name + (" (RECOMMENDED)" if name == dec["adopted"] else " (baseline = static adamw)" if name == "A" else "")
        units = f"wd_mult {w / wd_s:.3g}, nb_wd_mult {_anch(nbw, nbw_s)}, nb_lr_mult {nbl / nbl_s:.3g}"
        def g(x):
            if name == "A":
                return f"0 (best cand. {x['argmax_val_acc']['mean']:.4f})"
            a = x["argmax_val_acc"]
            return f"{a['diff_mean']:+.4f} ± {a['diff_se']:.4f} ({a['n_pos']}/{len(a['diffs'])})"
        lines.append(f"{lab} | {units} | {g(e)} | {g(conf['policies'][name]) if name in conf['policies'] else '-'}")
    lines.append(f"Decision rule fixed before the screen: {dec['rule']}. Outcome: {dec['outcome']}, recommended "
                 f"policy = {dec['adopted']} (wd_mult 1, nb_wd_mult 1, nb_lr_mult 1).")
    lines.append(f"wd_mult = nb_wd_mult = nb_lr_mult = lr_mult = 1 is the validated optimum from the design-time screen "
                 f"(confirmed on N={len(conf['seeds'])} fresh dev seeds).")
    return "\n".join(lines)


def anchor_text7(tuned, wd_s, nbw_s, nbl_s):
    others = ", ".join(f"{f}: lr {tuned[f]:g}, weight decay {WD[f]:g}" for f in FAMILIES if f != "adamw")
    return (f"ANCHORS (what lr_mult = wd_mult = nb_wd_mult = nb_lr_mult = 1 mean):\n"
            f"  - adamw main group (conv/linear weights): lr {tuned['adamw']:.4g} (= tuned lr), weight decay "
            f"{WD['adamw'] * wd_s:.4g} (= static default {WD['adamw']:g} x {wd_s:g}).\n"
            f"  - adamw normbias group (BatchNorm affine params and biases): weight decay "
            f"{WD['adamw'] * wd_s * nbw_s:.4g} (= main x {nbw_s:g}), lr {tuned['adamw'] * nbl_s:.4g} (= main x {nbl_s:g}).\n"
            f"  This is the confirmed winner of the two-stage design-time screen: all multipliers = 1 is the validated "
            f"optimum.\n"
            f"  - other families (not screened, single parameter group): the static settings, {others}.\n"
            f"  The adamw row of the tuning table uses the static weight decay {WD['adamw']:g} on all parameters.")


# ------------------------------------------------------------------------------------------------------------------
# Integrity check and agent-v7 promotion guard (validation split only; test is never read)
# ------------------------------------------------------------------------------------------------------------------
def _val_arrays():
    raw = load_cifar()
    vi = np.random.default_rng(1234).permutation(len(raw["train_y"]))[:5000]
    return raw["train_x"][vi], raw["train_y"][vi]


def ckpt_val_acc(path, xv, yv, dev):
    import cifar_predict as cp
    lg = np.concatenate([cp.predict_logits(path, xv[i:i + 1000], dev) for i in range(0, len(xv), 1000)])
    cp._CACHE.clear()
    return float((lg.argmax(1) == yv).mean())


def integrity_stage(dev, out_path, tag):
    """Val acc (through src/cifar_predict.py) of every manifest CIFAR ckpt vs its row, plus the canonical agentic
    ckpts (what will actually be scored). Appends one kind='integrity' record."""
    xv, yv = _val_arrays()
    rows = {(r["method"], r["seed"]): r for r in read_jsonl(os.path.join(RES, "cifar10_runs.jsonl"))}
    man = json.load(open(os.path.join(RES, "scoring_manifest.json")))["cifar10"]["runs"]
    ent, bad = [], 0
    for e in man:
        acc = ckpt_val_acc(os.path.join(ROOT, e["checkpoint"]), xv, yv, dev)
        rv = rows[(e["method"], e["seed"])]["final_val_acc"]
        ok = abs(acc - rv) < 0.0011
        bad += not ok
        ent.append(dict(method=e["method"], seed=e["seed"], checkpoint=e["checkpoint"], ckpt_val=acc, row_val=rv, ok=ok,
                        optimizer_steps=e["optimizer_steps"]))
        print(f"INTEGRITY {e['method']:26s} s{e['seed']}: ckpt val {acc:.4f} row {rv:.4f} {'ok' if ok else 'MISMATCH'}",
              flush=True)
    agentic = {s: ckpt_val_acc(os.path.join(RES, "ckpt", f"cifar10_agentic_s{s}.pt"), xv, yv, dev) for s in range(5)}
    rec = dict(kind="integrity", tag=tag, mismatches=bad, n=len(man), entries=ent,
               ondisk_agentic_val={str(s): v for s, v in agentic.items()},
               ondisk_agentic_val_mean=float(np.mean(list(agentic.values()))))
    append_jsonl(out_path, rec)
    print(f"INTEGRITY[{tag}] mismatches {bad}/{len(man)}; on-disk agentic val {agentic} mean "
          f"{rec['ondisk_agentic_val_mean']:.4f}", flush=True)
    return rec


def promote7_stage(dev, runs_path, pending_path, archive_path, screen_path, seeds=(0, 1, 2, 3, 4)):
    """Agent-v7 pre-registered guard (GUARD7_*), validation only, against the canonical agentic checkpoints that are
    CURRENTLY ON DISK (val from the latest 'pre' integrity record). On pass: archive the existing agentic rows as
    'v3_rows_v5_ckpts', move the v7 ckpts / decision logs to the canonical agentic names, append the v7 agentic rows
    and the control_hparam_policy_v7 rows to cifar10_runs.jsonl. On fail: archive as 'v7_rejected', delete the temp
    ckpts. The manifest is rebuilt afterwards by src/build_manifest.py (pass only)."""
    integ = next(r for r in reversed(read_jsonl(screen_path)) if r.get("kind") == "integrity" and r["tag"] == "pre")
    ondisk = np.array([integ["ondisk_agentic_val"][str(s)] for s in seeds])
    runs, pend = read_jsonl(runs_path), read_jsonl(pending_path)
    v7 = {r["seed"]: r for r in pend if r["method"] == "agentic_v7"}
    ctl = {r["seed"]: r for r in pend if r["method"] == "control_hparam_policy_v7"}
    old = {r["seed"]: r for r in runs if r["method"] == "agentic"}
    assert all(s in v7 for s in seeds), "need v7 agentic rows for every seed"
    assert all(v7[s]["optimizer_steps"] == 1080 and v7[s]["budget"] == 1080 for s in seeds)
    xv, yv = _val_arrays()
    a7 = np.array([ckpt_val_acc(os.path.join(ROOT, v7[s]["checkpoint"]), xv, yv, dev) for s in seeds])
    c7 = [ckpt_val_acc(os.path.join(ROOT, ctl[s]["checkpoint"]), xv, yv, dev) for s in seeds if s in ctl]
    diffs = a7 - ondisk
    n_ge = int((diffs >= -1e-12).sum())
    passed = bool(a7.mean() >= GUARD7_MIN_MEAN - 1e-12 and n_ge >= GUARD7_MIN_POS)
    res = dict(kind="guard7", v7_val=[float(x) for x in a7], v7_row_val=[v7[s]["final_val_acc"] for s in seeds],
               v7_val_mean=float(a7.mean()), ondisk_val=[float(x) for x in ondisk],
               ondisk_val_mean=float(ondisk.mean()), paired_diffs=[round(float(x), 4) for x in diffs], n_ge=n_ge,
               control_val=c7, control_val_mean=(float(np.mean(c7)) if c7 else None), passed=passed,
               rule=f"v7 val mean >= {GUARD7_MIN_MEAN} and v7 val >= on-disk agentic ckpt val in >= {GUARD7_MIN_POS}/5")
    print("GUARD7", json.dumps(res), flush=True)
    rel = lambda p: os.path.relpath(p, ROOT)  # noqa: E731
    absr = lambda p: os.path.join(ROOT, p)  # noqa: E731
    if passed:
        for s in seeds:
            if s in old:
                append_jsonl(archive_path, dict(old[s], kind="run", task="cifar10", agent_version="v3_rows_v5_ckpts",
                                                ondisk_ckpt_val=float(ondisk[list(seeds).index(s)]),
                                                archived_reason="replaced by agent v7 (guard passed); the row is v3 "
                                                                "but the checkpoint file on disk was attempt-2's v5"))
        new_rows = []
        for s in seeds:
            r = dict(v7[s])
            ck_new = os.path.join(RES, "ckpt", f"cifar10_agentic_s{s}.pt")
            dl_new = os.path.join(RES, "logs", f"cifar10_agentic_s{s}_decisions.jsonl")
            os.replace(absr(r["checkpoint"]), ck_new)
            os.replace(absr(r["decision_log"]), dl_new)
            r.update(method="agentic", checkpoint=rel(ck_new), decision_log=rel(dl_new), guard=res)
            new_rows.append(r)
        new_rows += [ctl[s] for s in seeds if s in ctl]
        write_jsonl(runs_path, [r for r in runs if r["method"] != "agentic"] + new_rows)
    else:
        for s in seeds:
            append_jsonl(archive_path, dict(v7[s], kind="run", task="cifar10", agent_version="v7_rejected", guard=res))
            if s in ctl:
                append_jsonl(archive_path, dict(ctl[s], kind="run", task="cifar10", agent_version="v7_rejected", guard=res))
        for r in list(v7.values()) + list(ctl.values()):
            if os.path.exists(absr(r["checkpoint"])):
                os.remove(absr(r["checkpoint"]))
        for r in ctl.values():
            if r.get("decision_log") and os.path.exists(absr(r["decision_log"])):
                os.remove(absr(r["decision_log"]))
    os.remove(pending_path)
    append_jsonl(screen_path, res)
    return res


def append_jsonl(path, rec):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


def tuning_stage(d, dev, total, dec_every, out_path):
    done = {(r["family"], r["lr"]) for r in read_jsonl(out_path)}
    for fam in FAMILIES:
        grid = list(LR_GRID[fam])
        for _ in range(3):  # run grid; extend once more if best is at an edge (max 2 extensions)
            for lr in grid:
                if (fam, lr) in done:
                    continue
                tl = {f: lr for f in FAMILIES}
                _, s, _ = train_run(d, StaticController(fam), 0, total, dec_every, tl, dev)
                rec = dict(family=fam, lr=lr, final_val_acc=s["final_val_acc"], final_val_loss=s["final_val_loss"],
                           seconds=s["seconds"])
                append_jsonl(out_path, rec)
                done.add((fam, lr))
                print(f"tune {fam} lr={lr:g}: val_acc {s['final_val_acc']:.4f} ({s['seconds']}s)", flush=True)
            rows = [r for r in read_jsonl(out_path) if r["family"] == fam]
            rows.sort(key=lambda r: r["lr"])
            best = max(rows, key=lambda r: r["final_val_acc"])
            if best["lr"] == rows[0]["lr"]:
                grid = [rows[0]["lr"] / 2]
            elif best["lr"] == rows[-1]["lr"]:
                grid = [rows[-1]["lr"] * 2]
            else:
                break


def load_tuning(path):
    rows = read_jsonl(path)
    tuned, table = {}, ["optimizer | tuned_lr | val_acc@tuned | val_acc at other LRs (lr:acc)"]
    for fam in FAMILIES:
        r = sorted([x for x in rows if x["family"] == fam], key=lambda x: x["lr"])
        b = max(r, key=lambda x: x["final_val_acc"])
        tuned[fam] = b["lr"]
        others = ", ".join(f"{x['lr']:g}:{x['final_val_acc']:.4f}" for x in r)
        table.append(f"{fam} | {b['lr']:g} | {b['final_val_acc']:.4f} | {others}")
    return tuned, "\n".join(table)


def load_tuning_v2(path, n_val=5000):
    """Tuning table with every validation number shown as mean ± SE (binomial SE on n_val examples)."""
    rows = read_jsonl(path)
    tuning, table = {}, [f"optimizer | tuned_lr | val_acc@tuned ± SE | val_loss@tuned | val_acc ± SE at other LRs"]
    for fam in FAMILIES:
        r = sorted([x for x in rows if x["family"] == fam], key=lambda x: x["lr"])
        b = max(r, key=lambda x: x["final_val_acc"])
        tuning[fam] = (b["final_val_acc"], binom_se(b["final_val_acc"], n_val))
        others = ", ".join(f"{x['lr']:g}: {x['final_val_acc']:.4f} ± {binom_se(x['final_val_acc'], n_val):.4f}"
                           for x in r if x is not b)
        table.append(f"{fam} | {b['lr']:g} | {b['final_val_acc']:.4f} ± {tuning[fam][1]:.4f} | "
                     f"{b['final_val_loss']:.4f} | {others}")
    table.append(f"(SE of a difference between two families is about {np.sqrt(2) * binom_se(0.93, n_val):.4f}, "
                 f"so differences below ~{2 * np.sqrt(2) * binom_se(0.93, n_val):.3f} are noise.)")
    return tuning, "\n".join(table)


def write_jsonl(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


def promote_stage(runs_path, pending_path, archive_path, seeds=(0, 1, 2, 3, 4)):
    """Agent-v6 validation-only replacement guard (pre-registered constants GUARD_*). Reads ONLY validation
    numbers (final_val_acc = val accuracy of the submitted candidate). On pass: archive the v3 agentic rows,
    move the v6 checkpoints / decision logs to the canonical agentic names, append the v6 rows (and the
    control_hparam_policy_v6 rows) to cifar10_runs.jsonl. On fail: archive the v6 rows as v6_rejected and delete
    the temporary checkpoints. The scoring manifest is rebuilt by src/build_manifest.py afterwards (pass only)."""
    runs, pend = read_jsonl(runs_path), read_jsonl(pending_path)
    v3 = {r["seed"]: r for r in runs if r["method"] == "agentic"}
    v6 = {r["seed"]: r for r in pend if r["method"] == "agentic_v6"}
    ctl = {r["seed"]: r for r in pend if r["method"] == "control_hparam_policy_v6"}
    assert all(s in v3 for s in seeds) and all(s in v6 for s in seeds), "need v3 and v6 agentic rows for every seed"
    assert all(v3[s].get("agent_version") == "v3" for s in seeds), "scored agentic rows are not v3"
    assert all(v6[s]["optimizer_steps"] == 1080 and v6[s]["budget"] == 1080 for s in seeds)
    a3 = np.array([v3[s]["final_val_acc"] for s in seeds]); a6 = np.array([v6[s]["final_val_acc"] for s in seeds])
    diffs = a6 - a3
    thr = float(a3.mean()) + GUARD_MIN_GAIN
    passed = bool(a6.mean() >= thr - 1e-12 and int((diffs > 0).sum()) >= GUARD_MIN_POS)
    res = dict(kind="guard", v3_val=[float(x) for x in a3], v6_val=[float(x) for x in a6], v3_val_mean=float(a3.mean()),
               v6_val_mean=float(a6.mean()), threshold=thr, paired_diffs=[round(float(x), 4) for x in diffs],
               n_pos=int((diffs > 0).sum()), passed=passed,
               control_val=[float(ctl[s]["final_val_acc"]) for s in seeds if s in ctl],
               rule=f"v6 val mean >= v3 val mean + {GUARD_MIN_GAIN} and paired diff > 0 in >= {GUARD_MIN_POS}/5")
    print("GUARD", json.dumps(res), flush=True)
    rel = lambda p: os.path.relpath(p, ROOT)  # noqa: E731
    absr = lambda p: os.path.join(ROOT, p)  # noqa: E731
    if passed:
        for s in seeds:  # archive v3 (rows only; its checkpoint/decision-log files are overwritten below)
            append_jsonl(archive_path, dict(v3[s], kind="run", task="cifar10", agent_version="v3",
                                            archived_reason="replaced by agent v6 (guard passed)"))
        new_rows = []
        for s in seeds:
            r = dict(v6[s])
            ck_new = os.path.join(RES, "ckpt", f"cifar10_agentic_s{s}.pt")
            dl_new = os.path.join(RES, "logs", f"cifar10_agentic_s{s}_decisions.jsonl")
            os.replace(absr(r["checkpoint"]), ck_new)
            os.replace(absr(r["decision_log"]), dl_new)
            r.update(method="agentic", checkpoint=rel(ck_new), decision_log=rel(dl_new), guard=res)
            new_rows.append(r)
        new_rows += [ctl[s] for s in seeds if s in ctl]
        write_jsonl(runs_path, [r for r in runs if r["method"] != "agentic"] + new_rows)
    else:
        for s in seeds:
            append_jsonl(archive_path, dict(v6[s], kind="run", task="cifar10", agent_version="v6_rejected", guard=res))
            if s in ctl:
                append_jsonl(archive_path, dict(ctl[s], kind="run", task="cifar10", agent_version="v6_rejected", guard=res))
        for r in list(v6.values()) + list(ctl.values()):
            if os.path.exists(absr(r["checkpoint"])):
                os.remove(absr(r["checkpoint"]))
        for r in ctl.values():  # control decision logs carry no information beyond the archived rows
            if r.get("decision_log") and os.path.exists(absr(r["decision_log"])):
                os.remove(absr(r["decision_log"]))
    os.remove(pending_path)
    append_jsonl(os.path.join(RES, "cifar10_hparam_screen_v6.jsonl"), res)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "final", "screen", "promote", "screen7", "integrity", "promote7"],
                    required=True)
    ap.add_argument("--integrity_tag", default="pre")
    ap.add_argument("--screen_seeds", default=",".join(map(str, SCREEN_SEEDS)))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--methods", default="sgd,adamw,lion,muon,agentic,control_random_switch,control_adamw_to_sgd")
    ap.add_argument("--agent_v1", action="store_true", help="run the original v1 agent instead of agent v2")
    ap.add_argument("--agent_version", default="v3", choices=["v2", "v3"],
                    help="version of the 'agentic' method (v3: argmax-anchored select gate, EMA candidates, stop "
                         "hint). Agent v6 is run as the separate method 'agentic_v6' (pending until the guard).")
    ap.add_argument("--agent_model", default=os.path.join(ROOT, "models", "Qwen2.5-7B-Instruct"))
    args = ap.parse_args()
    sfx = "_smoke" if args.smoke else ""
    screen_path = os.path.join(RES, f"cifar10_hparam_screen_v6{sfx}.jsonl")
    runs_path = os.path.join(RES, f"cifar10_runs{sfx}.jsonl")
    pending_path = os.path.join(RES, f"cifar10_runs_v6_pending{sfx}.jsonl")
    screen7_path = os.path.join(RES, f"cifar10_hparam_screen_v7{sfx}.jsonl")
    pending7_path = os.path.join(RES, f"cifar10_runs_v7_pending{sfx}.jsonl")
    if args.stage in ("integrity", "promote7"):
        assert not args.smoke
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        if args.stage == "integrity":
            integrity_stage(dev, screen7_path, args.integrity_tag)
        else:
            promote7_stage(dev, runs_path, pending7_path, os.path.join(RES, "v1_agentic_archive.jsonl"), screen7_path)
        return
    if args.stage == "promote":
        assert not args.smoke
        promote_stage(runs_path, pending_path, os.path.join(RES, "v1_agentic_archive.jsonl"))
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "", "torch", torch.__version__, flush=True)
    torch.backends.cudnn.benchmark = True
    d = Data(dev)
    total = 60 if args.smoke else (len(d.ytr) // BATCH) * EPOCHS  # 90*12 = 1080
    dec_every = 10 if args.smoke else 135
    tune_path = os.path.join(RES, f"cifar10_tuning{sfx}.jsonl")
    if args.smoke and args.stage in ("final", "screen", "screen7") and not os.path.exists(tune_path):
        tune_path = os.path.join(RES, "cifar10_tuning.jsonl")  # smoke of the v2 agent: reuse the real tuned LRs
    if args.smoke:
        for k in LR_GRID:
            LR_GRID[k] = LR_GRID[k][1:4]
    if args.stage == "tune":
        tuning_stage(d, dev, total, dec_every, tune_path)
        return
    tuned, table = load_tuning(tune_path)
    tuning_v2, table_v2 = load_tuning_v2(tune_path)
    print("tuned LRs:", tuned, "\n" + table_v2, flush=True)
    if args.stage == "screen7":
        ds, cs = SCREEN7_DISCOVERY_SEEDS, SCREEN7_CONFIRM_SEEDS
        if args.smoke:
            ds, cs = ds[:2], cs[:2]
        screen7_stage(d, dev, total, dec_every, tuned, tuning_v2, screen7_path, ds, cs)
        return
    if args.stage == "screen":
        seeds_s = [int(x) for x in args.screen_seeds.split(",")]
        screen_stage(d, dev, total, dec_every, tuned, tuning_v2, screen_path, seeds_s[:2] if args.smoke else seeds_s)
        return
    screen_summ, _ = load_screen(screen_path)
    if screen_summ is not None and args.smoke and not screen_summ["passed"]:
        screen_summ = dict(screen_summ, recommended=screen_summ["best_policy"])  # smoke only: exercise the v6 path
    lr_star, wd_star = winner_mults(screen_summ) if (screen_summ and screen_summ["recommended"]) else (1.0, 1.0)
    _, screen_table = load_screen(screen_path, lr_star, wd_star)
    if screen_summ and args.smoke:
        screen_table = screen_table.replace("not passed.", f"(SMOKE: treated as passed, winner {screen_summ['recommended'].split('_')[0]})")
    tuned_v6 = dict(tuned, adamw=tuned["adamw"] * lr_star)  # agent-v6 anchors (only adamw was screened)
    wd_v6 = dict(WD, adamw=WD["adamw"] * wd_star)
    dec7, disc7, conf7 = load_screen7(screen7_path)
    if dec7 is not None and args.smoke and dec7["adopted"] is None:
        dec7 = dict(dec7, adopted=dec7["winner"], outcome="SMOKE")  # smoke only: exercise the v7 path
    ok7 = bool(dec7 and dec7["adopted"])
    wd_s7, nbw_s7, nbl_s7 = winner7(dec7) if ok7 else (1.0, 1.0, 1.0)
    wd_v7 = dict(WD, adamw=WD["adamw"] * wd_s7)
    done = {(r["method"], r["seed"]) for r in read_jsonl(runs_path) + read_jsonl(pending_path)
            + read_jsonl(pending7_path)}
    methods = args.methods.split(",")
    seeds = list(range(1 if args.smoke else args.seeds))
    llm = None
    task_desc = (f"Image classification on CIFAR-10 with a small ResNet-like CNN (airbench CifarNet, ~2M params), "
                 f"batch size {BATCH}, flip+translate augmentation, label smoothing 0.2. Fixed budget of {total} "
                 f"optimizer steps ({EPOCHS} epochs). Objective: maximise final validation/test accuracy at step "
                 f"{total}. You get {math.ceil(total / dec_every)} decision points, every {dec_every} steps.")
    task_desc_v2 = (f"Image classification on CIFAR-10 with a small ResNet-like CNN (airbench CifarNet, ~2M params), "
                    f"batch size {BATCH}, flip+translate augmentation, label smoothing 0.2. Fixed budget of at most "
                    f"{total} optimizer steps ({EPOCHS} epochs; you may use fewer). Objective: maximise held-out "
                    f"accuracy of the submitted model. You get {math.ceil(total / dec_every)} decision points, every "
                    f"{dec_every} steps; a snapshot of the weights is kept at every decision point. An averaged "
                    f"model (uniform average or EMA) gets its BatchNorm statistics recomputed on training data before it "
                    f"is evaluated.")
    for seed in seeds:
        for m in methods:
            if (m, seed) in done:
                continue
            v2 = (m in ("agentic", "control_snapshot_select", "smoketest_scripted") + V6_METHODS + V7_METHODS
                  and not args.agent_v1)
            if m in V7_METHODS and not ok7:
                print(f"SKIP {m}: agent v7 runs require an adopted two-stage screen policy ({screen7_path})", flush=True)
                continue
            split_nb, nb_anchor = False, (1.0, 1.0)
            if m in V6_METHODS and not (screen_summ and screen_summ["recommended"]):
                print(f"SKIP {m}: agent v6 runs require a passed hyperparameter screen ({screen_path})", flush=True)
                continue
            run_tuned, run_wd, version = tuned, None, "v2"
            if m in FAMILIES:
                ctrl = StaticController(m)
            elif m == "agentic_v6":
                if llm is None:
                    llm = LocalLLM(args.agent_model, dev)
                ctrl = LLMControllerV2(llm, task_desc_v2, FAMILIES, table_v2, tuned_v6, CifarEnv.metric_desc,
                                       version="v6", screen_table=screen_table, family_wd=wd_v6,
                                       anchor_text=anchor_text(tuned, lr_star, wd_star, len(screen_summ["seeds"])))
                run_tuned, run_wd, version = tuned_v6, wd_v6, "v6"
            elif m == "agentic_v7":
                if llm is None:
                    llm = LocalLLM(args.agent_model, dev)
                ctrl = LLMControllerV2(llm, task_desc_v2, FAMILIES, table_v2, tuned, CifarEnv.metric_desc,
                                       version="v7", screen_table=screen7_prompt_table(dec7, disc7, conf7),
                                       family_wd=wd_v7, anchor_text=anchor_text7(tuned, wd_s7, nbw_s7, nbl_s7))
                run_tuned, run_wd, version = tuned, wd_v7, "v7"
                split_nb, nb_anchor = True, (nbw_s7, nbl_s7)
            elif m == "control_hparam_policy_v7":  # the adopted policy as a fixed rule, no LLM (H3 attribution)
                ctrl = HparamPolicyController(SCREEN7_POLICIES[dec7["adopted"]]["policy"], "adamw", dec7["adopted"])
                version, split_nb = "v7", True
            elif m == "agentic" and v2:
                if llm is None:
                    llm = LocalLLM(args.agent_model, dev)
                ctrl = LLMControllerV2(llm, task_desc_v2, FAMILIES, table_v2, tuned, CifarEnv.metric_desc,
                                       version=args.agent_version)
                version = args.agent_version
            elif m == "control_hparam_policy_v6":  # the winning constant policy, no LLM (H3 attribution)
                rec_pol = screen_summ["recommended"]
                ctrl = HparamPolicyController(SCREEN_POLICIES[rec_pol]["policy"], "adamw", rec_pol)
                version = "v5"
            elif m == "control_snapshot_select":
                ctrl = SnapshotSelectController("adamw")
            elif m == "smoketest_scripted":
                assert args.smoke
                ctrl = ScriptedTestController()
                version = args.agent_version
            elif m == "agentic":
                if llm is None:
                    llm = LocalLLM(args.agent_model, dev)
                ctrl = LLMController(llm, task_desc, FAMILIES, table, tuned)
            elif m == "control_random_switch":
                ctrl = RandomController(FAMILIES, seed)
            elif m == "control_adamw_to_sgd":
                ctrl = FixedSwitchController("adamw", [(0.5, "sgd", 1.0)])
            else:
                raise ValueError(m)
            if v2:
                model, summ, recs = run_controlled_v2(d, ctrl, seed, total, dec_every, run_tuned, tuning_v2, dev,
                                                      tag=f"{m}/s{seed}", ungated=(m == "smoketest_scripted"),
                                                      version=version, wd=run_wd, split_nb=split_nb,
                                                      nb_anchor=nb_anchor)
            else:
                model, summ, recs = train_run(d, ctrl, seed, total, dec_every, tuned, dev, tag=f"{m}/s{seed}")
            assert summ["optimizer_steps"] <= total
            ck = os.path.join(RES, "ckpt", f"cifar10_{m}_s{seed}{sfx}.pt")
            os.makedirs(os.path.dirname(ck), exist_ok=True)
            torch.save({"model": {k: v.detach().float().cpu() for k, v in model.state_dict().items()}}, ck)
            dl = None
            if m not in FAMILIES:
                dl = os.path.join(RES, "logs", f"cifar10_{m}_s{seed}{sfx}_decisions.jsonl")
                os.makedirs(os.path.dirname(dl), exist_ok=True)
                with open(dl, "w") as f:
                    for r in recs:
                        f.write(json.dumps(r) + "\n")
            summ.update(method=m, checkpoint=os.path.relpath(ck, ROOT),
                        decision_log=(os.path.relpath(dl, ROOT) if dl else None), tuned_lr=tuned)
            if m in V6_METHODS:
                summ.update(screen_winner=screen_summ["recommended"], lr_star=lr_star, wd_star=wd_star,
                            anchor_lr_adamw=tuned_v6["adamw"], anchor_wd_adamw=wd_v6["adamw"])
            if m in V7_METHODS:
                summ.update(screen7_adopted=dec7["adopted"], screen7_outcome=dec7["outcome"], wd_star=wd_s7,
                            nb_wd_star=nbw_s7, nb_lr_star=nbl_s7, anchor_wd_adamw=wd_v7["adamw"],
                            anchor_nb_wd_adamw=wd_v7["adamw"] * nbw_s7, anchor_nb_lr_adamw=tuned["adamw"] * nbl_s7)
            append_jsonl(pending_path if m in V6_METHODS else pending7_path if m in V7_METHODS else runs_path, summ)
            print(f"DONE {m} s{seed}: val {summ['final_val_acc']:.4f} steps {summ['optimizer_steps']} "
                  f"selected {summ.get('selected')} ({summ['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
