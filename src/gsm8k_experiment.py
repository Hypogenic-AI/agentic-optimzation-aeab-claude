"""GSM8K supervised post-training (full fine-tune of Qwen2.5-0.5B-Instruct).

Stages (inside a Slurm GPU job):
  python src/gsm8k_experiment.py --stage tune    # LR grid per optimizer family (seed 0), val EM on 300 held-out train qs
  python src/gsm8k_experiment.py --stage final   # static / agentic / control runs, greedy test generations
  add --smoke for a tiny end-to-end check.

Only the GSM8K *train* split is used for training, tuning and agent decisions (7,173 train /
300 validation, fixed permutation). The test split is only used to write the final greedy
generations of each final model (scored by the post-run scorer).
"""
import argparse
import json
import math
import os
import re
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent import (LLMController, LLMControllerV2, LocalLLM, RandomController,  # noqa: E402
                   ScriptedTestController, SnapshotSelectController, StaticController, binom_se, run_v2)
from optim_lib import FAMILIES, build_optimizer, set_lr  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
BASE = os.path.join(ROOT, "models", "Qwen2.5-0.5B-Instruct")
INSTR = "\nSolve the problem step by step. End your answer with a final line of the form '#### <number>'."
LR_GRID = {
    "adamw": [3e-6, 1e-5, 3e-5],
    "muon": [3e-6, 1e-5, 3e-5],
    "lion": [3e-7, 1e-6, 3e-6],
    "sgd": [0.03, 0.1, 0.3],
}
BATCH = 16
MICRO = 4
MAXLEN = 512
REWARM = 10
GEN_TOKENS = 400


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def clean_answer(a):
    return re.sub(r"<<[^>]*>>", "", a).strip()


def gold_number(a):
    return normalize_num(a.split("####")[-1])


def normalize_num(s):
    s = s.strip().replace(",", "").replace("$", "")
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    try:
        v = float(m[0])
        return str(int(v)) if v == int(v) else str(v)
    except Exception:
        return None


def extract_pred(gen):
    if "####" in gen:
        r = normalize_num(gen.split("####")[-1])
        if r is not None:
            return r
    m = re.findall(r"-?\d[\d,]*(?:\.\d+)?", gen)
    return normalize_num(m[-1]) if m else None


class Data:
    def __init__(self, tok):
        from datasets import load_from_disk
        ds = load_from_disk(os.path.join(ROOT, "datasets", "gsm8k"))
        tr = ds["train"]
        perm = np.random.default_rng(1234).permutation(len(tr))
        self.val = [tr[int(i)] for i in perm[:300]]
        self.train = [tr[int(i)] for i in perm[300:]]
        self.test = [ds["test"][i] for i in range(len(ds["test"]))]
        self.tok = tok
        self.train_tok = [self.encode(x) for x in self.train]
        self.val_tok = [self.encode(x) for x in self.val]
        print(f"gsm8k: train {len(self.train)} val {len(self.val)} test {len(self.test)}", flush=True)

    def prompt(self, q):
        return self.tok.apply_chat_template([{"role": "user", "content": q + INSTR}], tokenize=False,
                                            add_generation_prompt=True)

    def encode(self, ex):
        p = self.tok(self.prompt(ex["question"]), add_special_tokens=False)["input_ids"]
        a = self.tok(clean_answer(ex["answer"]) + "<|im_end|>", add_special_tokens=False)["input_ids"]
        ids = (p + a)[:MAXLEN]
        labels = ([-100] * len(p) + a)[:MAXLEN]
        return ids, labels


def collate(items, pad_id, dev):
    L = max(len(i) for i, _ in items)
    ids = torch.full((len(items), L), pad_id, dtype=torch.long)
    lab = torch.full((len(items), L), -100, dtype=torch.long)
    att = torch.zeros((len(items), L), dtype=torch.long)
    for k, (i, l) in enumerate(items):
        ids[k, :len(i)] = torch.tensor(i)
        lab[k, :len(l)] = torch.tensor(l)
        att[k, :len(i)] = 1
    return ids.to(dev), lab.to(dev), att.to(dev)


@torch.no_grad()
def val_loss(model, data, dev, pad_id):
    model.eval()
    tot, n = 0.0, 0
    for b in range(0, len(data.val_tok), 8):
        ids, lab, att = collate(data.val_tok[b:b + 8], pad_id, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=ids, attention_mask=att, labels=lab)
        nt = (lab[:, 1:] != -100).sum().item()
        tot += out.loss.item() * nt
        n += nt
    return tot / n


@torch.no_grad()
def generate(model, tok, data, questions, dev, bs=96):
    model.eval()
    tok.padding_side = "left"
    outs = []
    # sort by length for efficiency, restore order after
    order = sorted(range(len(questions)), key=lambda i: len(questions[i]))
    res = [None] * len(questions)
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        prompts = [data.prompt(questions[i]) for i in idx]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            g = model.generate(**enc, max_new_tokens=GEN_TOKENS, do_sample=False, temperature=None, top_p=None,
                               top_k=None, repetition_penalty=1.0, pad_token_id=tok.pad_token_id)
        for j, i in enumerate(idx):
            res[i] = tok.decode(g[j, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    tok.padding_side = "right"
    return res


def exact_match(gens, refs):
    return float(np.mean([extract_pred(g) == gold_number(r) for g, r in zip(gens, refs)]))


def fmt_history(hist):
    if not hist:
        return "(no decisions yet)"
    lines = ["step | optimizer | lr_mult | train_loss(last window) | val_loss | val_exact_match(100 qs) | action"]
    for h in hist:
        lines.append(f"{h['step']} | {h['optimizer']} | {h['lr_mult']} | {h['train_loss']} | {h['val_loss']:.4f} | "
                     f"{h['val_em']:.3f} | {h['action']}")
    return "\n".join(lines)


def schedule(step, total, warm=20):
    return min(1.0, (step + 1) / warm) * (1.0 - 0.9 * step / total)


def load_model(dev):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).to(dev)
    m.config.use_cache = True
    return m


def train_run(data, tok, controller, seed, total, dec_every, tuned_lr, dev, agent_obs=False, tag=""):
    """Train a fresh copy of the base model under `controller` for `total` optimizer steps.

    agent_obs=True additionally computes val exact-match on 100 val questions at each decision
    (used by the agentic controller and the random control so their observations match)."""
    set_seed(seed)
    model = load_model(dev)
    pad_id = tok.pad_token_id
    named = list(model.named_parameters())
    muon_filter = lambda n, p: p.ndim == 2 and "embed" not in n and "lm_head" not in n  # noqa: E731
    rng = np.random.default_rng(seed)
    order = np.concatenate([rng.permutation(len(data.train_tok)) for _ in range(2)])
    opt, cur, rewarm_start = None, None, 0
    hist, records, curve = [], [], []
    wl, wg, wu = [], [], []
    prev_tl = None
    t0 = time.time()
    for step in range(total):
        if step % dec_every == 0:
            vl = val_loss(model, data, dev, pad_id)
            vem = float("nan")
            if agent_obs:
                g = generate(model, tok, data, [x["question"] for x in data.val[:100]], dev)
                vem = exact_match(g, [x["answer"] for x in data.val[:100]])
            tl = float(np.mean(wl)) if wl else float("nan")
            lines = [f"step {step}/{total} (epoch {step * BATCH / len(data.train_tok):.2f})",
                     f"global_schedule factor now: {schedule(step, total):.3f} (warmup 20 steps, then linear decay to 0.1 at the end)"]
            if cur is None:
                lines.append("No optimizer chosen yet: this is the initial choice (use action \"switch\"). "
                             "The model is the pretrained instruct checkpoint (originally trained with AdamW).")
            else:
                lines += [f"current optimizer: {cur['optimizer']}, lr_mult {cur['lr_mult']} (effective lr "
                          f"{tuned_lr[cur['optimizer']] * cur['lr_mult'] * schedule(step, total):.3g})",
                          f"train loss (mean of last {len(wl)} steps): {tl:.4f}"
                          + (f"; previous window: {prev_tl:.4f}" if prev_tl is not None else ""),
                          f"grad norm before clipping (mean / last): {np.mean(wg):.3f} / {wg[-1]:.3f}",
                          f"update/param RMS ratio (mean): {np.mean(wu) if wu else float('nan'):.2e}"]
            lines.append(f"validation (300 held-out train examples): token loss {vl:.4f}"
                         + (f"; exact match on 100 held-out questions (greedy): {vem:.3f}" if agent_obs else ""))
            obs = dict(step=step, total_steps=total, current=cur, state_text="\n".join(lines),
                       history_text=fmt_history(hist))
            dec = controller.decide(obs)
            fam, mult = dec["optimizer"], float(dec["lr_mult"])
            if cur is None or fam != cur["optimizer"]:
                del opt
                torch.cuda.empty_cache()
                opt = build_optimizer(fam, named, tuned_lr[fam], 0.0, muon_filter)
                action = "init" if cur is None else "switch"
                rewarm_start = step
            else:
                action = "set_lr" if mult != cur["lr_mult"] else "keep"
            cur = dict(optimizer=fam, lr_mult=mult)
            hist.append(dict(step=step, optimizer=fam, lr_mult=mult, train_loss=(round(tl, 4) if wl else "n/a"),
                             val_loss=vl, val_em=(vem if agent_obs else float("nan")), action=action))
            rec = dict(step=step, optimizer=fam, action=action, lr_mult=mult, observation=obs["state_text"],
                       val_loss=vl, val_em100=vem, reason=dec.get("reason", ""))
            for k in ("prompt", "response", "parse_ok", "raw_lr_mult"):
                if k in dec:
                    rec[k] = dec[k]
            records.append(rec)
            curve.append(dict(step=step, val_loss=round(vl, 4), val_em100=vem))
            if tag:
                print(f"[{tag}] step {step} -> {action} {fam} x{mult} (val_loss {vl:.4f}, em100 {vem:.3f}) "
                      f"reason: {dec.get('reason', '')[:120]}", flush=True)
            prev_tl = tl if wl else None
            wl, wg, wu = [], [], []
        model.train()
        idx = order[step * BATCH:(step + 1) * BATCH]
        items = [data.train_tok[i] for i in idx]
        ntot = sum(sum(1 for t in l[1:] if t != -100) for _, l in items)
        loss_val = 0.0
        for mb in range(0, BATCH, MICRO):  # gradient accumulation; loss = mean over all batch tokens
            ids, lab, att = collate(items[mb:mb + MICRO], pad_id, dev)
            nt = (lab[:, 1:] != -100).sum().item()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=ids, attention_mask=att, labels=lab)
            (out.loss * nt / ntot).backward()
            loss_val += out.loss.item() * nt / ntot
            del out
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        rw = 1.0 if rewarm_start == 0 else min(1.0, (step - rewarm_start + 1) / REWARM)
        set_lr(opt, schedule(step, total) * cur["lr_mult"] * rw)
        measure = step % 16 == 0
        if measure:
            ps = [p for p in model.parameters() if p.requires_grad and p.ndim == 2][:40]
            before = [p.detach().clone() for p in ps]
        opt.step()
        if measure:
            num = sum(((p.detach() - b) ** 2).sum().item() for p, b in zip(ps, before))
            den = sum((b ** 2).sum().item() for b in before)
            wu.append(math.sqrt(num / max(den, 1e-12)))
            del before
        opt.zero_grad(set_to_none=True)
        wl.append(loss_val)
        wg.append(gn)
        if not math.isfinite(loss_val):
            print(f"[{tag}] non-finite loss at step {step}", flush=True)
    vl = val_loss(model, data, dev, pad_id)
    del opt
    torch.cuda.empty_cache()
    summ = dict(seed=seed, optimizer_steps=total, final_val_loss=round(vl, 4), seconds_train=round(time.time() - t0, 1),
                curve=curve, decisions=[dict(step=r["step"], optimizer=r["optimizer"], lr_mult=r["lr_mult"],
                                             action=r["action"]) for r in records])
    return model, summ, records


class GsmEnv:
    """Task environment for the v2 driver (agent.run_v2): one full fine-tune trajectory of the base model with
    in-memory (CPU, fp32) snapshots, including the step-0 base model, and a uniform running weight average.
    Every decision point evaluates greedy exact match on ALL validation questions (300)."""
    metric_short = "val EM"
    metric_desc = ("greedy exact match on all 300 held-out train questions, higher is better; val loss = token "
                   "loss on the reference GSM8K solutions, which only measures fit to the reference answer style")
    base_reference = True
    ema_decays = (0.995,)  # v3: a single shadow EMA (fp32 on the GPU, ~2 GB)
    ema_note = ""

    def __init__(self, data, tok, seed, total, dec_every, tuned_lr, dev):
        set_seed(seed)
        self.data, self.tok, self.total, self.dec_every, self.tuned_lr, self.dev = data, tok, total, dec_every, tuned_lr, dev
        self.model = load_model(dev)
        self.named = list(self.model.named_parameters())
        rng = np.random.default_rng(seed)
        self.order = np.concatenate([rng.permutation(len(data.train_tok)) for _ in range(2)])
        self.avg, self.avg_n = None, 0

    def describe_step(self, step):
        return (f"step {step}/{self.total} (epoch {step * BATCH / len(self.data.train_tok):.2f}); global_schedule "
                f"factor now: {schedule(step, self.total):.3f} (warmup 20 steps, then linear decay to 0.1 at the end)")

    def extra_state_lines(self, ev):
        return []

    def schedule(self, step):
        return schedule(step, self.total)

    def evaluate(self):
        vl = val_loss(self.model, self.data, self.dev, self.tok.pad_token_id)
        g = generate(self.model, self.tok, self.data, [x["question"] for x in self.data.val], self.dev)
        c = np.array([extract_pred(gg) == gold_number(x["answer"]) for gg, x in zip(g, self.data.val)], float)
        em = float(c.mean())
        return dict(metric=em, se=binom_se(em, len(c)), correct=c, val_loss=vl, loss_se=None)

    def snapshot(self):
        return {n: p.detach().to("cpu", copy=True) for n, p in self.named}

    @torch.no_grad()
    def restore(self, w):
        for n, p in self.named:
            p.copy_(w[n])

    def new_optimizer(self, fam):
        torch.cuda.empty_cache()
        mf = lambda n, p: p.ndim == 2 and "embed" not in n and "lm_head" not in n  # noqa: E731
        return build_optimizer(fam, self.named, self.tuned_lr[fam], 0.0, mf)

    def train_step(self, step, opt, factor):
        model, pad_id = self.model, self.tok.pad_token_id
        model.train()
        idx = self.order[step * BATCH:(step + 1) * BATCH]
        items = [self.data.train_tok[i] for i in idx]
        ntot = sum(sum(1 for t in l[1:] if t != -100) for _, l in items)
        loss_val = 0.0
        for mb in range(0, BATCH, MICRO):
            ids, lab, att = collate(items[mb:mb + MICRO], pad_id, self.dev)
            nt = (lab[:, 1:] != -100).sum().item()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=ids, attention_mask=att, labels=lab)
            (out.loss * nt / ntot).backward()
            loss_val += out.loss.item() * nt / ntot
            del out
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        set_lr(opt, factor)
        ur = None
        if step % 16 == 0:
            ps = [p for p in model.parameters() if p.requires_grad and p.ndim == 2][:40]
            before = [p.detach().clone() for p in ps]
        opt.step()
        if step % 16 == 0:
            num = sum(((p.detach() - b) ** 2).sum().item() for p, b in zip(ps, before))
            den = sum((b ** 2).sum().item() for b in before)
            ur = math.sqrt(num / max(den, 1e-12))
            del before
        opt.zero_grad(set_to_none=True)
        return dict(loss=loss_val, gn=gn, ur=ur)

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
        torch.cuda.empty_cache()

    @torch.no_grad()
    def load_average(self):
        for n, p in self.named:
            p.copy_(self.avg[n])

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
        pass


def load_tuning_v2(path, n_val=300):
    rows = [r for r in read_jsonl(path) if "lr" in r]
    tuning = {}
    table = ["optimizer | tuned_lr | val_exact_match@tuned ± SE (300 qs) | val_loss@tuned | val EM ± SE at other LRs"]
    for fam in FAMILIES:
        r = sorted([x for x in rows if x["family"] == fam], key=lambda x: x["lr"])
        b = max(r, key=lambda x: (x["val_em"], -x["final_val_loss"]))
        tuning[fam] = (b["val_em"], binom_se(b["val_em"], n_val))
        others = ", ".join(f"{x['lr']:g}: {x['val_em']:.3f} ± {binom_se(x['val_em'], n_val):.3f}" for x in r if x is not b)
        table.append(f"{fam} | {b['lr']:g} | {b['val_em']:.3f} ± {tuning[fam][1]:.3f} | {b['final_val_loss']:.4f} | {others}")
    table.append(f"(SE of a difference between two families is about {np.sqrt(2) * binom_se(0.53, n_val):.3f}, so "
                 f"differences below ~{2 * np.sqrt(2) * binom_se(0.53, n_val):.2f} are noise.)")
    return tuning, "\n".join(table)


def append_jsonl(path, rec):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


def load_tuning(path):
    rows = [r for r in read_jsonl(path) if "lr" in r]
    tuned, table = {}, ["optimizer | tuned_lr | val_exact_match@tuned (300 qs) | val_em at other LRs (lr:em) | val_loss@tuned"]
    for fam in FAMILIES:
        r = sorted([x for x in rows if x["family"] == fam], key=lambda x: x["lr"])
        b = max(r, key=lambda x: (x["val_em"], -x["final_val_loss"]))
        tuned[fam] = b["lr"]
        others = ", ".join(f"{x['lr']:g}:{x['val_em']:.3f}" for x in r)
        table.append(f"{fam} | {b['lr']:g} | {b['val_em']:.3f} | {others} | {b['final_val_loss']:.4f}")
    return tuned, "\n".join(table)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "final"], required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke_methods", default="smoketest_scripted,control_snapshot_select,agentic")
    ap.add_argument("--families", default=",".join(FAMILIES), help="tune stage: which families to tune")
    ap.add_argument("--plan", default="0:adamw,agentic,sgd,lion,muon;1:adamw,agentic,sgd,lion,muon;"
                                      "2:adamw,agentic,sgd,lion,muon;0:control_random_switch;1:control_random_switch")
    ap.add_argument("--agent_v1", action="store_true", help="run the original v1 agent instead of agent v2")
    ap.add_argument("--agent_version", default="v3", choices=["v2", "v3"],
                    help="version of the agentic method (v3: argmax-anchored select gate, EMA candidate, stop hint)")
    ap.add_argument("--agent_model", default=os.path.join(ROOT, "models", "Qwen2.5-7B-Instruct"))
    args = ap.parse_args()
    dev = "cuda"
    print("device", torch.cuda.get_device_name(0), "torch", torch.__version__, flush=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE)
    tok.padding_side = "right"
    data = Data(tok)
    sfx = "_smoke" if args.smoke else ""
    total = 24 if args.smoke else len(data.train_tok) // BATCH  # 7173//16 = 448
    dec_every = 4 if args.smoke else 64
    if args.smoke:
        data.val = data.val[:40]
        data.val_tok = data.val_tok[:40]
        data.test = data.test[:40]
        for k in LR_GRID:
            LR_GRID[k] = LR_GRID[k][1:2]
    tune_path = os.path.join(RES, f"gsm8k_tuning{sfx}.jsonl")
    if args.smoke and args.stage == "final" and not os.path.exists(tune_path):
        tune_path = os.path.join(RES, "gsm8k_tuning.jsonl")  # smoke of the v2 agent: reuse the real tuned LRs
    if args.stage == "tune":
        done = {(r["family"], r["lr"]) for r in read_jsonl(tune_path) if "lr" in r}
        for fam in args.families.split(","):
            grid = list(LR_GRID[fam])
            for _ in range(3):
                for lr in grid:
                    if (fam, lr) in done:
                        continue
                    model, s, _ = train_run(data, tok, StaticController(fam), 0, total, dec_every,
                                            {f: lr for f in FAMILIES}, dev)
                    g = generate(model, tok, data, [x["question"] for x in data.val], dev)
                    em = exact_match(g, [x["answer"] for x in data.val])
                    append_jsonl(tune_path, dict(family=fam, lr=lr, val_em=em, final_val_loss=s["final_val_loss"],
                                                 seconds=s["seconds_train"]))
                    done.add((fam, lr))
                    print(f"tune {fam} lr={lr:g}: val_em {em:.3f} val_loss {s['final_val_loss']:.4f}", flush=True)
                    del model
                    torch.cuda.empty_cache()
                rows = sorted([r for r in read_jsonl(tune_path) if r["family"] == fam], key=lambda r: r["lr"])
                if args.smoke:
                    break
                best = max(rows, key=lambda r: (r["val_em"], -r["final_val_loss"]))
                if best["lr"] == rows[0]["lr"]:
                    grid = [rows[0]["lr"] / 3]
                elif best["lr"] == rows[-1]["lr"]:
                    grid = [rows[-1]["lr"] * 3]
                else:
                    break
            append_jsonl(tune_path, dict(family=fam, complete=True))  # marker: this family's grid is final
        return

    # final stage: wait until every family's tuning is complete (tuning may run in parallel jobs)
    t_wait = time.time()
    while not args.smoke and not all(any(r.get("complete") and r["family"] == f for r in read_jsonl(tune_path))
                                     for f in FAMILIES):
        if time.time() - t_wait > 4 * 3600:
            raise RuntimeError("tuning did not complete")
        time.sleep(60)

    tuned, table = load_tuning(tune_path)
    tuning_v2, table_v2 = load_tuning_v2(tune_path)
    print("tuned:", tuned, "\n" + table_v2, flush=True)
    runs_path = os.path.join(RES, f"gsm8k_runs{sfx}.jsonl")
    done = {(r["method"], r["seed"]) for r in read_jsonl(runs_path)}
    # job-side reference: base model (no post-training) test EM
    base_path = os.path.join(RES, "gsm8k", f"base_model_test_generations{sfx}.jsonl")
    claims_path = os.path.join(RES, f"gsm8k_claims{sfx}.jsonl")
    base_claimed = any(r["method"] == "base" for r in read_jsonl(claims_path))
    if not os.path.exists(base_path) and not base_claimed and not args.smoke:
        append_jsonl(claims_path, dict(method="base", seed=-1, job=os.environ.get("SLURM_JOB_ID", "local")))
        m = load_model(dev)
        g = generate(m, tok, data, [x["question"] for x in data.test], dev)
        os.makedirs(os.path.dirname(base_path), exist_ok=True)
        with open(base_path, "w") as f:
            for x, gg in zip(data.test, g):
                f.write(json.dumps({"question": x["question"], "generation": gg}) + "\n")
        gv = generate(m, tok, data, [x["question"] for x in data.val], dev)
        bvem = exact_match(gv, [x["answer"] for x in data.val])
        with open(os.path.join(RES, f"gsm8k_base_model_val{sfx}.json"), "w") as f:
            json.dump(dict(val_em300=bvem, val_loss=val_loss(m, data, dev, tok.pad_token_id)), f)
        print(f"base model val EM {bvem:.4f}; test EM (jobside): {exact_match(g, [x['answer'] for x in data.test]):.4f}", flush=True)
        del m
        torch.cuda.empty_cache()
    task_desc = (f"Supervised fine-tuning (post-training) of the LLM Qwen2.5-0.5B-Instruct (full fine-tune, 494M "
                 f"params) on GSM8K grade-school math solutions, batch size {BATCH}, gradient clipping 1.0, no weight "
                 f"decay. Fixed budget of {total} optimizer steps (about 1 epoch). Objective: maximise final greedy "
                 f"exact-match accuracy on held-out GSM8K questions at step {total}. You get "
                 f"{math.ceil(total / dec_every)} decision points, every {dec_every} steps.")
    task_desc_v2 = (f"Supervised fine-tuning (post-training) of the LLM Qwen2.5-0.5B-Instruct (full fine-tune, 494M "
                    f"params) on GSM8K grade-school math solutions, batch size {BATCH}, gradient clipping 1.0, no weight "
                    f"decay. Budget of at most {total} optimizer steps (about 1 epoch; you may use fewer). Objective: "
                    f"maximise greedy exact-match accuracy of the SUBMITTED model on held-out GSM8K questions. You get "
                    f"{math.ceil(total / dec_every)} decision points, every {dec_every} steps; a snapshot of the weights "
                    f"is kept at every decision point, including step_0 = the original pretrained instruct model "
                    f"before any fine-tuning (which is also a valid submission).")
    llm = None
    plan = []
    for part in args.plan.split(";"):
        s, ms = part.split(":")
        plan += [(m, int(s)) for m in ms.split(",")]
    if args.smoke:
        plan = [(m, 0) for m in args.smoke_methods.split(",")]
    for m, seed in plan:
        # several jobs may share one plan: skip runs finished or claimed by another job
        done = {(r["method"], r["seed"]) for r in read_jsonl(runs_path)}
        me = os.environ.get("SLURM_JOB_ID", "local")  # a requeued job may redo its own interrupted claims
        claimed = {(r["method"], r["seed"]) for r in read_jsonl(claims_path) if str(r.get("job")) != me}
        if (m, seed) in done or (m, seed) in claimed:
            continue
        append_jsonl(claims_path, dict(method=m, seed=seed, job=os.environ.get("SLURM_JOB_ID", "local"),
                                       time=time.time()))
        v2 = m in ("agentic", "control_snapshot_select", "smoketest_scripted") and not args.agent_v1
        if m in FAMILIES:
            ctrl, ao = StaticController(m), False
        elif m == "agentic" and v2:
            if llm is None:
                llm = LocalLLM(args.agent_model, dev)
            ctrl = LLMControllerV2(llm, task_desc_v2, FAMILIES, table_v2, tuned, GsmEnv.metric_desc,
                                   version=args.agent_version)
        elif m == "control_snapshot_select":
            ctrl = SnapshotSelectController("adamw")
        elif m == "smoketest_scripted":
            assert args.smoke
            ctrl = ScriptedTestController()
        elif m == "agentic":
            if llm is None:
                llm = LocalLLM(args.agent_model, dev)
            ctrl, ao = LLMController(llm, task_desc, FAMILIES, table, tuned), True
        elif m == "control_random_switch":
            ctrl, ao = RandomController(FAMILIES, seed), True
        else:
            raise ValueError(m)
        if v2:
            t0 = time.time()
            env = GsmEnv(data, tok, seed, total, dec_every, tuned, dev)
            ver = args.agent_version if m in ("agentic", "smoketest_scripted") else "v2"
            out = run_v2(env, ctrl, FAMILIES, tuning_v2, tuned, tag=f"{m}/s{seed}", ungated=(m == "smoketest_scripted"),
                         version=ver)
            model, recs = env.model, out["records"]
            del env
            summ = dict(seed=seed, optimizer_steps=out["optimizer_steps"], final_val_loss=round(out["selected_val_loss"], 4),
                        seconds_train=round(time.time() - t0, 1),
                        curve=[dict(step=c["step"], val_loss=c["val_loss"], val_em300=c["metric"],
                                    optimizer_steps=c["optimizer_steps"]) for c in out["curve"]],
                        decisions=out["decisions"], selected=out["selected"], stopped_at=out["stopped_at"],
                        candidates=out["candidates"], action_counts=out["action_counts"], agent_version=ver,
                        select_gate=out.get("select_gate"), budget=total)
            val_em = out["selected_val_metric"]  # EM on all validation questions, measured during the run
            t1 = time.time()
        else:
            model, summ, recs = train_run(data, tok, ctrl, seed, total, dec_every, tuned, dev, agent_obs=ao,
                                          tag=f"{m}/s{seed}")
            t1 = time.time()
            gv = generate(model, tok, data, [x["question"] for x in data.val], dev)
            val_em = exact_match(gv, [x["answer"] for x in data.val])
        g = generate(model, tok, data, [x["question"] for x in data.test], dev)
        em = exact_match(g, [x["answer"] for x in data.test])
        gp = os.path.join(RES, "gsm8k", f"{m}_s{seed}{sfx}.jsonl")
        os.makedirs(os.path.dirname(gp), exist_ok=True)
        with open(gp, "w") as f:
            for x, gg in zip(data.test, g):
                f.write(json.dumps({"question": x["question"], "generation": gg}) + "\n")
        dl = None
        if m not in FAMILIES:
            dl = os.path.join(RES, "logs", f"gsm8k_{m}_s{seed}{sfx}_decisions.jsonl")
            os.makedirs(os.path.dirname(dl), exist_ok=True)
            with open(dl, "w") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")
        summ.update(method=m, generations=os.path.relpath(gp, ROOT), decision_log=(os.path.relpath(dl, ROOT) if dl else None),
                    test_em_jobside=round(em, 4), final_val_em300=round(val_em, 4), seconds_gen=round(time.time() - t1, 1), tuned_lr=tuned)
        append_jsonl(runs_path, summ)
        print(f"DONE {m} s{seed}: val_loss {summ['final_val_loss']:.4f} val EM {val_em:.4f} test EM(jobside) {em:.4f} "
              f"steps {summ['optimizer_steps']} selected {summ.get('selected')}", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
