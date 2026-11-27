"""Aggregate run records -> results/analysis.json + figures/*.png.

Statistics are computed on the train-derived *validation* splits only (CIFAR 5k val acc,
GSM8K 300-question val exact match / val loss).  Test-set metrics are left to the post-run
scorer (scoring mode).
"""
import glob
import json
import os
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
# fixed method -> color mapping (validated default categorical palette, fixed order)
COLORS = {"agentic": "#2a78d6", "adamw": "#eb6834", "sgd": "#1baf7a", "lion": "#eda100", "muon": "#e87ba4",
          "control_random_switch": "#008300", "control_adamw_to_sgd": "#6250d6", "control_snapshot_select": "#8a8984",
          "control_hparam_policy_v6": "#0f8a8f", "control_hparam_policy_v7": "#0f8a8f"}
ORDER = list(COLORS)
STATIC = ["sgd", "adamw", "lion", "muon"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e5e1", "grid.linewidth": 0.6, "axes.edgecolor": "#8a8984",
                     "font.size": 9, "axes.titlesize": 10, "legend.frameon": False})


def rj(p):
    p = os.path.join(ROOT, p)
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def dedup(rows):
    out = {}
    for r in rows:
        out[(r["method"], r["seed"])] = r
    return list(out.values())


def compare(a, b, n_boot=10000, seed=0):
    """Mean difference a-b with bootstrap CI, Welch t-test and Cohen's d."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    diffs = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n_boot)]
    ok = len(a) > 1 and len(b) > 1
    t = stats.ttest_ind(a, b, equal_var=False) if ok else None
    sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) if ok else float("nan")
    return dict(diff=float(a.mean() - b.mean()), ci95=[float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
                welch_t=(float(t.statistic) if t else None), p=(float(t.pvalue) if t else None),
                cohens_d=(float((a.mean() - b.mean()) / sd) if ok and sd > 0 else None))


def summarize(rows, key):
    by = defaultdict(list)
    for r in rows:
        by[r["method"]].append(r[key])
    return {m: dict(mean=float(np.mean(v)), std=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, n=len(v),
                    values=[float(x) for x in v]) for m, v in by.items()}


ACTIONS = ["init", "keep", "set_lr", "set_wd", "set_nb", "switch", "rollback", "stop", "start_average", "select"]


def decision_stats(rows):
    out = {}
    for m in ("agentic", "control_random_switch", "control_adamw_to_sgd", "control_snapshot_select",
              "control_hparam_policy_v6", "control_hparam_policy_v7"):
        rs = [r for r in rows if r["method"] == m]
        if not rs:
            continue
        sw = [sum(d["action"] == "switch" for d in r["decisions"]) for r in rs]
        lr = [sum(d["action"] == "set_lr" for d in r["decisions"]) for r in rs]
        per_action = {a: [sum(d["action"] == a for d in r["decisions"]) for r in rs] for a in ACTIONS}
        gated = []
        for r in rs:
            dl = r.get("decision_log")
            recs = rj(dl) if dl else []
            gated.append(sum(bool(x.get("gated")) for x in recs))
        out[m] = dict(mean_switches=float(np.mean(sw)), mean_set_lr=float(np.mean(lr)),
                      action_totals={a: int(sum(v)) for a, v in per_action.items() if sum(v)},
                      runs_using_action={a: int(sum(x > 0 for x in v)) for a, v in per_action.items() if sum(v)},
                      blocked_requests_total=int(sum(gated)), n_runs=len(rs),
                      optimizer_steps={r["seed"]: r["optimizer_steps"] for r in rs},
                      selected={r["seed"]: r.get("selected") for r in rs if r.get("selected")},
                      initial=dict(Counter(r["decisions"][0]["optimizer"] for r in rs)),
                      final=dict(Counter([d for d in r["decisions"] if d["action"] != "select"][-1]["optimizer"]
                                         for r in rs)),
                      traces={r["seed"]: [(d["step"], d["optimizer"], d["lr_mult"], d["action"], d.get("target"))
                                          + ((d["wd_mult"],) if "wd_mult" in d else ())
                                          for d in r["decisions"]] for r in rs})
    return out


def select_stats(rows):
    """v3: requested vs applied final selection, gate status, EMA / average candidate usage (validation only)."""
    out = {}
    for r in sorted([r for r in rows if r["method"] == "agentic"], key=lambda r: r["seed"]):
        recs = rj(r["decision_log"]) if r.get("decision_log") else []
        sel = [x for x in recs if x.get("action") == "select"]
        if not sel or "select_gate" not in sel[-1]:
            continue
        x = sel[-1]
        c = {k["name"]: k for k in x["candidates"]}
        out[r["seed"]] = dict(requested=x["requested_select"], applied=x["selected"], gate=x["select_gate"],
                              default=x["default_candidate"], applied_val=round(x["selected_val_metric"], 4),
                              requested_val=round(c[x["requested_select"]]["metric"], 4) if x["requested_select"] in c else None,
                              ema_vals={n: round(k["metric"], 4) for n, k in c.items() if n.startswith("ema_")},
                              average_val=(round(c["average"]["metric"], 4) if "average" in c else None),
                              final_val=next((round(k["metric"], 4) for n, k in c.items()
                                              if "final weights" in str(k.get("optimizer", ""))), None),
                              base_val=(round(c["step_0"]["metric"], 4) if "step_0" in c else None),
                              stopped_at=r.get("stopped_at"), optimizer_steps=r["optimizer_steps"],
                              stop_hint_shown=sum(bool(y.get("stop_hint")) for y in recs))
    return out


def parse_fail_rate(task):
    n = f = 0
    for p in glob.glob(os.path.join(ROOT, "results", "logs", f"{task}_agentic_s*_decisions.jsonl")):
        if "smoke" in p:
            continue
        for l in open(p):
            r = json.loads(l)
            n += 1
            f += (not r.get("parse_ok", True))
    return dict(decisions=n, parse_failures=f)


def bar_plot(summ, title, ylabel, path, ylim=None):
    ms = [m for m in ORDER if m in summ]
    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    for i, m in enumerate(ms):
        s = summ[m]
        ax.bar(i, s["mean"], width=0.6, color=COLORS[m], alpha=0.85, edgecolor="white", linewidth=2)
        ax.errorbar(i, s["mean"], yerr=s["std"], color="#0b0b0b", capsize=3, lw=1)
        ax.scatter(np.full(s["n"], i) + np.linspace(-0.12, 0.12, s["n"]), s["values"], s=14, color="#0b0b0b",
                   zorder=3, edgecolor="white", linewidth=0.8)
    ax.set_xticks(range(len(ms)))
    short = {"control_random_switch": "ctrl:\nrandom switch", "control_adamw_to_sgd": "ctrl:\nadamw→sgd",
             "control_snapshot_select": "ctrl:\nsnapshot select",
             "control_hparam_policy_v6": "ctrl:\nhparam policy v6",
             "control_hparam_policy_v7": "ctrl:\nhparam policy v7"}
    ax.set_xticklabels([short.get(m, m) for m in ms], fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlabel("bars: mean ± std over seeds; dots: individual seeds", fontsize=7, color="#52514e")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def curve_plot(rows, key, title, ylabel, path):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for m in ORDER:
        rs = [r for r in rows if r["method"] == m]
        if not rs:
            continue
        steps = [c["step"] for c in rs[0]["curve"]]
        vals = np.array([[c[key] for c in r["curve"]] for r in rs if len(r["curve"]) == len(steps)], float)
        ax.plot(steps[1:], np.nanmean(vals, 0)[1:], color=COLORS[m], lw=2, label=m, marker="o", ms=4)
    ax.set_xlabel("optimizer step (step-0 point omitted to zoom in)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def trace_plot(rows, title, path):
    rs = sorted([r for r in rows if r["method"] == "agentic"], key=lambda r: r["seed"])
    if not rs:
        return
    fam_y = {f: i for i, f in enumerate(STATIC)}
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    total = max(r.get("budget", r["optimizer_steps"]) for r in rs)
    total = max([total] + [d["step"] for r in rs for d in r["decisions"]])
    mk = {"rollback": ("<", "rollback"), "stop": ("X", "stop"), "start_average": ("^", "start avg")}
    for k, r in enumerate(rs):
        ds = [d for d in r["decisions"] if d["action"] != "select"]
        sel = [d for d in r["decisions"] if d["action"] == "select"]
        end_all = (ds[-1]["step"] if ds and ds[-1]["action"] == "stop" else
                   (r["decisions"][-1]["step"] if sel else total))
        for j, d in enumerate(ds):
            end = ds[j + 1]["step"] if j + 1 < len(ds) else end_all
            y = fam_y[d["optimizer"]] + (k - (len(rs) - 1) / 2) * 0.16
            ax.plot([d["step"], end], [y, y], color=COLORS[d["optimizer"]], lw=3, solid_capstyle="butt")
            if d["action"] in mk:
                ax.scatter([d["step"]], [y], marker=mk[d["action"]][0], s=22, color="#0b0b0b", zorder=4)
            if d["action"] in ("init", "switch", "set_lr", "set_wd", "set_nb"):  # label decisions that changed optimizer/LR/WD
                ax.text(d["step"] + 3, y + 0.03, f"s{r['seed']} x{d['lr_mult']:g}"
                        + (f" wd{d['wd_mult']:g}" if d.get("wd_mult") is not None else ""), fontsize=5.5, color="#52514e",
                        va="bottom")
            elif d["action"] == "rollback":
                ax.text(d["step"] + 3, y + 0.03, f"s{r['seed']} ->{d.get('target')}", fontsize=5.5, color="#52514e",
                        va="bottom")
        if sel and ds:
            y = fam_y[ds[-1]["optimizer"]] + (k - (len(rs) - 1) / 2) * 0.16
            recs = rj(r["decision_log"]) if r.get("decision_log") else []
            sr = [x for x in recs if x.get("action") == "select"]
            req = sr[-1].get("requested_select") if sr else None
            ax.text(end_all + 4, y, f"s{r['seed']} submit: {sel[0].get('target')}"
                    + (f" (LLM asked {req})" if req and req != sel[0].get("target") else ""), fontsize=5.5,
                    color="#0b0b0b", va="center")
    ax.set_yticks(range(len(STATIC)))
    ax.set_yticklabels(STATIC)
    ax.set_ylim(-0.6, len(STATIC) - 0.4)
    ax.set_xlabel("step (one band per seed; label = lr_mult; ^ start average, < rollback, X stop; right: submitted model)",
                  fontsize=7)
    ax.set_title(title)
    ax.set_xlim(0, total * 1.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def tuning_plot(rows, key, title, ylabel, path):
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for f in STATIC:
        r = sorted([x for x in rows if x["family"] == f and "lr" in x], key=lambda x: x["lr"])
        if not r:
            continue
        lrs = np.array([x["lr"] for x in r])
        b = int(np.argmax([x[key] for x in r]))
        ax.plot(lrs / lrs[b], [x[key] for x in r], color=COLORS[f], lw=2, marker="o", ms=5,
                label=f"{f} (tuned lr {lrs[b]:g})")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("lr / tuned lr")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def v1_block(task, key, version="v1"):
    """Earlier agent variants (archived in results/v1_agentic_archive.jsonl, tagged agent_version v1 / v2)."""
    rs = [r for r in rj("results/v1_agentic_archive.jsonl") if r.get("kind") == "run" and r["task"] == task
          and r.get("agent_version") == version]
    if not rs:
        return None
    v = [r[key] for r in rs]
    return dict(mean=float(np.mean(v)), std=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, n=len(v),
                values=[float(x) for x in v], test_jobside_mean=float(np.mean(
                    [r.get("test_acc_jobside", r.get("test_em_jobside")) for r in rs])))


def task_block(rows, key, tuning_file, task):
    s = summarize(rows, key)
    best = max([m for m in STATIC if m in s], key=lambda m: s[m]["mean"])
    av = s.get("agentic", {}).get("values", [])
    v1 = v1_block(task, key)
    v2 = v1_block(task, key, "v2")
    v3 = v1_block(task, key, "v3") or v1_block(task, key, "v3_rows_v5_ckpts")  # v3 rows (archived at v7 promotion)
    tj = "test_acc_jobside" if task == "cifar10" else "test_em_jobside"
    return s, dict(agentic_version=sorted({r.get("agent_version", "?") for r in rows if r["method"] == "agentic"}),
                   agentic_v2=v2, agentic_vs_v2=(compare(av, v2["values"]) if av and v2 else None),
                   agentic_v3=v3, agentic_vs_v3=(compare(av, v3["values"]) if av and v3 else None),
                   select_v3=select_stats(rows),summary=s, val_loss=summarize(rows, "final_val_loss"), best_static_by_val=best,
                   agentic_vs_best_static=compare(av, s[best]["values"]) if av else None,
                   agentic_vs_each={m: compare(av, s[m]["values"]) for m in s if m != "agentic"} if av else {},
                   agentic_v1=v1, agentic_v2_vs_v1=(compare(av, v1["values"]) if av and v1 else None),
                   test_jobside_direction_only=summarize(rows, tj),
                   decisions=decision_stats(rows), parse=parse_fail_rate(task), tuning=rj(tuning_file))


def main():
    os.makedirs(FIG, exist_ok=True)
    out = {}
    c = dedup(rj("results/cifar10_runs.jsonl"))
    if c:
        s, blk = task_block(c, "final_val_acc", "results/cifar10_tuning.jsonl", "cifar10")
        out["cifar10"] = dict(metric="final val acc (5k held-out from train, flip-TTA)", **blk)
        lo = min(min(v["values"]) for v in s.values())
        hi = max(max(v["values"]) for v in s.values())
        bar_plot(s, "CIFAR-10: final validation accuracy (5k held-out from train)", "val accuracy",
                 os.path.join(FIG, "cifar10_final_val_acc.png"), ylim=(lo - 0.01, hi + 0.005))
        curve_plot(c, "val_acc", "CIFAR-10: validation accuracy during training (mean over seeds)", "val accuracy",
                   os.path.join(FIG, "cifar10_val_curves.png"))
        trace_plot(c, "CIFAR-10: agent's optimizer choice over training", os.path.join(FIG, "cifar10_agent_traces.png"))
        tuning_plot(blk["tuning"], "final_val_acc", "CIFAR-10 LR tuning (seed 0)", "val accuracy",
                    os.path.join(FIG, "cifar10_tuning.png"))
    g = dedup(rj("results/gsm8k_runs.jsonl"))
    if g:
        s, blk = task_block(g, "final_val_em300", "results/gsm8k_tuning.jsonl", "gsm8k")
        out["gsm8k"] = dict(metric="final val exact match (300 held-out train questions, greedy)", **blk)
        bar_plot(s, "GSM8K SFT: final validation exact match (300 held-out)", "val exact match",
                 os.path.join(FIG, "gsm8k_final_val_em.png"))
        curve_plot(g, "val_loss", "GSM8K SFT: validation token loss during training (mean over seeds)",
                   "val loss", os.path.join(FIG, "gsm8k_val_loss_curves.png"))
        trace_plot(g, "GSM8K SFT: agent's optimizer choice over training", os.path.join(FIG, "gsm8k_agent_traces.png"))
        tuning_plot(blk["tuning"], "val_em", "GSM8K LR tuning (seed 0)", "val exact match",
                    os.path.join(FIG, "gsm8k_tuning.png"))
    with open(os.path.join(ROOT, "results", "analysis.json"), "w") as f:
        json.dump(out, f, indent=1)
    for k, v in out.items():
        print("==", k, v["metric"])
        for m in ORDER:
            if m in v["summary"]:
                s = v["summary"][m]
                print(f"  {m:24s} {s['mean']:.4f} ± {s['std']:.4f} (n={s['n']})  val_loss {v['val_loss'][m]['mean']:.4f}")
        print("  best static:", v["best_static_by_val"], "agentic vs best:", v["agentic_vs_best_static"])
        for m, cmp in v["agentic_vs_each"].items():
            print(f"   vs {m}: {cmp}")
        print("  agentic version:", v["agentic_version"])
        print("  v1 agent:", v["agentic_v1"], "\n  current vs v1:", v["agentic_v2_vs_v1"])
        print("  v2 agent:", v["agentic_v2"], "\n  current vs v2:", v["agentic_vs_v2"])
        for sd, x in v["select_v3"].items():
            print("   select s%s:" % sd, x)
        print("  parse:", v["parse"])
        for m, d in v["decisions"].items():
            print("  ", m, {x: y for x, y in d.items() if x != "traces"})


if __name__ == "__main__":
    main()
