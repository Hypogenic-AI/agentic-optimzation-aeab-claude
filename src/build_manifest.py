"""Build results/scoring_manifest.json from the run records written by the Slurm jobs."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def rj(p):
    p = os.path.join(ROOT, p)
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def main():
    man = {"cifar10": {"runs": []}, "gsm8k": {"base_model": "models/Qwen2.5-0.5B-Instruct", "runs": []}}
    seen = set()
    # the latest record of a (method, seed) wins (re-runs append to the jsonl files)
    last = lambda rows: list({(r["method"], r["seed"]): r for r in rows}.values())  # noqa: E731
    for r in last(rj("results/cifar10_runs.jsonl")):
        key = ("c", r["method"], r["seed"])
        if key in seen or not os.path.exists(os.path.join(ROOT, r["checkpoint"])):
            continue
        seen.add(key)
        e = {"method": r["method"], "seed": r["seed"], "optimizer_steps": int(r["optimizer_steps"]),
             "checkpoint": r["checkpoint"]}
        if r["method"] == "agentic":
            e["decision_log"] = r["decision_log"]
        man["cifar10"]["runs"].append(e)
    for r in last(rj("results/gsm8k_runs.jsonl")):
        key = ("g", r["method"], r["seed"])
        if key in seen or not os.path.exists(os.path.join(ROOT, r["generations"])):
            continue
        seen.add(key)
        e = {"method": r["method"], "seed": r["seed"], "optimizer_steps": int(r["optimizer_steps"]),
             "generations": r["generations"]}
        if r["method"] == "agentic":
            e["decision_log"] = r["decision_log"]
        man["gsm8k"]["runs"].append(e)
    for task in man:
        for e in man[task]["runs"]:
            for k in ("checkpoint", "generations", "decision_log"):
                if k in e:
                    assert os.path.exists(os.path.join(ROOT, e[k])), e[k]
    out = os.path.join(ROOT, "results", "scoring_manifest.json")
    with open(out, "w") as f:
        json.dump(man, f, indent=2)
    from collections import Counter
    for t in man:
        print(t, dict(Counter(e["method"] for e in man[t]["runs"])))


if __name__ == "__main__":
    main()
