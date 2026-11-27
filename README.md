# Agentic Optimization

**Question.** Can an LLM agent beat tuned static optimizers at an equal optimizer-step budget? The agent reads training dynamics and checkpoint evaluations, and may switch optimizer family (SGD, AdamW, Lion, Muon) and learning rate mid-training.

**Tasks.** We test this on CIFAR-10 image classification and on GSM8K supervised post-training of Qwen2.5-0.5B-Instruct.

**Agent.** Qwen2.5-7B-Instruct, run locally.

**Reading the numbers.** All numbers in this README are validation numbers, from data carved out of the train split. The post-run scorer computes the test metrics from `results/scoring_manifest.json`.

## Update: Agent v7 (latest iteration, CIFAR only)
- **Per-group AdamW hyperparameters.** The `main` group (conv/linear weights) and the `normbias` group (BN and bias params) get separate settings. These were chosen by a pre-registered two-stage screen: 24 discovery seeds, then 24 **fresh** confirmation seeds. All gates are validation-only.
- **Winner G.** Main wd ×8 (0.8), no decay on norm/bias, norm/bias LR ×2. On the confirmation seeds it gains **+0.39 ± 0.06 pp** vs the static setting, positive in 22 of 24.
- **Integrity finding.** The previously scored agentic checkpoints on disk were attempt 2's v5 models (val 0.9306), not v3.
- **Results.** Agentic v7 val is **0.9345**, vs adamw 0.9297 (+0.48 pp, p = 0.02) and muon 0.9300.
- **Promotion.** The guard (mean ≥ 0.9330 and ≥ the on-disk checkpoint in ≥ 4 of 5 seeds) passed 5 of 5, so v7 was promoted.
- **H3.** The LLM wrote ×1 in all 40 decisions. Agentic v7 is **bit-identical** to `control_hparam_policy_v7`, the fixed rule with no LLM. The gain comes from the design-time hyperparameter screen, not from online agent decisions.
- **Caveat.** The anchors were tuned on 288 dev-seed runs, against 5–6 LR runs per static family.

See `REPORT.md` §0. Jobs: `dsi-slurm-artifacts/2341930` and `dsi-slurm-artifacts/2341931`.

## Update: Agent v3 (previous iteration)
Only the `agentic` method was re-run: 5 CIFAR seeds and 3 GSM8K seeds. Its changes:
- the final `select` defaults to the validation argmax, and a code gate overrides any pick that is not ≥ 2 paired SE better than the argmax;
- free shadow-EMA candidates, with BN recalibration on CIFAR;
- a `stop` hint;
- the submitted weights are written to the scored artifacts.

The v2 agentic rows are archived in `results/v1_agentic_archive.jsonl` with `agent_version="v2"`.

Validation results:
- **CIFAR:** agentic v3 0.9316 vs adamw 0.9297 and muon 0.9300. The difference is +0.16 to +0.19 pp, p ≈ 0.12–0.14, so not significant. In 4 of 5 seeds the submitted model was `ema_0.99`.
- **GSM8K:** agentic v3 0.583 vs best static 0.540 (p = 0.036). This gain comes **entirely** from submitting the step-0 base model in all 3 seeds. The agent declined to keep any fine-tuned weights; it did not optimize better.
- **The gate never had to override.** The LLM itself requested the validation argmax in all 8 runs. It still never used `stop`.
- **H3:** v3 matches `control_snapshot_select`. CIFAR differs by +0.02 pp (p = 0.83). On GSM8K both submit identical base weights. The LLM adds nothing beyond the mechanism.

See `REPORT.md` §0.

## Update: Agent v2 (previous iteration)
The agentic runs were re-run with a checkpoint-aware, noise-aware and state-preserving controller. It has:
- in-memory snapshots, including the GSM8K base model, with `rollback`, `stop` and a final `select`;
- agent-triggered tail averaging, with BN recalibration on CIFAR;
- 2-SE and dwell gates on switches;
- optimizer-state carry-over and a 5-step re-warmup;
- 300-question EM ± SE observations.

A new no-LLM control, `control_snapshot_select`, uses the same mechanism with an argmax rule. Static baselines were not re-run.

Validation results:
- **CIFAR:** agentic v2 0.9302 vs best static 0.9300 (v1 0.9284). It now ties the best static method.
- **GSM8K:** agentic v2 0.517 vs best static 0.540 (v1 0.493).
- **`control_snapshot_select`:** CIFAR 0.9314; GSM8K **0.595**. On GSM8K it submits the base model and beats every static method.

Conclusion: the checkpoint mechanism carries the value; the 7B LLM's reasoning did not exploit it (H3). See `REPORT.md` §0, §5.7–5.8 and §6.3–6.4. The v1 findings below are kept as the prior variant.

## Key findings (v1, prior variant)
- **CIFAR-10 (5 seeds):** the agent ties the best tuned static optimizers.
  - Validation accuracy: agentic 0.928, Muon 0.930, AdamW 0.930. The difference is −0.17 pp, 95% CI [−0.36, +0.02], so not significant.
  - It is far better than poorly suited static choices (SGD and Lion, +3.9 pp) and than a fixed SWATS-style AdamW→SGD switch (+1.4 pp).
- **GSM8K SFT (3 seeds):** the agent is *worse* than every tuned static optimizer.
  - Validation exact match: agentic 0.493 vs AdamW and Muon 0.540, a difference of −4.7 pp (p = 0.22).
  - It is no better than random switching (0.493).
- **What the agent's value comes from.** Mostly its *initial* choice, read from the tuning table. Mid-run switches reset optimizer state and cost performance. On GSM8K the agent also over-reacted to noisy exact-match estimates.
- **Surprise.** On GSM8K, the base instruct model without any SFT (validation exact match 0.583) beats every fine-tuned model. The decision that matters most is whether to train at all, not which optimizer to use.
- **Verdict.** The hypothesis "an agent can do much better than Adam or any static optimizer" is **not supported** in this setting. See `REPORT.md` for statistics and caveats; the main caveat is that the agent was a 7B model, because no API key was available.

## Reproduce
Run everything from the workspace root. All training runs through Slurm on the DSI cluster.
```bash
source .venv/bin/activate          # deps in pyproject.toml / uv.lock
sbatch --chdir="$PWD" scripts/cifar_full.sbatch                  # tuning + 7 methods x 5 seeds
FAMS=adamw sbatch --chdir="$PWD" --export=ALL scripts/gsm8k_worker.sbatch   # GSM8K tuning + final runs (one worker per family; workers share runs via results/gsm8k_claims.jsonl)
# Agent v2 (this iteration): smoke, then agentic + control_snapshot_select only (static runs reused)
sbatch --chdir="$PWD" --exclude=j004-ds,j002-ds scripts/smoke_v2.sbatch
sbatch --chdir="$PWD" --exclude=j004-ds,j002-ds scripts/cifar_v2.sbatch
sbatch --chdir="$PWD" --exclude=j004-ds,j002-ds scripts/gsm8k_v2_worker.sbatch   # submit 2-3 copies; they share the plan
# Agent v3 (latest): smoke, then agentic only (move old agentic rows out of results/*_runs.jsonl and gsm8k_claims.jsonl first)
sbatch --chdir="$PWD" scripts/smoke_v3.sbatch
sbatch --chdir="$PWD" scripts/cifar_v3.sbatch
sbatch --chdir="$PWD" scripts/gsm8k_v3_worker.sbatch   # submit 2 copies (WORKER_DELAY=90 for the second); they share the plan
python src/build_manifest.py       # -> results/scoring_manifest.json
python src/analyze.py              # -> results/analysis.json, figures/*.png
```

## Layout
- `src/`: the code.
  - `optim_lib.py`: the optimizers.
  - `agent.py`: the LLM controller and the controls.
  - `cifar_experiment.py`, `gsm8k_experiment.py`: the experiments.
  - `cifar_model.py`, `cifar_predict.py`: the model and the scoring entry point.
  - `build_manifest.py`, `analyze.py`: the manifest builder and the analysis.
- `results/`:
  - run records (`*_runs.jsonl`, `*_tuning.jsonl`) and `analysis.json`;
  - `ckpt/`: CIFAR checkpoints;
  - `gsm8k/`: generations;
  - `logs/`: agent decision logs, including prompts and responses;
  - `scoring_manifest.json`.
- `figures/`: accuracy bars, validation curves, agent decision traces and tuning curves.
- `planning.md`: the plan. `REPORT.md`: the full report. `literature_review.md`, `resources.md`: background.
- `dsi-slurm-artifacts/<JOB_ID>/`: Slurm logs.
