# Agentic Optimization: Can an LLM agent that watches training choose and switch optimizers better than a tuned static optimizer?

> **About the numbers in this report.** This run is in scoring mode. The held-out **test** metrics (CIFAR-10 test accuracy and GSM8K test exact match) are computed independently by the post-run scorer from `results/scoring_manifest.json`, and that scorer is authoritative.
>
> - All numbers below are **validation** numbers, measured on data carved out of the *train* split. These are the same signals the agent and the tuning used.
> - Our job-side test evaluations are mentioned only as a direction (better or worse), not as values.

## 0. Update: Agent v7 (per-group hyperparameters, confirmed screen) — latest iteration

This iteration changes **only CIFAR-10**: the `agentic` method and one new control. Everything else is byte-for-byte unchanged:
- the static baselines (sgd, adamw, lion, muon), with their tuned LRs, WD, single parameter group, checkpoints and rows;
- all existing `control_*` runs;
- the splits, architecture, augmentation, label smoothing, batch size and schedule;
- the 1080 / 448 step budgets, the agent LLM (Qwen2.5-7B-Instruct) and `src/cifar_predict.py`;
- all GSM8K code, runs and generations.

Every gate in this section is a **validation** number (5k images carved from train). The test split was never read for any decision. Jobs: `dsi-slurm-artifacts/2341930` (unit checks, smoke test and screen) and `dsi-slurm-artifacts/2341931` (integrity check, full run and promotion). Both COMPLETED.

### 0.1 Integrity finding: the scored agentic checkpoints were the v5 models
`*.pt` files are gitignored, so resetting the repository to a parent commit does not restore them. The pre-run integrity check (`--stage integrity`, which runs each checkpoint through `src/cifar_predict.py`) re-measured all 40 manifest checkpoints:
- **35 match their rows.** That is every static run, `control_*` run and snapshot control.
- **The canonical `cifar10_agentic_s{0..4}.pt` do not hold the v3 models.** Their val is 0.9324 / 0.9296 / 0.9304 / 0.9294 / 0.9312 (mean **0.9306**), against 0.9312 / 0.9328 / 0.9336 / 0.9288 / 0.9318 in the v3 rows. Three seeds mismatch outright, and the values equal attempt 2's v5 models.

Doing nothing would therefore have scored those v5 models. They were the reference for the promotion guard (§0.5). Their rows are archived in `results/v1_agentic_archive.jsonl` as `agent_version="v3_rows_v5_ckpts"`, together with the val each on-disk checkpoint actually had. After promotion, the post-run integrity check reports **0 / 45 mismatches**.

### 0.2 What changed
- **`src/optim_lib.py`**
  - `build_optimizer(..., split_normbias=True)`, AdamW only, creates two parameter groups:
    - `main`: the conv and linear weights, ≥ 2 dimensions (6 convs plus the head);
    - `normbias`: all params with < 2 dimensions. In CifarNet these are the 6 BatchNorm biases and the whiten bias; the BN weights and the whiten weight are frozen.
  - `set_group_hparams(opt, wd_mult, nb_wd_mult, nb_lr_mult)` changes the values in place on the `param_group`. There is no state reset and no extra step. `set_lr` multiplies by a per-group `lr_scale` only when that key exists.
  - **What the code did before.** The single-group AdamW used by the static baseline applies weight decay 0.1 to *all* trainable params, the norm and bias parameters included.
  - **Static path is bit-identical.** Unit check: static AdamW seed 0, all 1080 steps, old optimizer code vs new code. Val acc, val loss and every weight are bit-identical. Old code run twice is also identical, so the comparison is decidable.
  - **Existing control paths are unchanged.** The v2 `run_v2` path of `control_snapshot_select` and the v6 policy path match the `a7a96e3` and `aeff914` modules bit-for-bit.
- **`src/agent.py`**
  - `version="v7"` adds `set_nb` and two knobs, `nb_wd_mult` ∈ {0, 1} and `nb_lr_mult` ∈ {0.5, 1, 2}.
  - All knobs are in **anchored units**: 1 = the confirmed screen winner.
  - A rollback restores the knob values that were in effect at the snapshot.
  - Each decision record logs the absolute `lr`, `weight_decay`, `nb_weight_decay` and `nb_lr`.
  - The v3 argmax-anchored select, the EMAs with BN recalibration, the gates and the stop hint are unchanged.
  - The v5/v6 infrastructure was ported from `aeff914`.
- **`src/cifar_experiment.py`**
  - `--stage screen7` with pre-registered constants (`SCREEN7_*`);
  - the methods `agentic_v7` and `control_hparam_policy_v7`;
  - `--stage integrity`;
  - `--stage promote7`, which applies the guard against the val of the checkpoints on disk (`GUARD7_*`).
  - New checkpoints were written only to temporary names until the guard passed.

### 0.3 Two-stage screen (`results/cifar10_hparam_screen_v7.jsonl`)
**Setup.** AdamW, 1080 steps, constant per-group policy from step 0, lr ×1, using v3's candidate set (snapshots, final weights, EMAs with BN recalibration). Each policy is written as (wd×, nb_wd×, nb_lr×):
- wd× is relative to 0.1;
- nb_* are relative to the main group's value.

The metric is the paired difference vs A on the val-argmax candidate. There were 192 discovery runs and 96 confirmation runs, with no checkpoints and no test evaluation.

**Discovery** (seeds 100–123, n = 24):

| policy | wd×, nb_wd×, nb_lr× | argmax val | gain vs A ± SE | z | seeds > 0 | final-weights gain |
|---|---|---|---|---|---|---|
| A | 1, 1, 1 (= static adamw) | 0.9321 | — | — | — | — |
| B | 4, 1, 1 (v6 winner) | 0.9338 | +0.171 ± 0.052 pp | 3.3 | 16 | +0.179 |
| C | 4, 0, 1 | 0.9344 | +0.230 ± 0.049 | 4.7 | 20 | +0.212 |
| D | 4, 0, 2 | 0.9353 | +0.317 ± 0.054 | 5.8 | 20 | +0.270 |
| E | 4, 0, 4 | 0.9346 | +0.246 ± 0.043 | 5.7 | 19 | +0.159 |
| F | 6, 0, 2 | 0.9356 | +0.350 ± 0.038 | 9.2 | 23 | +0.319 |
| **G** | **8, 0, 2** | **0.9359** | **+0.382 ± 0.049** | 7.7 | 22 | +0.380 |
| H | 1, 0, 2 | 0.9323 | +0.018 ± 0.039 | 0.5 | 12 | +0.004 |

The top 2 were G and F. B was also run on the confirmation seeds, because the pre-registered fallback rule needs its confirmation gain. That adds 24 runs to the 72 in the proposal.

**Confirmation** (fresh seeds 200–223, n = 24):

| policy | argmax val | gain vs A ± SE | z | seeds > 0 | final-weights gain |
|---|---|---|---|---|---|
| A | 0.9321 | — | — | — | — |
| **G** (8, 0, 2) | **0.9360** | **+0.393 ± 0.059 pp** | **6.7** | **22 / 24** | +0.378 |
| F (6, 0, 2) | 0.9351 | +0.293 ± 0.059 | 5.0 | 20 / 24 | +0.256 |
| B (4, 1, 1) | 0.9344 | +0.232 ± 0.057 | 4.1 | 19 / 24 | +0.238 |

**Rule outcome: WINNER = G.** G meets all three thresholds: gain ≥ +0.25 pp, z ≥ 2.5 and ≥ 17 / 24 positive seeds.

Unlike v6's wd ×4, G's gain **did not shrink** on fresh seeds (+0.38 pp in discovery, +0.39 pp in confirmation).

What the screen shows:
- The norm/bias split stacks with the main-group decay. Taking decay off norm/bias (C vs B) adds about +0.06 pp, and the 2× norm/bias LR (D vs C) adds about +0.09 pp.
- The split alone, without the stronger main-group decay, does nothing (H ≈ A).
- Stronger main-group decay keeps helping up to the grid edge (D < F < G). The optimum may lie beyond wd ×8. The grid was pre-registered, so it was not extended.

### 0.4 Agent v7 and the control on seeds 0–4
**Anchors.** For AdamW, the anchors are:
- main group: lr 0.008, wd 0.8;
- normbias group: wd 0, lr 0.016.

The prompt shows the screen table only in anchored units.

**What the LLM did.**
- It wrote `lr_mult = wd_mult = nb_wd_mult = nb_lr_mult = 1` in **all 40 decisions** (init plus 7 keeps per seed), with no set_* actions, rollbacks or stops.
- At select, it requested the val argmax in 5 of 5 seeds: `step_1080` on s0 and `ema_0.99` on s1–s4.

**Attribution (H3).** As predicted, `agentic` (v7) is **bit-identical to `control_hparam_policy_v7`**. That control is the adopted policy G applied as a fixed rule, with no LLM, the same candidates and argmax select. The per-seed val is identical, at 0.9326 / 0.9390 / 0.9308 / 0.9362 / 0.9340. The whole gain belongs to the design-time screen plus the EMA/argmax machinery, not to the LLM's online decisions. **The LLM contributes nothing beyond adopting its anchors.** This is a fixed-hyperparameter result reached through an agent wrapper. It is not evidence that the agent can optimise.

| CIFAR-10 val (5 seeds) | mean | vs agentic v7 |
|---|---|---|
| **agentic (v7)** | **0.9345** | — |
| control_hparam_policy_v7 (fixed rule) | 0.9345 | identical |
| control_snapshot_select | 0.9314 | v7 +0.31 pp (p = 0.10) |
| v3 rows (archived) | 0.9316 | v7 +0.29 pp (p = 0.13) |
| on-disk v5 checkpoints (previously scored) | 0.9306 | v7 +0.39 pp, ≥ in 5 / 5 |
| muon (best static by val) | 0.9300 | v7 +0.45 pp (95% CI [0.20, 0.72], p = 0.03) |
| adamw | 0.9297 | v7 +0.48 pp (95% CI [0.20, 0.76], p = 0.02) |

**Job-side test (direction only; the scorer is authoritative).** v7 is higher than adamw in 5 / 5 seeds and higher than the archived v3 rows in 4 / 5 seeds. Its mean gain over adamw is smaller than the validation gain, though still positive.

### 0.5 Promotion guard (pre-registered, validation only)
The rule: promote if
- the mean val of v7's submitted checkpoints is ≥ 0.9330, **and**
- each v7 checkpoint's val is ≥ the val of the checkpoint **currently on disk** for that seed, in ≥ 4 of 5 seeds.

The on-disk val comes from the §0.1 integrity check.

Result:
- v7's mean is **0.93452**.
- The paired differences vs on-disk are +0.02 / +0.94 / +0.04 / +0.68 / +0.28 pp, so **5 / 5 seeds pass**.

**The guard PASSED.** The following were then done:
- the v7 checkpoints and decision logs were moved to the canonical `results/ckpt/cifar10_agentic_s{0..4}.pt` and `results/logs/cifar10_agentic_s{0..4}_decisions.jsonl`;
- `control_hparam_policy_v7` was added to `results/cifar10_runs.jsonl` and the manifest;
- the manifest was rebuilt, with all CIFAR `optimizer_steps` = 1080;
- the post integrity check reported 0 / 45 mismatches;
- `results/analysis.json` and the CIFAR figures were regenerated.

### 0.6 Caveats
- **Tuning-budget asymmetry.** The agent's anchors come from 288 dev-seed runs: 192 discovery plus 96 confirmation (the proposal estimated 264). Each static family got only 5–6 LR-grid runs on seed 0, and its WD and parameter groups were never tuned. The gain over "best static" is therefore largely a hyperparameter-tuning gain that a static AdamW with the same per-group setting would also get. Its fair static counterpart is exactly `control_hparam_policy_v7`.
- **Grid edge.** G is the largest wd in the grid, so the true optimum may be higher.
- **Run-to-run differences.** Re-running static AdamW seed 0 on this node gave val 0.9312, against 0.9324 in the stored row. That is ordinary hardware and run-to-run variation. The integrity check confirms that the stored static checkpoints themselves are intact.
- **GSM8K is untouched.**

## 0a. Previous update: Agent v3 (argmax-anchored select, free EMA candidates, stop hint) — previous iteration

This iteration re-ran **only** the `agentic` method: 5 CIFAR-10 seeds and 3 GSM8K seeds. Static baselines, their tuned LRs, checkpoints and generations, all `control_*` runs, data splits, architectures, schedules, step budgets (1080 / 448), the agent LLM (local Qwen2.5-7B-Instruct), the optimizer menu and the switch, rollback and stop gates are unchanged. The v2 agentic run rows, claims and decision logs were moved into `results/v1_agentic_archive.jsonl`, tagged `agent_version="v2"`. All numbers in this section are **validation** numbers: CIFAR uses 5k images carved from train, GSM8K uses 300 questions carved from train.

### 0.1 What changed (`src/agent.py`, `src/cifar_experiment.py`, `src/gsm8k_experiment.py`)

1. **Final `select` anchored on the validation argmax.**
   - The select prompt ranks the candidates by validation metric and shows each one's paired difference ± SE vs the top candidate, which is marked `DEFAULT`.
   - The old sentence "differences smaller than 2 SE are noise" was replaced by: *"Submit the DEFAULT (highest validation metric) unless another candidate is ≥ 2 paired SE better on the metric. Being 'within noise' is not a reason to prefer a lower-scoring candidate."*
   - A code gate, `select_gate`, enforces the rule. If the LLM picks a candidate that is not ≥ 2 paired SE better than the DEFAULT, the DEFAULT is applied. Ties go to the lower validation loss, using the existing `best_candidate` rule.
   - The `select` record logs `requested_select`, `selected` (the applied pick), `select_gate` (`applied` or `overridden`), `select_gate_reason` and `default_candidate`.
   - **Caveat.** The DEFAULT is the argmax, so no candidate can ever be ≥ 2 SE better than it. The gate therefore makes the submitted model *deterministically* the validation argmax. The LLM's final pick is advisory only, and v3 has no select-time "skill" of its own.
2. **Stop hint.** When some earlier snapshot is significantly better than the current weights (the rollback gate is open), the decision prompt adds: *"If you roll back and training again degrades the metric, prefer `stop` — unused budget is not penalized."* The gates and the step accounting are unchanged: every `opt.step()` counts.
3. **More candidates that cost no optimizer steps.**
   - **Shadow EMAs** of the weights are kept from step 0. They are zero-initialised and bias-corrected, and a rollback resets them, the same way it discards the uniform average.
     - CIFAR uses decays {0.99, 0.995, 0.998}.
     - GSM8K uses a single decay of 0.995, stored in fp32 on the GPU (about 2 GB).
   - At the end, each EMA is offered as a `select` candidate, plus the uniform tail average if the agent started one. On CIFAR, every EMA and average candidate has its BatchNorm statistics recomputed (forward passes only).
   - The decision prompt now says that `start_average` is free and creates an extra candidate.
4. **Scored artifacts are written from the submitted candidate.**
   - CIFAR: the selected weights, including BN buffers, go to `results/ckpt/cifar10_agentic_s{seed}.pt`. Keys and shapes were checked to be identical to the static checkpoints, and `src/cifar_predict.py` loads them unchanged on both CUDA and CPU (smoke job 2340900).
   - GSM8K: the test generations come from the selected candidate.

**Execution.** All jobs ran under Slurm with `--exclude=j004-ds,j002-ds`. Each job's bundle is in `dsi-slurm-artifacts/<JOB_ID>/`.

| Job | Purpose | Result |
|---|---|---|
| 2340900 | Smoke test: `smoketest_scripted` + `agentic`; gate, EMA bias-correction, BN-recalibration and checkpoint-key checks | Completed. All checks passed. The smoke artifacts were then deleted. |
| 2340901 | CIFAR, 5 agentic seeds | Completed |
| 2340902, 2340903 | GSM8K, 3 agentic seeds over 2 workers sharing the claims file | Completed |

### 0.2 Results (validation; mean ± std over seeds)

| | CIFAR-10 val acc (5 seeds) | GSM8K val EM, 300 q (3 seeds; control 2) |
|---|---|---|
| agentic **v3** | **0.9316 ± 0.0018** | **0.583 ± 0.000** (all seeds submitted the base model) |
| agentic v2 (archived) | 0.9302 ± 0.0015 | 0.517 ± 0.018 |
| best static by val | 0.9300 ± 0.0011 (muon); adamw 0.9297 ± 0.0017 | 0.540 ± 0.015 (adamw); muon 0.540 |
| `control_snapshot_select` (AdamW, fixed argmax rule, no LLM) | 0.9314 ± 0.0006 | 0.595 ± 0.017 |

- **CIFAR-10.**
  - v3 vs AdamW: +0.19 pp [−0.02, +0.38], Welch p = 0.12.
  - v3 vs muon (best static by val): +0.16 pp [−0.02, +0.32], p = 0.14.
  - v3 vs v2: +0.15 pp, p = 0.20.
  - The direction is positive but **not significant with 5 seeds**. The job-side test evaluation agrees in direction: agentic is slightly above AdamW, by a margin of about 0.1 pp. The scorer is authoritative. **CIFAR likely remains the bottleneck property.** The expected +0.3 pp was not reached.
- **GSM8K.**
  - v3 vs AdamW: +4.3 pp [+2.7, +5.3], p = 0.036. v3 vs v2: +6.7 pp, p = 0.023.
  - The job-side test evaluation agrees in direction: agentic is now far above every static method.
  - **This gain does not come from better optimization.** It comes from the agent declining to keep any fine-tuned weights and **submitting the step-0 base model** (Qwen2.5-0.5B-Instruct without SFT) in all 3 seeds. Within this budget, every SFT trajectory lowered greedy EM on held-out GSM8K questions relative to the base model, and the agent's contribution was to *not submit* them.
- **Selection bias caveat.** Agentic and the snapshot control choose among about 10–12 candidates by validation argmax. Their *validation* numbers are therefore optimistically biased compared with the single-candidate static runs (winner's curse). On CIFAR this bias is about the size of the measured gain. The held-out test score is the unbiased check.

### 0.3 Applied vs requested selections, stop, and EMA usage

| Task / seed | LLM requested | Applied | Gate | DEFAULT (val argmax) | Final-weights val | Base (step_0) val | EMA val | Uniform avg val |
|---|---|---|---|---|---|---|---|---|
| CIFAR s0 | step_1080 | step_1080 | applied | step_1080 | 0.9312 | – | 0.9310 / 0.9288 / 0.9218 | not started |
| CIFAR s1 | ema_0.99 | ema_0.99 | applied | ema_0.99 | 0.9308 | – | **0.9328** / 0.9314 / 0.9238 | 0.9178 (started step 135) |
| CIFAR s2 | ema_0.99 | ema_0.99 | applied | ema_0.99 | 0.9320 | – | **0.9336** / 0.9308 / 0.9240 | 0.9166 (started step 135) |
| CIFAR s3 | ema_0.99 | ema_0.99 | applied | ema_0.99 | 0.9284 | – | **0.9288** / 0.9286 / 0.9238 | 0.9162 (started step 135) |
| CIFAR s4 | ema_0.99 | ema_0.99 | applied | ema_0.99 | 0.9316 | – | **0.9318** / 0.9298 / 0.9256 | not started |
| GSM8K s0 | step_0 | step_0 | applied | step_0 | 0.4633 | **0.5833** | 0.5767 | not started |
| GSM8K s1 | step_0 | step_0 | applied | step_0 | 0.4733 | **0.5833** | 0.5733 | not started |
| GSM8K s2 | step_0 | step_0 | applied | step_0 | 0.4933 | **0.5833** | 0.5333 | not started |

(CIFAR EMA values are for decays 0.99 / 0.995 / 0.998.)

- **The code gate never had to override (0 of 8 runs).** Under the ranked, DEFAULT-anchored prompt, the 7B LLM itself requested the validation argmax every time. Under v2 it had done so in only 4 of 8 runs: CIFAR s2 picked `step_945`, and every GSM8K seed picked `step_384`. The fix that mattered in practice was the **prompt reframing**; the gate was an unused backstop.
- **Stop was still never used.** On GSM8K the stop hint was shown at 6 decision points per seed (18 in total). The agent instead rolled back to `step_0` at almost every decision point: 17 rollbacks over 3 seeds, plus 1 rollback request that was blocked. Each time it resumed training with another family (muon → sgd → adamw), and each time EM fell again. All 448 optimizer steps were spent, which is within the budget, and none of them changed the submitted model. On CIFAR the stop hint never fired, because no snapshot was ever significantly better than the current weights.
- **EMA candidates.**
  - On CIFAR, `ema_0.99` with recalibrated BN was the argmax in 4 of 5 seeds. Over all 5 seeds, the mean val of `ema_0.99` was 0.9316, against 0.9308 for the final weights: +0.08 pp, well within noise.
  - The longer EMAs were worse: 0.995 averaged 0.9299 and 0.998 averaged 0.9238. With a schedule that decays linearly to 0, the final weights are already well averaged.
  - The LLM took the "start_average is free" hint, but started the uniform average at step 135 in 3 seeds, which is far too early. That average was about 1.4 pp worse than the final weights and was never submitted. The argmax select made the mistake harmless.
  - On GSM8K, rollbacks reset the single EMA. It therefore covered only the last 64–128 steps, and it stayed below the base model.
- **Parse failures:** 0 of 45 CIFAR decisions and 0 of 24 GSM8K decisions.

### 0.4 Attribution (H3): agent v3 vs `control_snapshot_select`

- **CIFAR:** agentic v3 − control = +0.02 pp [−0.14, +0.16], p = 0.83. They are statistically identical. Both train AdamW ×1 for the full budget and submit the validation argmax. v3's only structural difference is its larger candidate set (the EMAs).
- **GSM8K:** agentic v3 − control = −1.2 pp on val. Both submit the **identical** base-model weights (`step_0`) in every seed. The gap is not a model difference. The base model was scored on different GPU types (an A100 for control s0, val 0.607; an H200 or A40 for the agent seeds and for control s1, val 0.583), and greedy-decoding numerics change a few answers.
- **Conclusion for H3.** v3 closes the gap to the no-LLM control. It no longer underperforms it, but it does not exceed it either. The LLM's training-time decisions add nothing measurable:
  - on CIFAR it keeps AdamW ×1, exactly like the control;
  - on GSM8K it churns through rollbacks and family switches that are all discarded.
- The gains over static methods come from the **checkpoint/candidate mechanism plus validation-argmax selection**. The LLM now executes that mechanism faithfully, but it is not its source. In particular, the GSM8K result says "SFT of Qwen2.5-0.5B-Instruct on GSM8K with this budget lowers greedy EM, so do not fine-tune". It is not evidence that an LLM can optimize training better.

## 0b. Previous update: Agent v2 (checkpoint-aware, noise-aware, state-preserving)

This iteration re-ran **only** the `agentic` runs, with a redesigned controller ("agent v2", §5.7), plus a new attribution control, `control_snapshot_select` (§5.8). Nothing else was re-run: static baselines, their tuned LRs, checkpoints and generations, data splits, architectures, budgets and the agent LLM (local Qwen2.5-7B-Instruct) are all unchanged. The original agent ("v1") is kept below as a prior variant: §1–§9 describe v1 unless marked "v2". The v1 run records and decision logs are archived in `results/v1_agentic_archive.jsonl`.

**Results (validation, mean ± std over seeds).**

| | CIFAR-10 val acc (5 seeds) | GSM8K val EM, 300 q (3 seeds; control 2) |
|---|---|---|
| agentic **v2** | **0.9302 ± 0.0015** | 0.517 ± 0.018 |
| agentic v1 (prior) | 0.9284 ± 0.0022 | 0.493 ± 0.047 |
| best static by val | 0.9300 ± 0.0011 (muon); adamw 0.9297 | 0.540 ± 0.015 (adamw); muon 0.540 |
| `control_snapshot_select` (AdamW + same snapshot/average/select, fixed rule, no LLM) | 0.9314 ± 0.0006 | **0.595 ± 0.017** |
| `control_random_switch` (unchanged) | 0.9226 ± 0.0124 | 0.493 ± 0.014 |

- **CIFAR-10.**
  - v2 removed v1's failure mode. All 5 seeds started with AdamW ×1, the family with the best tuning-table score, and kept it. There were 0 switches and 0 optimizer-state resets; v1 made 0.6 switches per run.
  - v2 vs best static on val: +0.01 pp [−0.13, +0.16], p = 0.89, a tie. v2 vs v1: +0.18 pp [−0.02, +0.38], p = 0.17.
  - The job-side test evaluation agrees in direction: v2 is now level with the best static method (AdamW), not below it. The scorer is authoritative.
  - The LLM never used `start_average`. The fixed-rule control did, and submitted the BN-recalibrated average in 2 of 5 seeds.
- **GSM8K.**
  - v2 is better than v1 (+2.3 pp on val) and no longer hops between families early: 0.33 switches per run, against 2.3 for v1.
  - It is still below the best static method: −2.3 pp [−4.3, −0.3], p = 0.15. The job-side test evaluation agrees: agentic is still below the best static method.
  - The new mechanism works. In all 3 seeds the agent saw "training is significantly hurting vs the base model" and **rolled back to the step-0 base model** at step 128. But it then resumed training, which hurt EM again. It never used `stop`, although stop was allowed at 3–6 of its decision points per run.
  - At the final `select` it submitted `step_384` in all 3 seeds. It did not pick the base snapshot (val EM 0.583), and in 2 seeds not even the better final weights.
- **Attribution (H3).** `control_snapshot_select` applies the *same* mechanism with a trivial "pick the best validation candidate" rule and no LLM.
  - On GSM8K it submits the base snapshot (`step_0`) in both seeds: val EM 0.595, +7.8 pp over agent v2 (p = 0.025) and +5.5 pp over the best static method. The job-side test evaluation agrees in direction: it is far above all static methods.
  - On CIFAR it is a hair above everything else (0.9314; vs agent v2 −0.13 pp, p = 0.12).
  - **So the value is in the checkpoint/selection mechanism, and the 7B LLM's reasoning failed to exploit it.** That reasoning added nothing over a one-line rule, and on GSM8K it was clearly worse.

**Verdict, unchanged in substance.** The agent does not beat the best static optimizer by "doing much better".
- On CIFAR, v2 now *matches* the best static optimizer, closing v1's gap.
- On GSM8K, a checkpoint-aware controller *can* beat every static SFT optimizer, because the strongest action available is "don't fine-tune". The non-LLM rule found this; the LLM agent did not.

## 1. Executive Summary (v1, prior variant)

**Question.** We gave an LLM agent a compact summary of the training state at regular checkpoints:
- the loss trend, gradient norms and update/parameter ratios;
- validation loss and accuracy;
- its own decision history.

At each checkpoint the agent could keep the optimizer, change the learning rate, or switch optimizer family (SGD, AdamW, Lion, Muon). Does this beat the best *tuned* static optimizer at an equal optimizer-step budget?

**Answer: no, not in our setting.**

- **CIFAR-10** (5 seeds). The agent was statistically tied with, and nominally slightly below, the best static optimizers.
  - Validation accuracy: agentic 0.9284 ± 0.0022, Muon 0.9300 ± 0.0011, AdamW 0.9297 ± 0.0017.
  - Agentic − Muon = −0.17 pp, 95% bootstrap CI [−0.36, +0.02], p = 0.17.
  - The agent did clearly beat poorly suited static choices (SGD, Lion: +3.9 pp) and the hand-written SWATS-style AdamW→SGD switch (+1.4 pp).
- **GSM8K supervised fine-tuning (SFT) of Qwen2.5-0.5B-Instruct** (3 seeds). The agent was *worse* than every tuned static optimizer.
  - Validation exact match: agentic 0.493 ± 0.047, AdamW and Muon 0.540.
  - Agentic − best static = −4.7 pp, CI [−8.4, +0.6], p = 0.22.
  - Its decisions were indistinguishable from a random-switching control (0.493 vs 0.493).
- **Test set.** The job-side test evaluations agree in direction: on both tasks the agentic mean is below the best static method.

**Practical implication.** When the static optimizers are properly tuned, an LLM controller (here a local 7B model) acting on checkpoint summaries mostly helps by *picking a good optimizer at the start*. Mid-run switching, especially early exploratory switching, costs performance, because every switch discards optimizer state and part of the fixed budget.

The hypothesis "we can do much better than Adam or a static optimizer" is **not supported**. The weaker claim "an agent can match the best static optimizer without knowing in advance which it is" is partially supported on CIFAR-10, but not on GSM8K.

## 2. Research Question & Motivation

**Hypothesis (from the user).** If an agent is given information on training dynamics or checkpoints and chooses (and may change) the optimizer according to the state of training, it should do much better than Adam or any other static optimizer. This should hold from simple image classification through to post-training.

**Why it matters.** No optimizer dominates across tasks (Fantastic Optimizers; AlgoPerf), and SWATS shows that switching optimizer family mid-run can help. If an LLM can read the dynamics and switch at the right moment, it would replace optimizer and LR tuning with "babysitting".

**Gap.** Prior agentic-training work only changes the learning rate, or recovers from deliberately broken recipes, and it does not compare against tuned static baselines:
- Interactive Training (2510.02297, 2607.18314);
- AI Training Manager;
- LLMZero (2606.18388), which uses tree search over hyperparameters with large extra compute.

We test **switching of optimizer family** against **equally tuned** static optimizers at an **identical optimizer-step budget**, on a vision task and an LLM post-training task. We also include controls that separate "the agent's reasoning" from "the flexibility to switch".

Sub-hypotheses:
- **H1:** agentic > best static on CIFAR-10.
- **H2:** agentic > best static on GSM8K SFT.
- **H3:** agentic > `control_random_switch`, i.e. any gain comes from reasoning rather than from switching itself.

## 3. Literature Review Summary

See `literature_review.md` (22 papers in `papers/`). The points most relevant here:

- **Fantastic Optimizers (2509.02046) and AlgoPerf.** Gains of new optimizers often vanish when baselines are tuned equally and compared at the end of the budget. We therefore tuned every family's LR.
- **SWATS (1712.07628).** An Adam→SGD switch can help, but its timing matters. We use a fixed AdamW→SGD switch as a control.
- **Muon / Moonlight (2502.16982).** Muon is strong for hidden 2-D weights. Moonlight warns about the optimizer mismatch when fine-tuning a model that was pretrained with AdamW, which is relevant to GSM8K.
- **Interactive Training, LLMZero, MLRC-Bench.** LLM agents can manage training, but rarely beat strong, tuned baselines.

## 4. Data Construction

| Task | Source | Train used | Validation (carved from train) | Test (scored by the scorer only) |
|---|---|---|---|---|
| CIFAR-10 | `datasets/cifar10` | 45,000 | 5,000 (fixed-seed split) | official 10k test |
| GSM8K | `datasets/gsm8k` (main) | 7,173 | 300 (fixed-seed split) | official 1,319 test |

**CIFAR-10 preprocessing.**
- Per-channel mean/std normalization, random flip and 2-px translate augmentation, label smoothing 0.2.
- Evaluation uses flip test-time augmentation (TTA), inside `src/cifar_predict.py`.
- Classes are balanced, so accuracy is the appropriate metric.

**GSM8K preprocessing.**
- Training targets are the GSM8K train rationales with the `<<…>>` calculator annotations stripped, ending in `#### <answer>`.
- The prompt uses the Qwen chat template, and the loss is computed only on answer tokens.
- Example target: "Natalia sold 48/2 = 24 clips in May. Natalia sold 48+24 = 72 clips altogether in April and May. #### 72".

**Hygiene.**
- All tuning, agent observations and model selection use only the train-carved validation sets.
- The test splits were never used for any decision.

## 5. Methodology

### 5.1 Tasks and fixed training protocol

| | CIFAR-10 | GSM8K SFT |
|---|---|---|
| Model | airbench CifarNet (`src/cifar_model.py`) | Qwen2.5-0.5B-Instruct, full fine-tune (494M parameters) |
| Budget | 1,080 optimizer steps (12 epochs), batch size 500 | 448 optimizer steps (about 1 epoch), batch size 16 |
| Schedule | 5% linear warmup, then linear decay to 0 | 20-step warmup, then linear decay to 10% |
| Precision | bf16 autocast, fp32 weights, no `torch.compile` | bf16 autocast, fp32 master weights, gradient clip 1.0 |
| Seeds | 5 (0–4) | 3 (0–2); 2 for the random control |
| Agent decision points | 8 (every 135 steps, including step 0) | 7 (every 64 steps, including step 0) |

### 5.2 Optimizer families (`src/optim_lib.py`)

| Family | Settings |
|---|---|
| SGD | Nesterov momentum 0.9 |
| AdamW | β = (0.9, 0.99) |
| Lion | β = (0.9, 0.99) |
| Muon | Nesterov momentum 0.95, 5 Newton–Schulz steps, Moonlight RMS-matching scale 0.2·√max(m,n), applied to hidden ≥2-D weights. All other parameters use an auxiliary AdamW at the same LR. |

### 5.3 Static baselines and tuning

- Each family's peak LR was tuned with a log-spaced grid on validation, using seed 0 and the full schedule:
  - CIFAR-10: 5–6 points per family (`results/cifar10_tuning.jsonl`, `figures/cifar10_tuning.png`).
  - GSM8K: 4–5 points per family (`results/gsm8k_tuning.jsonl`).
- Tuned LRs:

  | Task | SGD | AdamW | Lion | Muon |
  |---|---|---|---|---|
  | CIFAR-10 | 0.05 | 0.008 | 8e-4 | 0.016 |
  | GSM8K | 0.01 | 1e-6 | 3e-7 | 3e-6 |

- The final static runs use the tuned LR for the whole run (method names `sgd`, `adamw`, `lion`, `muon`).

### 5.4 Agentic controller (`src/agent.py`)

- **Agent model.** Qwen2.5-7B-Instruct, run locally inside the Slurm job with greedy decoding. No external LLM API key was available (`OPENROUTER_KEY` and the others were unset).
- **Observation at each decision point:**
  - task description, step and schedule factor;
  - train-loss trend over the last window;
  - gradient norm and update/parameter ratio;
  - validation loss and accuracy (CIFAR) or validation loss plus exact match on 100 questions (GSM8K);
  - the full static-tuning table (each family's validation score at its tuned LR);
  - the agent's own decision history.
- **Action.** A JSON object `{"action": "keep" | "set_lr" | "switch", "optimizer": …, "lr_mult": 0.25 | 0.5 | 1 | 2 | 4, "reason": …}`.
- **Learning rate in effect:** `tuned_lr[family] × lr_mult × global_schedule(step)`.
- **Switching.** A switch re-initializes optimizer state and applies a 20-step re-warmup.
- **Parsing.** Unparseable output would default to `keep`. There were 0 parse failures in 61 decisions.
- **Budget.** The agent trains a single trajectory with no branching or probing, so `optimizer_steps` is identical to the static runs (1,080 / 448). Validation forward passes are not optimizer steps.
- **Shared tuning.** The agent reuses the same LR tuning the static baselines received, as its `lr_mult = 1` anchors.

### 5.4b Agent v2 is described in §5.7

### 5.5 Controls

- `control_random_switch`: the same menu and decision points as the agent, with uniformly random actions.
- `control_adamw_to_sgd` (CIFAR only): a fixed SWATS-style switch from AdamW to SGD at the halfway point.

### 5.7 Agent v2 (this iteration; `src/agent.py`: `run_v2`, `LLMControllerV2`)

The same LLM, decision points (8 on CIFAR, every 135 steps; 7 on GSM8K, every 64 steps), action menu for optimizer and LR, tuned LRs and schedule as v1. The changes are below.

1. **In-memory snapshots and final selection.**
   - At every decision point the full weights are copied to CPU memory, including BN buffers on CIFAR. On GSM8K this includes the **step-0 base model**. Nothing is written to disk.
   - New actions:
     - `rollback(target)`: restore a snapshot and continue with a fresh optimizer. Steps already spent stay counted.
     - `stop`: end training; `optimizer_steps` = steps actually taken.
   - After training, a final **`select`** decision picks the submitted model among all snapshots, the final weights (named `step_<N>`) and the running average. The choice uses only train-carved validation and comes with a reason.
   - Every one of these is logged with `step`, `optimizer` and `action`. The log also records the requested vs applied action, the gates, the snapshot table, the prompt and the response.
2. **Agent-triggered tail averaging (`start_average`).**
   - A uniform running average of the weights from that step onwards; it uses no optimizer steps.
   - On CIFAR, the averaged weights get their BatchNorm statistics recomputed: running stats are reset and recomputed by an exact cumulative average over one epoch of augmented train batches, using forward passes only.
   - A rollback discards an active average.
3. **Switch discipline and state preservation** (`optim_lib.transfer_state`, enforced by the training loop, not the LLM).
   - A family switch needs **≥2 decision intervals** on the current family, **and** evidence > 2 SE. The evidence is either:
     - a tuning-table gap in favour of the target family larger than 2·√(SE₁²+SE₂²); or
     - a validation drop since the previous decision point larger than 2 paired SE.
   - `rollback` needs the target snapshot to beat the current weights by > 2 paired SE. `stop` needs some earlier snapshot to do so ("training is demonstrably hurting").
   - Blocked requests become `keep` and are logged.
   - On a switch, AdamW first and second moments (and step count) are copied exactly for parameters that AdamW manages on both sides, e.g. Muon's auxiliary AdamW group ↔ full AdamW. Momentum buffers are carried into Muon, SGD or Lion where shapes match, rescaled between EMA form and sum form.
   - AdamW-target parameters without an old second moment start fresh.
   - Re-warmup after a switch or rollback is **5 steps**; v1 used 20 on CIFAR and 10 on GSM8K.
4. **Noise-aware observations.**
   - GSM8K: exact match on **all 300** validation questions at every decision point (v1 used 100), shown as mean ± SE. The step-0 base model is shown as a reference, labelled "Is training helping?", with the paired difference and a verdict.
   - CIFAR: validation accuracy ± SE and loss ± SE on the full 5k split.
   - The tuning table is shown as value ± SE, with a note on what difference is noise. Paired SEs, from per-example correctness, are used for all comparisons between weights evaluated on the same validation set.
5. **Budget invariants (checked in the logs).**
   - `optimizer_steps` counts every `opt.step()`, including steps before a rollback. It is ≤ 1080 (CIFAR) and ≤ 448 (GSM8K) for every v2 run. In this run every v2 run used the full budget, because the agent never chose `stop`.
   - Validation forward passes, generation and BN recalibration are not optimizer steps.
   - The test split is never touched for any decision.

**Implementation notes (honest disclosure).**
- **A prompt-wording regression, fixed before the full runs.** The first smoke test showed that the v2 menu had dropped v1's explanation that lr_mult 1.0 is the validated optimum (the smoke agent "explored" ×4). We restored v1's sentence and added "there is no separate exploration budget".
- **A candidate-naming bug, fixed and re-run.** In the first full CIFAR run the end-of-training candidate was named `final`, while all others were `step_N`. In 2 seeds the LLM wrote "final" in its reasoning but `step_945` in its JSON, and in 1 seed it wrote `step_1080`, which was rejected as invalid.
  - We renamed the candidate `step_<N>` (with `final` accepted as an alias) and re-ran the 5 CIFAR agentic seeds once.
  - The pre-fix rows are archived as `agent_version="v2_prefix"`: val 0.9312/0.9296/0.9320/0.9254/0.9316, mean 0.9300.
  - No further reruns were made. The GSM8K runs used only the fixed code.
- **Base-model EM varies by node.** The step-0 base-model val EM differs slightly by GPU node: 0.583 on most nodes, 0.607 for `control_snapshot_select` seed 0. Greedy batched bf16 generation is not bit-identical across GPU types.

### 5.8 New control: `control_snapshot_select`

- AdamW at its tuned LR for the whole run: the static recipe, same seeds and budget.
- Plus the **same** snapshot / average / select mechanism as agent v2, driven by a fixed rule with no LLM:
  - start the running average at the first decision point at or after 2/3 of the budget (CIFAR step 810, GSM8K step 320);
  - never roll back or stop;
  - submit the candidate with the best validation metric, with ties broken by lower validation loss.
- It is not static, so it carries the `control_` prefix.
- Comparing agentic v2 with this control separates the contribution of the LLM's reasoning from that of the checkpoint mechanism.

### 5.6 Statistics

- Mean ± std over seeds.
- Welch t-test, a 10k-resample bootstrap 95% CI of the mean difference, and Cohen's d (`src/analyze.py`, output in `results/analysis.json`).
- α = 0.05, with no correction applied. All key comparisons are non-significant anyway.
- The "best static" method is picked by mean validation score, which is generous to the static side.

**Compute.**
- One NVIDIA A100 80GB per job.
- CIFAR: about 2 min per run, about 1.2 h for all 35 runs plus tuning.
- GSM8K: about 3–8 min of training plus about 2.5 min of test generation per run; three parallel worker jobs of about 1 h each.
- Software: Python 3.12.3, torch 2.15.0+cu132, transformers 5.24.1.

## 6. Results

### 6.1 CIFAR-10: final validation accuracy (5k held out from train; 5 seeds)

| Method | Val acc (mean ± std) | Val loss | Agentic − method (95% CI) | p (Welch) |
|---|---|---|---|---|
| **agentic** | 0.9284 ± 0.0022 | 0.416 | – | – |
| muon (best static) | 0.9300 ± 0.0011 | 0.409 | −0.17 pp [−0.36, +0.02] | 0.17 |
| adamw | 0.9297 ± 0.0017 | 0.400 | −0.14 pp [−0.36, +0.07] | 0.30 |
| lion | 0.8896 ± 0.0064 | 0.499 | +3.88 pp [3.32, 4.36] | <1e-4 |
| sgd | 0.8888 ± 0.0015 | 0.533 | +3.96 pp [3.76, 4.16] | <1e-8 |
| control_random_switch | 0.9226 ± 0.0124 | 0.425 | +0.57 pp [−0.36, +1.60] | 0.36 |
| control_adamw_to_sgd | 0.9139 ± 0.0015 | 0.438 | +1.44 pp [1.24, 1.64] | <1e-5 |

**Test set (job-side, direction only).** The ranking is AdamW > Muon > agentic > random switch > AdamW→SGD > Lion > SGD. Agentic does not beat the best static method. The authoritative numbers come from the scorer.

Figures: `figures/cifar10_final_val_acc.png`, `figures/cifar10_val_curves.png`, `figures/cifar10_agent_traces.png`, `figures/cifar10_tuning.png`.

![CIFAR curves](figures/cifar10_val_curves.png)

**What the agent did.**
- It always started with Muon, the best family in the tuning table.
- In 3 of 5 seeds it switched Muon→AdamW at step 135. Its reasons cited AdamW's slightly higher *tuned* score.
- In 2 of 5 seeds it kept Muon, once with LR ×2 for the rest of the run and once with ×2 for one interval before returning to ×1.
- After step 270 it chose `keep` every time (`results/logs/cifar10_agentic_s*_decisions.jsonl`).
- Overall: 0.6 switches and 0.6 LR changes per run, against 2.6 random switches per run for the random control.

### 6.2 GSM8K SFT: final validation exact match (300 held-out train questions, greedy; 3 seeds)

| Method | Val EM (mean ± std) | Val token loss | Agentic − method (95% CI) | p (Welch) |
|---|---|---|---|---|
| **agentic** | 0.493 ± 0.047 | 0.559 | – | – |
| adamw (best static) | 0.540 ± 0.015 | 0.543 | −4.7 pp [−8.4, +0.6] | 0.22 |
| muon | 0.540 ± 0.022 | 0.533 | −4.7 pp [−9.0, +0.1] | 0.22 |
| lion | 0.528 ± 0.005 | 0.542 | −3.4 pp [−6.8, +1.8] | 0.33 |
| sgd | 0.510 ± 0.033 | 0.547 | −1.7 pp [−6.8, +3.7] | 0.64 |
| control_random_switch (n=2) | 0.493 ± 0.014 | 0.547 | +0.0 pp [−3.9, +5.3] | 1.00 |
| *untuned base model, no SFT (reference)* | *0.583* | *0.824* | | |

**Test set (job-side, direction only).** On test, agentic has the *lowest* mean of all methods. The best static method on test is Lion, and AdamW and Muon are close behind. This agrees with validation.

Figures: `figures/gsm8k_final_val_em.png`, `figures/gsm8k_val_loss_curves.png`, `figures/gsm8k_agent_traces.png`, `figures/gsm8k_tuning.png`.

![GSM8K traces](figures/gsm8k_agent_traces.png)

**What the agent did.** It explored much more than on CIFAR: 2.3 switches per run, against 2.5 for the random control.
- **Seed 0:** Muon ×2 → AdamW → AdamW ×0.5. This was the best agentic seed, roughly at the static level.
- **Seed 1:** SGD → Muon → SGD ×0.25 → Muon.
- **Seed 2:** SGD → AdamW → Muon → Lion → Lion ×2.

The reasons it gave were generic ("explore different optimizer dynamics", "switch to more stable optimizer"). Seeds 1 and 2 spent the first 128–192 of 448 steps hopping between families, each hop resetting optimizer state. They ended with the highest validation loss of any method (0.568, against 0.533–0.547 for the static methods).

### 6.3 Agent v2 results (this iteration)

**CIFAR-10** (`results/cifar10_runs.jsonl`, `results/logs/cifar10_agentic_s*_decisions.jsonl`)

| Method | Val acc | Agentic v2 − method (95% CI) | p |
|---|---|---|---|
| **agentic v2** | 0.9302 ± 0.0015 | – | – |
| muon (best static by val) | 0.9300 ± 0.0011 | +0.01 pp [−0.13, +0.16] | 0.89 |
| adamw | 0.9297 ± 0.0017 | +0.04 pp [−0.14, +0.21] | 0.67 |
| control_snapshot_select | 0.9314 ± 0.0006 | −0.13 pp [−0.25, −0.01] | 0.12 |
| agentic v1 (prior variant) | 0.9284 ± 0.0022 | +0.18 pp [−0.02, +0.38] | 0.17 |

- Job-side test (direction only): agentic v2 ≈ adamw ≈ control_snapshot_select > muon. v2 is no longer below the best static method.
- **What the agent did:**
  - 5/5 seeds: `init adamw ×1`, then `keep` at all 7 later decision points.
  - No switch, LR change, rollback, stop or `start_average`; 0 blocked requests; 0 parse failures.
  - Select: the final weights (`step_1080`) in 4 seeds. In seed 2 it picked `step_945`: val 0.9288 vs 0.9320 for the final weights, 1.6 paired SE lower. Its justification ("slight improvement in accuracy and loss") was factually wrong.
- **Control:** it submitted the final weights in 3 seeds and the BN-recalibrated tail average in 2 seeds (s1, s3). The average was within about ±0.2 pp of the final weights in every seed.

**GSM8K** (`results/gsm8k_runs.jsonl`, `results/logs/gsm8k_agentic_s*_decisions.jsonl`)

| Method | Val EM (300 q) | Agentic v2 − method (95% CI) | p |
|---|---|---|---|
| **agentic v2** | 0.517 ± 0.018 | – | – |
| adamw (best static by val) | 0.540 ± 0.015 | −2.3 pp [−4.3, −0.3] | 0.15 |
| muon | 0.540 ± 0.022 | −2.3 pp [−4.9, 0.0] | 0.23 |
| control_snapshot_select (n=2) | 0.595 ± 0.017 | −7.8 pp [−10.1, −5.6] | 0.025 |
| control_random_switch (n=2) | 0.493 ± 0.014 | +2.3 pp [+0.2, +4.4] | 0.21 |
| agentic v1 (prior variant) | 0.493 ± 0.047 | +2.3 pp [−2.8, +6.3] | 0.49 |

- Job-side test (direction only):
  - control_snapshot_select, which submits the base model, is far above every static method.
  - The static methods are clustered.
  - Agentic v2 is still below the best static method, at about the level of v1 and the random control.
- **What the agent did (3 seeds):**
  - Init: Muon ×1 in all 3 seeds. Muon has the highest tuning-table EM, 0.563 ± 0.029.
  - Step 64: EM dropped from 0.583 (base) to about 0.46. In all seeds the agent asked to roll back, but it named the *current* snapshot (`step_64`), so the request was blocked.
  - Step 128: in all 3 seeds it rolled back to `step_0` (base), with the reason "current model is significantly worse than the base model".
  - It then kept training from the base model. EM fell again, to 0.46–0.47 at step 192.
    - Seed 0 rolled back to `step_128`.
    - Seed 2 switched to SGD (allowed because of the significant drop). EM collapsed to 0.30, and it later rolled back to `step_128`.
  - It never chose `stop`, although `stop` was allowed at 3–6 decision points per run, and it never chose `start_average`.
  - Select: `step_384` in all 3 seeds. Its val EM was 0.530 / 0.523 / 0.497, against base 0.583, and against final weights of 0.527 / 0.547 / 0.540. The reasons claimed `step_384` had "the highest val EM" or treated the base-model gap (1.7–2.7 paired SE) as noise.
- **Control:** both seeds submitted `step_0`, the base model: val 0.607 / 0.583. None of the 8 fine-tuned candidates per seed came within 2 SE of it.

### 6.4 How often each v2 action was used

| Action (totals over runs) | CIFAR agentic v2 (5 runs) | GSM8K agentic v2 (3 runs) | control_snapshot_select (CIFAR 5 / GSM8K 2) |
|---|---|---|---|
| init | 5 | 3 | 5 / 2 |
| keep | 35 | 12 | 30 / 10 |
| set_lr | 0 | 0 | 0 / 0 |
| switch | 0 | 1 (SGD, seed 2) | 0 / 0 |
| rollback | 0 | 5 (3× to step_0, 2× to step_128) | 0 / 0 |
| stop | 0 | 0 | 0 / 0 |
| start_average | 0 | 0 | 5 / 2 |
| select | 5 (final ×4, step_945 ×1) | 3 (step_384 ×3) | CIFAR final ×3, average ×2; GSM8K step_0 ×2 |
| requests blocked by gates | 0 | 6 (5 rollback requests to a snapshot not significantly better, 3 of which named the current snapshot; 1 switch inside the dwell window) | – |
| optimizer_steps per run | 1080 | 448 | 1080 / 448 |

Figures: `figures/cifar10_agent_traces.png` and `figures/gsm8k_agent_traces.png` show v2 traces, with rollback, stop and average markers and the submitted snapshot. `figures/*_final_val_*.png` include the new control.

![GSM8K v2 traces](figures/gsm8k_agent_traces.png)

## 7. Analysis & Discussion

**Agent v2 (this iteration).**

1. **Switch discipline fixed the CIFAR gap.** v1 lost about 0.2 pp on val by switching Muon→AdamW at step 135 and resetting optimizer state.
   - v2 chose the top family of the noise-annotated tuning table, AdamW, and the gates plus the "no exploration budget" framing kept it there. It is now level with the best static method.
   - This is a "do no harm" result, not a gain. On CIFAR the best thing a controller can do is pick a good family and leave it alone.
2. **GSM8K: the agent observed the right signal but could not act on it consistently.**
   - The "is training helping?" line worked as intended. The agent correctly concluded at step 128 that SFT was hurting and rolled back to the base model.
   - It then repeated the same harmful training, never stopped, and at the end submitted a fine-tuned snapshot, not the base model. In 2 of 3 seeds that snapshot was also worse than the final weights.
   - The 7B model's failures were mostly *execution* errors, not strategy errors:
     - targeting the current snapshot for a rollback;
     - claiming a candidate had "the highest val EM" when it did not;
     - always choosing the same candidate position (`step_384`).
3. **H3: the mechanism matters, the reasoning does not (yet).**
   - The trivial argmax-on-validation rule (`control_snapshot_select`) beats agent v2 by 7.8 pp val EM on GSM8K (p = 0.025, n = 3 vs 2) and nominally on CIFAR (0.13 pp).
   - So the extra *capability* in v2 (snapshots, base-model reference, selection) is where all the upside is. The LLM's reasoning, in this setup and at 7B scale, subtracts value relative to a rule.
   - This is the clearest answer to H3 in this study.
4. **Honest caveats on the control's GSM8K gain.**
   - Its submitted model is the untouched base model. The gain is "declining to fine-tune", not better optimization.
   - Selection among 9 candidates on 300 questions has a small optimistic bias on val. The job-side test evaluation, which used no decisions, agrees in direction, so the effect is not a selection artifact.
   - It does show that for this post-training task the "optimizer question" is dominated by the "should we train at all / which checkpoint" question.

**v1 (prior variant) analysis follows.**

**H1 (CIFAR-10): not supported.** The agent reached the accuracy of the best static optimizer to within noise, but not above it.
- It succeeded because its first decision used the tuning table: "start with the best-tuned family".
- Its one substantive mid-run action, Muon→AdamW at step 135, swapped between two families that are equally good at the end of the budget. It paid a small optimizer-state reset cost and had no upside.
- Compared with what a practitioner would plausibly pick without tuning (SGD or Lion with a tuned LR here), the agent is far better. Compared with the best tuned choice it adds nothing.
- The informative comparison for "agentic optimization" is against the best tuned static method, and there the effect is zero to slightly negative (Cohen's d ≈ −1.0, n = 5, p = 0.17).

**H2 (GSM8K SFT): not supported, and the effect is in the opposite direction.** Two reasons explain why post-training is harder for the agent.
1. **Short horizon, high cost per switch.** With 448 steps, a switch at step 64 or 128 throws away momentum and second-moment state and restarts warmup. Static runs never pay this. The validation-loss curves show the agent's runs falling behind right after each early switch and never recovering.
2. **Little signal to act on.** Differences between families at their tuned LRs are small (validation EM 0.53–0.56 at seed 0). The 100-question exact-match estimate the agent sees has a standard error of about ±5 pp, larger than the differences the agent tries to exploit. The agent therefore reacted to noise ("significant drop in validation accuracy; switch").

**H3 (reasoning vs flexibility): weak evidence at most.**
- **CIFAR.** The agent is nominally better than random switching (+0.57 pp, not significant). Random switching has high variance (±1.2 pp), so the agent mostly "wins" by switching less.
- **GSM8K.** The agent and the random control are identical (0.493 vs 0.493).
- In this setup the agent's reasoning adds no measurable value over random switching, beyond the benefit of an informed initial choice and a conservative "keep" bias.

**Surprise: SFT itself hurt validation EM.** The untuned Qwen2.5-0.5B-Instruct base model scores 0.583 validation EM, above every fine-tuned model (≤0.563 even for the best tuning run). The GSM8K training rationales are terser than the instruct model's native chain of thought, so one epoch of SFT trades reasoning quality for format.
- Static LR tuning reflects this: the tuned LRs are very small (AdamW 1e-6), meaning the best static recipes "change the model as little as possible".
- The agent's exploratory, high-LR choices (for example Lion ×2, Muon ×2) moved the model *further* from the good initialization.
- An agent allowed to choose "stop / do not train" or "minimal LR" would have done better than all methods. This suggests the actionable state information in post-training is "is training helping at all?", not "which optimizer?".

**Comparison to the literature.** The results agree with Fantastic Optimizers and AlgoPerf: once baselines are tuned, the remaining headroom from changing optimizers is tiny. They also agree with MLRC-Bench: LLM agents rarely beat tuned baselines. SWATS-style fixed switching (AdamW→SGD) was clearly harmful on CIFAR here, because SGD is a much weaker family for this short-budget recipe. The agent sensibly never chose that switch.

**Error analysis.**
- **Failure mode 1: exploration under a fixed budget.** The agent treated decisions as an exploration problem ("try SGD to see if it can outperform AdamW") within a single trajectory that has no undo.
- **Failure mode 2: over-reacting to noisy validation estimates.**
- **Failure mode 3: switching between equivalent families**, paying state-reset costs for no gain.
- **What it did well.** It used the tuning table for the initial choice, it never chose catastrophic LRs (no divergence), and it produced 100% valid JSON.

## 8. Limitations

**Agent v2 specific.**
- **Prompt-engineered gates.** The gate thresholds (2 SE, 2-interval dwell) and the select prompt wording were chosen a priori, not tuned.
  - The select prompt says "differences smaller than 2 SE are noise". On GSM8K the LLM used this to dismiss a 1.7–2.7 SE advantage of the base model. A prompt telling it to take the highest point estimate might do better.
  - We did not test this to avoid iterating on outcomes; it is a follow-up.
- **One re-run.** One re-run of the 5 CIFAR agentic seeds was made after fixing a candidate-naming bug (§5.7). The pre-fix results are archived and their val mean (0.9300) is essentially identical.
- **Small n for the control.** `control_snapshot_select` has 2 GSM8K seeds.

**v1 and shared limitations.**

- **Agent strength.** The agent was a local 7B open model because no frontier-model API key was available. A stronger model might explore less and reason better about noise. This is the main threat to external validity of the negative result.
- **Prompt and action-space design.** We tested one observation format, one action menu and fixed decision frequencies. We did not run the planned ablation of what the agent observes, nor variants with a "no switch before step X" rule or "branch and compare" (which would require budget accounting for probes). Different designs could change the outcome.
- **Scale and budget.**
  - Short budgets (12 CIFAR epochs, 1 GSM8K epoch) penalize the restart cost of switching. Longer runs might leave more room for mid-run adaptation.
  - A 0.5B model and a single post-training task (SFT only, no RL) limit generality.
- **Statistical power.** 5 seeds on CIFAR and 3 on GSM8K (2 for the GSM8K random control) give wide CIs. The GSM8K CIs include zero on both sides of most comparisons, so we can say the agent did not *beat* static optimizers, but not that it is reliably worse.
- **Tuning on seed 0 only**, with a coarse grid. The tuned LR could be slightly off for other seeds; this applies to all methods equally.
- **Accounting choice.** LR tuning is a shared preprocessing cost and is not counted in any run's `optimizer_steps`. The agent consumes the tuning results.
- **Infrastructure.** The workspace was close to its inode quota throughout. This limited checkpointing and is why we kept one artifact per run. Three unused cloned repos were moved to `/home/chenhao/neurico_archive` (see `code/README.md`).

## 9. Conclusions & Next Steps

**Agent v2 update.** Making the controller checkpoint-aware, noise-aware and state-preserving has two effects.
1. It closes the CIFAR gap: agentic now ties the best static optimizer on val and is level with it on the job-side test.
2. It halves the GSM8K gap on val, but agentic is still below static.

The attribution control shows the decisive point. On GSM8K, a non-LLM rule using the same snapshot/select mechanism beats every static optimizer by submitting the base model, while the LLM agent, given the same information, does not.

Next steps:
- a stronger agent LLM;
- a select prompt that asks for the best point estimate;
- letting the agent's `select` default to the argmax with a mandatory justification for overriding it.

**v1 conclusions (prior variant).**

**Answer.** In a fair, budget-matched benchmark against tuned static optimizers, an LLM agent (Qwen2.5-7B-Instruct) that reads training dynamics and checkpoint evaluations, and may switch optimizer family or LR, did **not** do better than the best static optimizer.
- On CIFAR-10 it matched the best static optimizer to within noise, nominally slightly below.
- On GSM8K SFT it was worse, and no better than random switching.

Its value came almost entirely from the *initial* informed choice. Mid-run switching mostly cost performance.

**Recommended follow-ups.**
1. Repeat with a frontier model as the agent (via OpenRouter, once a key is available), keeping the protocol identical.
2. Change the action space:
   - add "stop/hold" and "LR-only" modes;
   - add a minimum-dwell constraint before switches;
   - carry optimizer state across switches where compatible (for example, transfer momentum).
3. Use better state signals for post-training: larger validation exact-match samples with confidence intervals in the prompt, and the base model's score as a reference so the agent can tell whether training is helping at all.
4. Run longer horizons and settings with known phase changes (for example, a curriculum or distribution shift, RL post-training such as GRPO), where a static optimizer is plausibly sub-optimal.
5. Ablate the observations: tuning table only vs dynamics only, to quantify how much of the agent's competence is simply "pick the best-tuned family".

## 10. References

- Keskar and Socher, 2017. SWATS: Improving generalization performance by switching from Adam to SGD (1712.07628).
- Jordan et al., 2024. Muon; Liu et al., 2025. Muon is Scalable for LLM Training (Moonlight, 2502.16982).
- Chen et al., 2023. Lion: Symbolic Discovery of Optimization Algorithms (2302.06675); Dahl et al., 2023, AlgoPerf (2306.07179); MLRC-Bench (2504.09702).
- Wen et al., 2025. Fantastic Pretraining Optimizers and Where to Find Them (2509.02046).
- Dahl et al., 2023. AlgoPerf: Benchmarking Neural Network Training Algorithms.
- Interactive Training (2510.02297; 2607.18314); LLMZero (2606.18388); MLRC-Bench.
- Keller Jordan, airbench (CIFAR-10 speedrun architecture); Qwen2.5 models (Qwen team); GSM8K (Cobbe et al., 2021); CIFAR-10 (Krizhevsky, 2009).
- The full list is in `literature_review.md` and `papers/README.md`.
