# AutoResearch Proposal

## Target
Experiment-stage modification only.

## Previous attempts from this node
Parent `a7a96e3` (agent v3). Public scores:

| Property | Value | Target | Status |
|---|---|---|---|
| `cifar10_agentic_test_accuracy` | 0.93272 | 0.935 | not satisfied |
| `cifar10_gain_over_best_static` | +0.00104 | 0.003 | **bottleneck** |
| `gsm8k_gain_over_best_static` | 0.077 | 0.02 | satisfied |

The best static method is `adamw`, at 0.93168.

- **Attempt 1, v4 (lookahead action).** Not accepted. On validation, v4 reached 0.9316, the same as v3 and `control_lookahead` (T8). **Every averaging variant is exhausted.**
- **Attempt 2, v5 (`wd_mult`/`lr_mult` actions plus a 4-seed screen).** Rejected, with a test score of 0.93176.
  - The 7B LLM wrote ×1 in every decision, so its trajectory was bit-identical to static AdamW. Its per-seed test scores match `adamw` plus argmax selection.
  - The fixed-rule `control_hparam_policy` only tied the snapshot control.
  - The screen's "wd ×2 +0.17 pp" result did not replicate later (T14). I pruned whiteboard tip T9 for that reason.
- **Attempt 3, v6 (16-seed screen, anchors moved to wd ×4, validation guard).** Rejected. The child scored 0.93176, **identical to attempt 2**.
  - The screen winner, wd ×4, scored +0.22 pp ± 0.06 on validation.
  - Moving the anchors worked: the LLM's "×1" adopted wd ×4. However, `agentic_v6` was bit-identical to `control_hparam_policy_v6`.
  - On seeds 0–4, v6 validation was 0.9331, against 0.9297 for adamw and 0.9316 for v3. That was only 3 of 5 seeds above v3, so the guard failed and v6 was archived.
  - The job-side test result was about level with v3, consistent with winner's-curse shrinkage.
- **Critical pitfall (T13).** `*.pt` files are gitignored. The canonical `results/ckpt/cifar10_agentic_s{0..4}.pt` on this node **are no longer the v3 models**. They hold attempt 2's v5 models, which explains why attempt 3 "kept v3" but scored 0.93176. This means:
  - Keeping the status quo is not an option. Doing nothing scores about 0.9318, not 0.9327.
  - This pass **must** write new agentic checkpoints that beat the v3 test level.
- **Lessons.**
  1. A single constant-multiplier lever is worth at most about +0.1 pp on test after shrinkage.
  2. Screen winners need confirmation on fresh seeds.
  3. Promotion should be judged against what will actually be scored, not against v3's lost checkpoints.

## Proposed modification
**Agent v7 adds per-parameter-group optimizer hyperparameters, chosen by a two-stage screen (discovery seeds, then fresh confirmation seeds), with the agent's ×1 anchors moved to the confirmed winner. All new checkpoints are written to temporary names and promoted only after a guard against the v5 models now on disk. CIFAR only.**

The reasoning: CifarNet is BatchNorm-heavy. For scale-invariant conv weights, weight decay mainly sets the *effective* LR, which is why wd ×4 helped. If the BN affine parameters and biases also receive decay and share the conv LR, that couples two different roles. airbench-style recipes separate them, using no decay and a different LR for norm and bias parameters. Splitting the groups is an optimizer-hyperparameter choice that is squarely inside the research question. It is also the one axis no attempt has tried, and it can stack with wd ×4 instead of competing with it.

### 0. Port, do not re-invent
- Bring in the v5 and v6 infrastructure with `git show aeff914:src/<file>` (attempt 3's child, which contains v5 as well) for `src/optim_lib.py`, `src/agent.py` and `src/cifar_experiment.py`. That includes:
  - `set_wd_mult`;
  - the anchors (`CifarEnv(wd=...)`, `LLMControllerV2(version=..., anchor_text=...)`);
  - `HparamPolicyController`;
  - `--stage screen` and `--stage promote`;
  - the pending-rows and temporary-checkpoint pattern (T16);
  - `scripts/integrity.sbatch`.
- Keep the GSM8K code paths byte-identical in behaviour.

### 1. New per-group hyperparameters (`src/optim_lib.py`)
- **Parameter groups.** AdamW gets two groups:
  - `main`: conv and linear weights with ≥2 dimensions;
  - `normbias`: BN weights and biases, plus all biases.
- **New knobs:** `nb_wd_mult` ∈ {0, 1} and `nb_lr_mult` ∈ {1, 2, 4}, each relative to the main group's value.
- **Defaults.** For **static baselines and all existing controls**, the defaults must reproduce the current single-group behaviour exactly.
  - First check whether norm and bias parameters currently receive weight decay, and record what you find.
  - Unit-check the static path: on 1 seed, the static AdamW val acc and loss must be bit-identical before and after the refactor.
- **Rules for setting the knobs.**
  - Values are set in place on `param_group`.
  - There is no optimizer-state reset and no extra `opt.step()`, so `optimizer_steps` stays at 1080.
  - Rollback restores the knob values that belonged to the snapshot.

### 2. Two-stage screen (validation only; one Slurm job; no checkpoints)
- **Setup.** AdamW at 1080 steps with the fixed schedule, using the 45k/5k train-carved split. Policies are constants from step 0, written as (wd×, nb_wd×, nb_lr×):

  | Policy | wd× | nb_wd× | nb_lr× | Note |
  |---|---|---|---|---|
  | A | 1 | 1 | 1 | baseline |
  | B | 4 | 1 | 1 | v6 winner |
  | C | 4 | 0 | 1 | |
  | D | 4 | 0 | 2 | |
  | E | 4 | 0 | 4 | |
  | F | 6 | 0 | 2 | |
  | G | 8 | 0 | 2 | |
  | H | 1 | 0 | 2 | |

- **Discovery stage.** Seeds 100–123 (24 seeds), 8 × 24 = 192 runs of about 22 s each, roughly 75 min.
  - The metric is the paired difference vs A on the **val-argmax candidate**, using v3's candidate set: snapshots, final weights and EMAs with BN recalibration.
  - Take the top 2 policies by that metric.
- **Confirmation stage.** Seeds 200–223 (24 fresh seeds), run on A plus the top 2, 72 runs of roughly 27 min.
- **Pre-registered rule.** Write it as constants in code before submitting. The **winner** is the confirmed policy with the higher confirmation gain, and it passes only if all of these hold *on the confirmation seeds*:
  - gain ≥ +0.25 pp;
  - gain / paired SE ≥ 2.5;
  - positive in ≥ 17 of 24 seeds.
- **If no policy passes**, fall back to B (wd ×4) if its confirmation gain is ≥ +0.15 pp with ≥ 2 SE. Otherwise **STOP**: report the negative result and change no scored files.
- **Rules for the screen.** Never use seeds 0–4. Never evaluate on test. Do not change the grid or the thresholds after seeing results. Append the results to `results/cifar10_hparam_screen_v7.jsonl`.

### 3. Agent v7
- Move the anchors so that `lr_mult = wd_mult = nb_* = 1` means the confirmed winner.
- Show the screen table **only in anchored units**. Raw multipliers led to double-application (T14).
- Each decision record must contain the **absolute** `lr`, `weight_decay`, `nb_weight_decay` and `nb_lr`, along with the required `step`, `optimizer` and `action`.
- Keep the v3 argmax-anchored select, the EMAs with BN recalibration, the gates and the stop hint.
- Add `control_hparam_policy_v7`: the winner as a fixed rule with no LLM, run with the same candidates and argmax select.
- State plainly in REPORT.md that agent v7 will likely match the control. It must be honest attribution for H3.

### 4. Full run, integrity check and promotion (one Slurm job)
1. **Integrity check first.** Run `scripts/integrity.sbatch`, or the same steps inside the job. Record the val acc of the current canonical agentic checkpoints against their rows, and so confirm which models are actually on disk.
2. **Run v7 and the control.** Run `agentic_v7` and `control_hparam_policy_v7` on seeds 0–4.
   - Write the rows to `results/cifar10_runs_v7_pending.jsonl` and the checkpoints to temporary names, never canonical ones.
   - Load-check the checkpoints on CPU and CUDA through `src/cifar_predict.py`, with keys and shapes identical to the static checkpoints.
3. **Pre-registered guard, validation only.** Promote v7 if:
   - the mean val of v7's submitted candidates on seeds 0–4 is ≥ **0.9330**; that is v6's level, about adamw + 0.33 pp; **and**
   - it is ≥ the val of the *currently-on-disk* canonical checkpoint in ≥ 4 of 5 seeds.

   That on-disk val comes from step 1, not from the v3 row.
4. **If the guard passes:**
   - archive the existing agentic rows to `results/v1_agentic_archive.jsonl` with the tag `agent_version` = `"v3_rows_v5_ckpts"`;
   - move the v7 files to the canonical names `results/ckpt/cifar10_agentic_s{0..4}.pt` and `results/logs/cifar10_agentic_s{0..4}_decisions.jsonl`;
   - update `results/cifar10_runs.jsonl`;
   - add the control to the manifest;
   - rebuild `results/scoring_manifest.json` with `src/build_manifest.py`, checking `optimizer_steps` = 1080;
   - re-run the integrity check.
5. **If the guard fails:** archive the v7 run as `v7_rejected`, delete the temporary checkpoints and report it. Never use test for any gate.

### Compute (DSI Slurm native)
- Read and follow `.claude/skills/dsi-slurm-native/SKILL.md`. The unit checks, smoke test, screen, full run and integrity check all run inside `sbatch` jobs. The login node is for orchestration and reporting only.
- Use `--exclude=j004-ds,j002-ds` (T1/T4).
- To save queue time, bundle the unit check, the smoke test and the screen into one `set -e` job, and the integrity check, full run and promotion into a second job (T11).
- Write logs and `job.json` to `dsi-slurm-artifacts/<JOB_ID>/`, and finalize them with `scripts/record_final.sh <JOBID>`.
- Inodes are scarce (T2/T7): use one screen JSONL, write no screen checkpoints, and delete the smoke artifacts.
- If Slurm is unavailable, report it as a blocker. Do not switch backend.

## Keep fixed
- Do not rerun resource finding.
- Do not modify scoring/interface.md.
- Do not read or modify hidden scoring files.
- Keep the research question fixed.
- Keep the following unchanged:
  - all static baselines (sgd, adamw, lion, muon), with their tuned LRs, WD, parameter-group behaviour, checkpoints and generations;
  - all existing `control_*` runs;
  - the data splits, architecture, augmentation, label smoothing, batch size and schedule shape;
  - the 1080/448 step budgets;
  - the agent LLM (Qwen2.5-7B-Instruct);
  - the behaviour of `src/cifar_predict.py`.
- Do not touch GSM8K runs, generations or code paths.
- Do not use averaging or lookahead variants (T8).
- Never use test for any decision. Screen seeds must not be 0–4.

## Expected artifacts to update
- `src/optim_lib.py`: the parameter-group split and the in-place per-group setters.
- `src/agent.py`: the v7 anchors, the anchored-units screen table and the logging of absolute hyperparameters.
- `src/cifar_experiment.py`: the v7 screen policies with the two-stage rule constants, `agentic_v7`, `control_hparam_policy_v7`, and the promotion guard comparing against on-disk checkpoint val.
- `results/cifar10_hparam_screen_v7.jsonl` and `results/cifar10_runs_v7_pending.jsonl`.
- **If the guard is promoted:**
  - the canonical `results/ckpt/cifar10_agentic_s{0..4}.pt` and `results/ckpt/cifar10_control_hparam_policy_v7_s{0..4}.pt`;
  - the decision logs;
  - `results/cifar10_runs.jsonl` and `results/v1_agentic_archive.jsonl`;
  - `results/scoring_manifest.json`, `results/analysis.json` and the CIFAR figures.
- `REPORT.md`, new section "Agent v7 (per-group hyperparameters, confirmed screen)". It covers:
  - the integrity finding that the canonical checkpoints are the v5 models;
  - the discovery and confirmation tables, and the outcome of the rule;
  - the guard outcome;
  - attribution against the control;
  - the tuning-budget asymmetry: 264 dev-seed runs for the agent's anchors, against 5–6 per static family.
- `dsi-slurm-artifacts/<JOB_ID>/` for each job.

## Success expectation
- **CIFAR.** A per-group split that stacks with wd ×4 can plausibly add +0.3–0.4 pp to AdamW's trajectory, which is more than the single-lever +0.1 pp seen on test after shrinkage.
  - Confirming on 24 fresh seeds removes most of the winner's curse that sank v6.
  - The static `adamw` mean (0.93168) is fixed, so a real +0.3 pp moves `cifar10_gain_over_best_static` from +0.00104 toward its 0.003 target, and `cifar10_agentic_test_accuracy` toward 0.935.
  - At minimum, v7 must beat the v3 test level (0.93272), not just the v5 models now on disk.
- **Downside.**
  - Promotion is gated on validation evidence against the checkpoints that will actually be scored.
  - If the screen fails, no scored file changes. That outcome is reported as a negative result.
- **Validity.** `optimizer_steps` stays at 1080.
- **GSM8K.** `gsm8k_gain_over_best_static` stays at 0.077, because GSM8K is untouched.
