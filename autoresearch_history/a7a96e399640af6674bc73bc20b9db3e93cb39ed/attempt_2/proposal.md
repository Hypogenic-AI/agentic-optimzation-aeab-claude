# AutoResearch Proposal

## Target
Experiment-stage modification only.

## Previous attempts from this node
- **Attempt 1 (agent v4, lookahead action).** It gave the CIFAR agent an airbench-style Lookahead pull-back action (k=5, enabled from mid-training) and added a `control_lookahead` run.
  - Result, according to whiteboard T8 and the `control_lookahead` checkpoints now in `results/ckpt/`: CIFAR val for agentic v4 was 0.9316, the same as v3 (0.9316) and as `control_lookahead` (0.9315).
  - Lookahead and passive EMA selection both give the same ~+0.15–0.2 pp over the final AdamW weights, and the two do not stack.
  - The attempt was not accepted: `child_sha` and `decision` are both empty.
- **Lesson.** Weight averaging is exhausted. EMA, uniform tail average, lookahead and snapshot argmax all reach the same level. Any remaining CIFAR gain has to come from a **different training trajectory**: the optimizer hyperparameters or the schedule.
- **Current public scores (node `a7a96e3`, agent v3).**

  | Property | Value | Target | Status |
  |---|---|---|---|
  | `cifar10_gain_over_best_static` | +0.00104 | 0.003 | **Bottleneck** |
  | `cifar10_agentic_test_accuracy` | 0.93272 | 0.935 | Not satisfied |
  | `gsm8k_gain_over_best_static` | 0.077 | 0.02 | Satisfied |

  - Best static on CIFAR is `adamw` at 0.93168.
  - Every v3 agentic seed keeps AdamW ×1 at the tuned LR and fixed weight decay. The agent never changes any hyperparameter, so its trajectory is identical to the static run's.

## Proposed modification
**Give the CIFAR agent hyperparameter actions it can actually use, beyond the LR multiplier: a weight-decay multiplier and a finer LR multiplier. Pick the prompt's recommended policy with a small scripted screen that uses only train-carved validation data on development seeds. GSM8K is unchanged.**

Background: the agent's only trajectory lever today is a coarse `lr_mult` ∈ {0.25, 0.5, 1, 2, 4}, anchored on a coarse seed-0 LR grid. The family's weight decay is fixed and was never tuned. In short-budget CIFAR training, weight decay and peak-LR/phase changes are the knobs that typically move accuracy by a few tenths of a pp. Changing them is squarely "choosing optimizer hyperparameters according to the training state", which is the research question.

### 1. New actions (`src/agent.py`, `src/cifar_experiment.py`, `src/optim_lib.py`)
- **Weight decay.** Add an optional `"wd_mult"` ∈ {0, 0.5, 1, 2, 4} to the decision JSON. It scales the family's weight decay from that step onwards, by setting `param_group["weight_decay"]` in place.
  - Optimizer state is not reset and there is no re-warmup.
  - The action name is `set_wd`. If `lr_mult` changes in the same decision, `set_lr` is acceptable instead.
- **Finer LR.** Extend `lr_mult` with 0.7 and 1.4.
- **Validation and logging.**
  - Both fields go through the existing parse/validate path. An invalid value means no change.
  - Log `wd_mult` and `lr_mult` in every decision record, alongside the required `step`, `optimizer` and `action` fields.
- **Things that must not change.**
  - Keep the existing gates, snapshots, the shadow EMAs with BN recalibration, and the argmax-anchored `select`.
  - Changing a hyperparameter must not add an `opt.step()`. `optimizer_steps` stays exactly 1080.
  - Rollback must restore the hyperparameters that were in effect for the snapshot.

### 2. Scripted screen, inside one Slurm job, validation only
- **Setup.** Use development seeds 100–103 (never seeds 0–4) and the 5k train-carved validation split. Never touch test.
- **Policies.** Run each policy below with AdamW at the tuned LR, the same data, schedule and 1080 steps. Run them as `smoketest_scripted`-style scripted policies, not through the LLM:
  - (a) baseline AdamW ×1;
  - (b) `wd_mult` 2 from step 0;
  - (c) `wd_mult` 0.5 from step 0;
  - (d) `wd_mult` 2 for steps 0–540, then 0.5;
  - (e) `lr_mult` 1.4 for steps 0–540, then 1;
  - (f) `lr_mult` 0.7 from step 0.
- **Cost.** 6 policies × 4 seeds × about 2 min is roughly 50 min on 1 GPU.
- **Metric.** For each policy, compute the mean paired val difference vs (a) on the same seeds. Use the final weights *and* the val-argmax candidate (the same candidate set the agent has).
- **Decision rule.** Fix this rule before running the screen:
  - If the best policy is ≥ +0.15 pp over (a) on the argmax-candidate metric, and is positive in ≥ 3 of 4 seeds, it becomes the "recommended policy".
  - Otherwise, **stop**: do not run the full rerun, and report the negative screen in REPORT.md. Spend no further iterations.
- **Prompt evidence.** Add a "hyperparameter screen" table to the CIFAR prompt, next to the existing tuning table. It shows each policy's val gain ± SE on the development seeds and marks the recommended policy.
  - The menu text says that `wd_mult` and `lr_mult` changes keep the optimizer state and cost no steps.
  - The LLM still decides. The screen is design-time evidence, in the same way as the tuning table.

### 3. Full run (only if the screen passes)
- Re-run only CIFAR `agentic`, seeds 0–4. First, append the current v3 agentic rows to `results/v1_agentic_archive.jsonl` with `agent_version="v3"`, and remove them from `results/cifar10_runs.jsonl` (whiteboard T2/T7).
- Optional, if it fits in the same job: add `control_hparam_policy`. It applies the recommended policy with a fixed rule and no LLM, over 5 seeds, plus the same candidates and argmax select. This attributes any gain between the LLM and the policy, as in H3. It is named `control_*`, so it is not a static baseline.
- Rebuild `results/scoring_manifest.json` with `src/build_manifest.py`. Then verify:
  - `optimizer_steps` = 1080;
  - checkpoints load through `src/cifar_predict.py` on CPU and CUDA, with keys and shapes identical to the static checkpoints.
- **Fairness disclosure in REPORT.md.** The screen is extra design-time tuning that only the agent's menu uses: 24 runs on non-scored seeds. Report it next to the static LR tuning budget, which was 5–6 runs per family, and state the asymmetry plainly.

### Compute
- Every screen, smoke test and full run must run under Slurm. Read and follow `.claude/skills/dsi-slurm-native/SKILL.md`.
- Submit with `sbatch --exclude=j004-ds,j002-ds` (whiteboard T1/T4). Write Slurm logs and `job.json` to `dsi-slurm-artifacts/<JOB_ID>/`, and finalize them with `scripts/record_final.sh <JOBID>`.
- The login node is only for submission, monitoring and reporting.
- Keep screen outputs in a single JSONL file and delete the screen checkpoints afterwards, because inode headroom is small (whiteboard T7).
- If Slurm access or configuration is missing, report that as a blocker. Do not switch backends.

## Keep fixed
- Do not rerun resource finding.
- Do not modify scoring/interface.md.
- Do not read or modify hidden scoring files.
- Keep the research question fixed.
- Keep the following unchanged:
  - all static baselines (sgd, adamw, lion, muon), with their tuned LRs, weight decays, checkpoints and generations;
  - all existing `control_*` runs, including `control_lookahead`;
  - the data splits (45k/5k), architecture, augmentation, label smoothing, batch size and schedule shape;
  - the 1080 / 448 step budgets;
  - the agent LLM (local Qwen2.5-7B-Instruct);
  - the behaviour of `src/cifar_predict.py`.
- Do not touch the GSM8K agentic runs or generations.
- Do not retry averaging or lookahead variants (whiteboard T8).
- Never use test data for any decision. Screen seeds must not be 0–4.

## Expected artifacts to update
- `src/optim_lib.py`: in-place hyperparameter setters (`weight_decay`, LR multiplier).
- `src/agent.py`: `wd_mult`/`lr_mult` parsing, menu text, the screen-evidence table in the prompt, and logging.
- `src/cifar_experiment.py`: wiring, the scripted screen policies, rollback restoration of hyperparameters, and optionally `control_hparam_policy`.
- If the screen passes:
  - `results/cifar10_runs.jsonl`: new v5 agentic rows;
  - `results/v1_agentic_archive.jsonl`: archived v3 rows;
  - `results/ckpt/cifar10_agentic_s{0..4}.pt` and `results/logs/cifar10_agentic_s{0..4}_decisions.jsonl`;
  - `results/scoring_manifest.json`, `results/analysis.json` and the CIFAR figures.
- The screen results JSONL.
- `REPORT.md`: a new section, "Agent v5 (weight-decay/LR actions)". It covers the screen table, the decision-rule outcome, how often the agent used each action, validation results, attribution against the control, and the tuning-budget disclosure.
- `dsi-slurm-artifacts/<JOB_ID>/` for each job.

## Success expectation
- **CIFAR.** If a weight-decay or LR-phase policy improves the AdamW trajectory by about +0.2–0.3 pp on validation, and the agent adopts it, `cifar10_agentic_test_accuracy` should rise above 0.93272.
  - The static AdamW mean (0.93168) does not change, so `cifar10_gain_over_best_static` rises by the same amount, from +0.00104 toward the 0.003 target.
  - It also gives a chance of reaching 0.935 on `cifar10_agentic_test_accuracy`.
  - Unlike averaging, this changes the trajectory, so it can stack with the existing EMA/argmax selection gain.
- **GSM8K.** `gsm8k_gain_over_best_static` stays at its satisfied value, because GSM8K is untouched.
- **Downside protection.**
  - The pre-registered screen rule stops the full rerun if no policy helps on development seeds. In that case the v3 artifacts and scores stay as they are.
  - Validation-argmax selection still includes the final weights and the EMA candidates.
  - `optimizer_steps` stays at 1080, so there is no validity risk.
