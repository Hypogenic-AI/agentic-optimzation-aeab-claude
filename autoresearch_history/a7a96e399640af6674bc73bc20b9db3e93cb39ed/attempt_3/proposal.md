# AutoResearch Proposal

## Target
Experiment-stage modification only.

## Previous attempts from this node
The parent is node `a7a96e3`, which runs agent v3. Its public scores:

| Property | Value | Target | Status |
|---|---|---|---|
| `cifar10_agentic_test_accuracy` | 0.93272 | 0.935 | Not satisfied |
| `cifar10_gain_over_best_static` | +0.00104 | 0.003 | **Bottleneck** |
| `gsm8k_gain_over_best_static` | 0.077 | 0.02 | Satisfied |

The best static CIFAR method is `adamw` at 0.93168. Two attempts have been made from this node.

- **Attempt 1: agent v4, a Lookahead action. Not accepted.**
  - CIFAR val: agentic v4 0.9316, v3 0.9316, `control_lookahead` 0.9315 (whiteboard T8).
  - Lookahead, EMA, tail averaging and snapshot argmax all reach the same plateau of about 0.9315 val. **Averaging is exhausted.**
- **Attempt 2: agent v5, `set_wd`/`wd_mult` and a finer `lr_mult`. Rejected.**
  - Scores: `cifar10_agentic_test_accuracy` fell to 0.93176 and `cifar10_gain_over_best_static` to +0.00008.
  - **Screen** (4 dev seeds, val): wd×2 gave +0.18 pp on the final weights (3/4 seeds positive). wd×0.5 gave −0.12 pp. LR phase changes were noise.
  - **The LLM did not act on it.** It wrote `wd_mult 1.0, lr_mult 1.0` in all 40 decisions while claiming to follow the recommendation. Its trajectory was bit-identical to static AdamW.
  - **The fixed-rule `control_hparam_policy`** (wd 2→0.5) gained +0.13 pp in final weights. After argmax selection it only tied `control_snapshot_select`. Its test mean was 0.93202.
  - The code is in commit `36320ce`, which was not merged into `a7a96e3`.
- **Lessons.**
  1. A small trajectory gain disappears at the selection plateau. It must be clearly larger than about +0.15 pp to show up.
  2. The 7B LLM anchors on "×1". Any recommended setting must therefore *be* ×1, the coded default.
  3. v3's test score is partly re-run luck. v3 trajectories differed from static AdamW because of GPU non-determinism, while v5's re-run of the same policy scored 0.1 pp lower. A blind re-run can regress, so it needs a validation-based guard before it replaces v3.
  4. Weight decay is the only lever with a monotone signal: 0.5 < 1 < 2. It was never tuned for any family (AdamW wd = 0.1), and values above ×2 were never tried.

## Proposed modification
**Agent v6 has three parts:**
- a wider, better-powered, pre-registered joint weight-decay × LR screen on development seeds;
- **re-anchoring the agent's `lr_mult = 1` / `wd_mult = 1` to the screen winner**, so that the LLM's habitual "×1" adopts it;
- a validation-only replacement guard, so that v3 artifacts are kept unless v6 is clearly better on validation.

CIFAR only. GSM8K is untouched.

### 1. Port the v5 infrastructure from commit `36320ce` (do not re-invent it)
- Use `git show 36320ce:src/<file>` to bring the v5 pieces into `src/optim_lib.py`, `src/agent.py` and `src/cifar_experiment.py`:
  - `set_wd_mult` and `base_wd`;
  - `wd_mult` parsing and logging;
  - rollback restoration of the lr/wd multipliers;
  - `HparamPolicyController`;
  - `--stage screen`.
- Keep the v3 code paths, and especially GSM8K, behaving exactly as they do on `a7a96e3`.
- Extend the `wd_mult` menu to {0.5, 1, 2, 3, 4, 6, 8} (as multiples of the *anchor*, see step 3).

### 2. Wider, pre-registered screen (validation only, development seeds)
- **Seeds.** Development seeds 100–115, 16 seeds. Never use seeds 0–4. The 45k/5k train-carved split. No test evaluation and no checkpoints. Results are appended to one JSONL (`results/cifar10_hparam_screen_v6.jsonl`).
- **Policies.** All are AdamW at the full 1080 steps with the fixed schedule. Constant multipliers from step 0, written as (lr×, wd×):
  - a (1, 1), the baseline;
  - b (1, 2), c (1, 3), d (1, 4), e (1, 6);
  - f (0.7, 3), g (0.7, 6);
  - h (1.4, 2).

  That is 8 × 16 = 128 runs, about 18–30 s each (T9), so the whole screen fits in one 1-GPU job of roughly 1–1.5 h.
- **Metrics.** For each policy, the paired difference vs (a) on two quantities:
  - the final-weights val accuracy;
  - the val-argmax candidate (the snapshot, final weights or EMA with BN recalibration; the same candidate set as v3).
- **Decision rule.** Write it as constants in code **before** submitting the job. Pick the policy with the best *argmax-candidate* gain. It is RECOMMENDED only if all three hold:
  - argmax-candidate gain ≥ +0.15 pp;
  - gain / paired SE ≥ 2;
  - positive in ≥ 11 of 16 seeds.

  Otherwise **STOP**: report the negative screen in REPORT.md, keep all v3 artifacts and the manifest byte-identical, and do not run step 4.

### 3. Re-anchor the menu to the screen winner (agent v6)
- **What changes.** The agent's hyperparameter anchors become (`tuned_lr_adamw × lr★`, `0.1 × wd★`). The multipliers the LLM emits are *relative to this anchor*, and an omitted or unparseable field means 1.0, which is the recommended value. This is the same pattern as the existing tuned-LR anchors. It is not a forced action: the LLM can still pick any multiplier, any family, rollback, stop and so on, through the existing gates.
- **Prompt text.** State: "lr_mult/wd_mult = 1 is the validated optimum from the design-time screen (N=16 dev seeds)". Show the screen table (gain ± SE per policy) next to the tuning table. Keep the v3 argmax-anchored select, the shadow EMAs {0.99, 0.995, 0.998} with BN recalibration, and the stop hint.
- **Logging.** Log the absolute `lr` and `weight_decay` in every decision record, alongside `step`, `optimizer`, `action`, `lr_mult` and `wd_mult`.
- **Step count.** No change may call `opt.step()`, so `optimizer_steps` stays exactly 1080.
- **Control.** Add `control_hparam_policy_v6`: the winning constant policy, no LLM, and the same candidates and argmax select, over seeds 0–4. It gives H3 attribution. The name is `control_*`, so it is not a static baseline.
  - Do **not** put the old `control_hparam_policy` (attempt 2) into the manifest. It does not exist on this node.

### 4. Full run and validation-only replacement guard (only if the screen passes)
- **Run.** One Slurm job:
  - agentic v6 on seeds 0–4;
  - `control_hparam_policy_v6` on seeds 0–4;
  - a CPU and CUDA load check of the v6 checkpoints through `src/cifar_predict.py`, confirming keys and shapes are identical to the static checkpoints.
- **Write to temporary locations.** Write the v6 agentic rows, checkpoints and decision logs to temporary names first, e.g. `results/ckpt/cifar10_agentic_v6_s{seed}.pt`. Do not overwrite v3 yet.
- **Guard, pre-registered and validation only.** Promote v6 only if **both** hold:
  - the mean val accuracy of v6's *submitted* candidates on seeds 0–4 is ≥ 0.9316 + 0.0010, where 0.9316 is v3's archived val mean on the same seeds;
  - the paired v6 − v3 difference is positive in ≥ 4 of 5 seeds.
- **If the guard passes:**
  - archive the v3 agentic rows to `results/v1_agentic_archive.jsonl` (`agent_version="v3"`);
  - move the v6 files into the canonical names `results/ckpt/cifar10_agentic_s{0..4}.pt` and `results/logs/cifar10_agentic_s{0..4}_decisions.jsonl`;
  - update `results/cifar10_runs.jsonl`;
  - rebuild `results/scoring_manifest.json` with `src/build_manifest.py`.
- **If the guard fails:** keep v3 as the scored agentic run. Archive the v6 rows with `agent_version="v6_rejected"`, delete the temporary checkpoints, and report this honestly.
- **Never use test.** Test numbers must not inform either gate.

### Compute (DSI Slurm native)
- Read and follow `.claude/skills/dsi-slurm-native/SKILL.md`. Every unit check, smoke test, screen and full run must run inside `sbatch` jobs. The login node is for orchestration and reporting only.
- Submit with `--exclude=j004-ds,j002-ds` (T1/T4). Bundle the unit/smoke checks with the screen in one `set -e` job to save queue time (T11).
- Write Slurm logs and `job.json` under `dsi-slurm-artifacts/<JOB_ID>/`, and finalize them with `scripts/record_final.sh <JOBID>`.
- Inode headroom is small (T2/T7). Keep the screen to one JSONL file with no checkpoints, and delete any smoke artifacts.
- If Slurm access or configuration is missing, report it as a blocker. Do not switch backends.

## Keep fixed
- Do not rerun resource finding.
- Do not modify scoring/interface.md.
- Do not read or modify hidden scoring files.
- Keep the research question fixed.
- Keep the following unchanged:
  - all static baselines (sgd, adamw, lion, muon), with their tuned LRs, their fixed weight decays (`WD` dict), checkpoints and generations;
  - all existing `control_*` runs in the manifest;
  - the data splits, architecture, augmentation, label smoothing, batch size 500, schedule shape and 1080/448 step budgets;
  - the agent LLM (local Qwen2.5-7B-Instruct);
  - the behaviour of `src/cifar_predict.py`.
- Do not touch the GSM8K agentic runs, generations or code paths. That property is already satisfied.
- Do not retry averaging or lookahead variants (T8).
- Never use test data for any decision. Screen seeds must not be 0–4.
- Do not iterate on the screen grid or the thresholds after seeing results.

## Expected artifacts to update
- `src/optim_lib.py`, `src/agent.py`, `src/cifar_experiment.py`: the v5 port, the v6 anchors, the screen v6 policies and decision constants, `control_hparam_policy_v6`, and the replacement guard.
- `results/cifar10_hparam_screen_v6.jsonl`: the screen runs plus a summary line.
- **If the screen and guard pass:**
  - `results/cifar10_runs.jsonl` and `results/v1_agentic_archive.jsonl`;
  - `results/ckpt/cifar10_agentic_s{0..4}.pt` and `results/ckpt/cifar10_control_hparam_policy_v6_s{0..4}.pt`;
  - `results/logs/cifar10_agentic_s{0..4}_decisions.jsonl` and the control decision logs;
  - `results/scoring_manifest.json`, `results/analysis.json` and the CIFAR figures (`src/analyze.py`).
- **Otherwise:** only the archive row and the report.
- `REPORT.md`: a new "Agent v6 (re-anchored weight-decay/LR)" section covering:
  - the screen table and the outcome of the decision rule;
  - the guard outcome;
  - how the agent used each action;
  - attribution against `control_hparam_policy_v6` and `control_snapshot_select`;
  - a tuning-budget asymmetry disclosure: 128 dev-seed runs for the agent's anchors, against 5–6 LR runs per static family.
- `dsi-slurm-artifacts/<JOB_ID>/` for each job.

## Success expectation
- **CIFAR properties.**
  - Attempt 2's screen shows a monotone weight-decay trend, and weight decay above ×2 is untested. A properly powered joint screen can plausibly find a policy worth +0.2–0.4 pp in final weights, enough to rise above the ~0.9315 val selection plateau.
  - Re-anchoring removes the failure mode in which the LLM ignores the recommendation, because writing "×1" now adopts the winner.
  - Static AdamW (0.93168) is unchanged, so any real trajectory gain carries straight into `cifar10_gain_over_best_static` (currently +0.00104, target 0.003) and `cifar10_agentic_test_accuracy` (currently 0.93272, target 0.935).
- **Regression protection.**
  - The pre-registered screen rule, together with the validation-only guard (≥ +0.10 pp over v3 val, 4/5 seeds), means v3's scored artifacts are replaced only when there is clear validation evidence. Otherwise the CIFAR properties stay at their current values.
  - `optimizer_steps` stays at 1080, so there is no validity risk.
- **GSM8K.** `gsm8k_gain_over_best_static` stays at its satisfied value (0.077), because GSM8K is untouched.
