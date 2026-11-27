# AutoResearch Proposal

## Target
Experiment-stage modification only.

## Previous attempts from this node
**attempt_1 (child `5e58707`, rejected: no metric changed).**
- **What it proposed.** Agent v8, a pre-registered screen that extended the v7 per-group AdamW policy G past the edge of its grid:
  - main-group wd ×12 / ×16 / ×24;
  - lr ×0.7 with wd ×16;
  - lr ×1.4 with wd ×8.
- **What happened (whiteboard T21).** The screen hit its STOP rule. Measured against G on argmax val:
  - wd ×12: −0.07 pp;
  - wd ×16: −0.11 pp;
  - wd ×24: −0.41 pp;
  - lr ×0.7 with wd ×16 tied in discovery but scored −0.16 pp (z −3.5) on fresh seeds;
  - lr ×1.4: −0.12 pp.
- **Conclusion.** G (main lr ×1, wd ×8 = 0.8; norm/bias wd 0, lr ×2) is a **local optimum** for constant per-group lr and wd. v7 stayed promoted, and the scores are identical to the parent:
  - `cifar10_agentic_test_accuracy` 0.93398 (target 0.935);
  - `cifar10_gain_over_best_static` +0.0023 (target 0.003; **bottleneck**, best static is adamw at 0.93168);
  - `gsm8k_gain_over_best_static` +0.077 (satisfied).
- **Useful facts from it (T20).**
  - A screen run with no LLM takes about 11 s on one GPU. A screen of about 200 runs, the full runs and the guard fit in **one** job of about 1.5 h.
  - The attempt_1 code (`--stage screen8` and `promote8`) is **not** in this parent. It is a child of the rejected node. Only its *results* are known (T21/T22).

**Do not retry:**
- constant per-group lr/wd around G (T21);
- averaging, lookahead or EMA variants (T8);
- family switching;
- LLM free-form tuning (T12/T15).

**Gap to close.** About +0.07 pp on test. On this task val gains have transferred to test at about half their size, so we need about **+0.15 pp of val gain over G**.

## Proposed modification
**Agent v9: a pre-registered screen on a new axis.** Keep G's per-group lr and wd as the base, and screen:
- (a) the **AdamW momentum constants** (β1, β2), and
- (b) **time-varying weight-decay / LR-tilt schedules** within the run.

If a winner clears the rule, re-anchor the agent on it and promote behind the existing guard against the checkpoints on disk. Both knobs are legitimate optimizer hyperparameters that a controller could set during training, and neither was screened before. β2 = 0.99 and β1 = 0.9 were never tuned, and wd/lr have only ever been constant in the per-group setting.

**Compute.** All work must run inside Slurm jobs. Read `.claude/skills/dsi-slurm-native/SKILL.md` and follow it.
- The login node is for orchestration and reporting only. No unit checks, smoke tests, screens, training or evaluation run there.
- Every job writes its Slurm logs and `job.json` under `dsi-slurm-artifacts/<JOB_ID>/`.
- Submit with `--exclude=j004-ds,j002-ds` (T1/T4).
- Bundle everything into **one** 1-GPU job with `set -e` and `--requeue`, resumable by row (T11/T20): unit check → integrity → smoke → screen → full runs → promote.

### 1. `src/optim_lib.py`: β plumbing
- Extend `set_group_hparams` (or add `set_group_betas`) so that `betas` can be set in place on each param_group of the split-normbias AdamW. No state reset.
- When betas are unset, the default path must stay bit-identical. **Unit check (in the job):** the static AdamW path and the v7 policy G path each reproduce exactly the weights and val of their pre-change code for seed 0 over 1080 steps. Use the same procedure as the v7 unit check.

### 2. `src/cifar_experiment.py`: `--stage screen9`
Build it the same way as `screen7_run` / `screen7_table` / `screen7_decide`, parameterized by a policy dict and a reference.
- Use `HparamPolicyController` with AdamW and `split_normbias=True`, 1080 steps, the unchanged global schedule, the v3 candidate set and argmax select.
- Write no checkpoints and do no test evaluation.
- Time-varying policies use the controller's existing `(frac, …)` breakpoints at decision points. Snap them to the nearest 135-step decision point.

Pre-register these constants as `SCREEN9_*` **before** submitting:

| name | definition (everything else = G) | rationale |
|---|---|---|
| G | β=(0.9, 0.99); main wd ×8 constant | reference (v7) |
| B1 | β2 = 0.95 | faster second-moment tracking on a short, 12-epoch run |
| B2 | β2 = 0.999 | the standard Adam default |
| B3 | β1 = 0.85, β2 = 0.95 | a common short-run vision setting |
| W1 | main wd ×12 for steps < 540, then ×4 | front-loaded decay with the same mean as G |
| W2 | main wd ×4 for steps < 540, then ×12 | back-loaded decay with the same mean as G |
| T1 | main lr ×1.2 for steps < 540, then ×0.8 (wd ×8 constant) | LR tilt with the same LR integral, where the agent's `set_lr` acts |

**Seeds.**
- Discovery: **500–523** (n = 24).
- Confirmation: fresh seeds **600–623** (n = 24), for G plus the top 2 non-G policies by discovery.
- Never use 0–4, 100–223 or 300–423.

**Metric.** The paired difference vs G of the argmax-candidate val acc. Report the final-weights gain as well.

**Winner.** The best confirmation policy, provided that:
- its gain vs G is ≥ **+0.12 pp**,
- gain / paired SE is ≥ 2.0, and
- it is positive in ≥ 15 / 24 seeds.

Optionally, if the top two confirmation winners come from *different* families (B\* and W\*/T1), run their **combination** as a single extra policy on the confirmation seeds. Pre-register this now. The combination wins only if it beats the single winner by ≥ +0.05 pp with z ≥ 2; otherwise the single winner is used.

**No winner:** STOP. Keep v7 and leave the canonical checkpoints untouched. Report the null honestly in REPORT.md, as with v8.

**Records.** Append rows to `results/cifar10_hparam_screen_v7.jsonl` with `screen="v9"`. Do not create new files (inode quota). There are about 168 discovery runs, 72 confirmation runs and at most 24 combination runs, about 11 s each.

### 3. `src/agent.py` / `CifarEnv`: re-anchor (only if the screen passes)
- Add `version="v9"`: identical to v7, but the anchors include the winner's betas, wd and lr schedule.
- The ×1 anchors follow the winner's schedule at each decision point. The LLM's action space and the prompt format are unchanged; the prompt shows the v9 screen table in anchored units.
- Log the absolute `betas`, `lr` and `weight_decay` in each decision record.
- Add `control_hparam_policy_v9`, the fixed-rule counterpart with the same candidates and argmax select.

### 4. Integrity check, full runs and promotion (`--stage integrity`, then `promote9`)
1. **Integrity first (T19).**
   - The on-disk `results/ckpt/cifar10_agentic_s*.pt` should be v7: val 0.9326 / 0.9390 / 0.9308 / 0.9362 / 0.9340.
   - If they are not, use the measured on-disk val as the guard reference, and report the mismatch.
2. **Full runs.** Train `agentic_v9` and `control_hparam_policy_v9` on seeds 0–4. Write checkpoints to temporary names only.
3. **Guard (pre-registered, `GUARD9_*`).** Promote only if:
   - the mean val of v9's submitted checkpoints is ≥ the mean on-disk val + **0.0010**, **and**
   - v9's val is ≥ the on-disk val in ≥ **4 / 5** seeds.

   This bar is stricter than v8's, because val gains shrink on test.
4. **On a pass:**
   - move the checkpoints and decision logs to the canonical names;
   - archive the v7 agentic rows in `results/v1_agentic_archive.jsonl` as `agent_version="v7"`;
   - add the `control_hparam_policy_v9` rows;
   - rebuild the manifest, with every CIFAR run at `optimizer_steps` = 1080;
   - run the integrity check again and confirm 0 mismatches;
   - regenerate `results/analysis.json` and the CIFAR figures.
5. **On a fail:** keep v7 and archive the v9 rows as `v9_rejected`.

### Reporting (REPORT.md: a new §0 for v9, above the v7 section)
Include:
- the discovery and confirmation tables;
- the rule outcome;
- the guard;
- the attempt-1 / v8 null (T21), stated briefly.

State the caveats:
- the tuning-budget asymmetry (about 264 more dev-seed runs);
- the static adamw baseline stays the single-group recipe that was tuned for LR only;
- `control_hparam_policy_v9` is the fair counterpart, and the LLM adds nothing beyond adopting its anchors.

## Keep fixed
- Do not rerun resource finding.
- Do not modify scoring/interface.md.
- Do not read or modify hidden scoring files.
- Keep the research question fixed.
- Keep these unchanged:
  - the static baselines (sgd, adamw, lion, muon): their tuned LRs, checkpoints and rows;
  - every existing `control_*` run, checkpoint and log;
  - the splits, architecture, augmentation, label smoothing, batch size and global schedule shape;
  - the 1080 / 448 optimizer-step budgets, the agent LLM (Qwen2.5-7B-Instruct) and `src/cifar_predict.py`;
  - all GSM8K code, runs, generations and logs.
- Make no decision on test data. Every gate uses the 5k validation split carved from train.
- The compute invariant applies: all result-changing work runs in Slurm via the dsi-slurm-native skill.

## Expected artifacts to update
- **Code:**
  - `src/optim_lib.py`: in-place β setter, default path bit-identical;
  - `src/cifar_experiment.py`: `SCREEN9_*` and `GUARD9_*` constants, `--stage screen9` and `promote9`, the `agentic_v9` and `control_hparam_policy_v9` methods;
  - `src/agent.py`: `version="v9"` anchors.
- **Job script:** one sbatch script (for example `scripts/v9_job.sbatch`) and `dsi-slurm-artifacts/<JOB_ID>/`.
- **Results:**
  - `results/cifar10_hparam_screen_v7.jsonl`, with appended `screen="v9"` rows;
  - `results/cifar10_runs.jsonl`;
  - `results/v1_agentic_archive.jsonl`.
- **Only if promoted:**
  - `results/ckpt/cifar10_agentic_s{0..4}.pt`;
  - `results/ckpt/cifar10_control_hparam_policy_v9_s{0..4}.pt`;
  - the matching decision logs;
  - `results/scoring_manifest.json`;
  - `results/analysis.json` and the CIFAR figures.
- **REPORT.md:** the v9 section.

## Success expectation
- **Target.** Raise the bottleneck `cifar10_gain_over_best_static` from +0.0023 to ≥ +0.003, and `cifar10_agentic_test_accuracy` from 0.93398 toward ≥ 0.935.
  - The static adamw mean (0.93168) is unchanged, so we need about +0.07 pp more on test for the agentic checkpoints.
- **What the screen needs.** At the observed val-to-test transfer of about half, a confirmed val gain over G of ≥ +0.12–0.20 pp would give about +0.06–0.10 pp on test.
  - **Basis for β and decay schedules.** They act on a different mechanism from the constant wd level, which T21 shows has saturated. On a 12-epoch run, β2 in particular often shifts AdamW accuracy by 0.1–0.3 pp.
  - **Downside protection.** The pre-registered rule and the stricter guard (+0.10 pp and 4 / 5 seeds vs on-disk) protect against another val-only gain.
- **If the screen or guard fails.** v7 stays canonical, so the scores stay at 0.93398 / +0.0023. The REPORT gains a second, independent null that maps where the per-group AdamW optimum lies.
- **GSM8K.** `gsm8k_gain_over_best_static` (+0.077) is unaffected either way.
