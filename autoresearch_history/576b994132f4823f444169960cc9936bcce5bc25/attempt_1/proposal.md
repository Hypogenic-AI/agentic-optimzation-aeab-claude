# AutoResearch Proposal

## Target
Experiment-stage modification only.

## Previous attempts from this node
There are no earlier attempts from parent node `576b994`; `attempt_history` is empty.

What the node lineage tells us (REPORT §0 and the whiteboard tips):
- **Agent v7 is currently promoted.** It uses per-group AdamW, policy G:
  - main group: wd ×8, which is 0.8;
  - norm/bias group: wd 0 and lr ×2.
- **Public score.**
  - `cifar10_agentic_test_accuracy` = 0.93398 (target 0.935, gap −0.00102).
  - `cifar10_gain_over_best_static` = +0.0023 (target 0.003, gap −0.0007). This is the **bottleneck**. The best static method is adamw at 0.93168.
  - `gsm8k_gain_over_best_static` = +0.077 is already satisfied.
- **The CIFAR gain comes from the trajectory hyperparameters, not the LLM.** agentic_v7 is bit-identical to `control_hparam_policy_v7`.
- **The v7 screen ended at the edge of its grid.** Argmax-val gain vs A rose with main-group wd: ×4 +0.23 pp, ×6 +0.29 to +0.35 pp, ×8 +0.38 to +0.39 pp. The optimum probably lies above wd ×8 (tip T18).
- **Val gains shrink on test.** The validation gain was about +0.48 pp; the test gain was +0.23 pp.
- **Dead ends; do not retry:**
  - averaging, lookahead, EMA or uniform-average variants (T8);
  - optimizer-family switching;
  - LLM free-form tuning: the 7B model always writes ×1 (T12, T15).

## Proposed modification
**Agent v8: a pre-registered extension of the v7 per-group AdamW screen past the grid edge, in main-group weight decay and LR, with G as the new reference.** If the screen passes, re-anchor the agent's ×1 on the winner and promote it behind a guard against the checkpoints on disk.

All training, screening, integrity checks and promotion must run inside Slurm jobs. Read `.claude/skills/dsi-slurm-native/SKILL.md` and follow it. Every job writes its logs and `job.json` under `dsi-slurm-artifacts/<JOB_ID>/`. Submit with `--exclude=j004-ds,j002-ds`. Put the unit check, smoke test and screen in as few jobs as possible, using `set -e`.

### 1. `src/cifar_experiment.py`: add `--stage screen8`
Reuse the `screen7_run` / `screen7_table` / `screen7_decide` machinery, parameterized. Use `HparamPolicyController`, AdamW with `split_normbias=True`, policies constant from step 0, 1080 steps, the unchanged schedule, the v3 candidate set and argmax select. Do not write checkpoints and do not evaluate on test.

Pre-register these constants **before** submitting the job. The tuple format is (frac, lr_mult, wd_mult, nb_wd_mult, nb_lr_mult); wd_mult is relative to 0.1 and lr_mult is relative to 0.008.

| name | lr× | wd× | nb_wd× | nb_lr× | purpose |
|---|---|---|---|---|---|
| G | 1 | 8 | 0 | 2 | reference (current v7) |
| I | 1 | 12 | 0 | 2 | wd past the edge |
| J | 1 | 16 | 0 | 2 | wd past the edge |
| K | 1 | 24 | 0 | 2 | wd far past the edge, to bracket the optimum |
| L | 0.7 | 16 | 0 | 2 | holds lr·wd product, so this tests whether the gain is the effective-LR product |
| M | 1.4 | 8 | 0 | 2 | more main-group LR at the current wd |

Seeds and rule:
- **Discovery seeds:** 300–323 (n = 24). These are new dev seeds, never 0–4 and never 100–223.
- **Confirmation seeds:** fresh, 400–423 (n = 24). Run the reference G plus the top 2 non-G policies by discovery.
- **Metric:** the paired difference of argmax-candidate val acc **vs G**.
- **Winner:** the top confirmation policy, provided that:
  - its gain vs G is ≥ +0.10 pp,
  - gain / paired SE ≥ 2.0, and
  - it is positive in ≥ 15 / 24 seeds.
- **No winner:** STOP. Keep v7 unchanged, leave the canonical checkpoints untouched, and report the null.

Append rows to `results/cifar10_hparam_screen_v7.jsonl`, tagged `screen="v8"`. Appending saves inodes; do not create a new file.

Cost: about 144 discovery runs plus 72 confirmation runs, no LLM, about 2 min each. If the code allows it, split the discovery seeds across 2–3 one-GPU jobs. Otherwise use one long job with `--requeue`, which is resumable by row.

### 2. `src/agent.py` / `CifarEnv`: re-anchor (only if the screen passes)
- Add `version="v8"`, identical to v7 except that the anchors (lr, wd, nb_wd, nb_lr) come from the v8 winner.
- The prompt shows the v8 screen table in anchored units.
- The LLM action space is unchanged.
- Add `control_hparam_policy_v8`, a fixed rule with the same candidates and the same argmax select.

### 3. Integrity check, full run and promotion (`--stage integrity`, then `promote8`)
- Run `--stage integrity` first. The on-disk `results/ckpt/cifar10_agentic_s*.pt` should be v7 (val 0.9326 / 0.9390 / 0.9308 / 0.9362 / 0.9340).
- Train `agentic_v8` and `control_hparam_policy_v8` on seeds 0–4. Write checkpoints to temporary names only.
- **Pre-registered guard:** promote only if the mean val of v8's submitted checkpoints is ≥ the mean val of the on-disk checkpoints + 0.0005, **and** v8's val is ≥ the on-disk val in ≥ 3 / 5 seeds.
- On a pass:
  - move the checkpoints and decision logs to the canonical names;
  - archive the v7 agentic rows in `results/v1_agentic_archive.jsonl` as `agent_version="v7"`;
  - add the `control_hparam_policy_v8` rows;
  - rebuild the manifest, with every CIFAR run at `optimizer_steps` = 1080;
  - run the integrity check again and confirm 0 mismatches.
- On a fail: keep v7 and archive v8 as `v8_rejected`.

### Fairness and honesty (must stay in REPORT.md)
- The static adamw baseline stays the single-group recipe that was tuned for LR only. The extra tuning budget, about 216 more dev-seed runs, goes in the caveats as a tuning-budget asymmetry.
- State that `control_hparam_policy_v8` is the fair counterpart, and that the LLM adds nothing beyond adopting its anchor.
- Do not touch the GSM8K code, runs or generations.

## Keep fixed
- Do not rerun resource finding.
- Do not modify scoring/interface.md.
- Do not read or modify hidden scoring files.
- Keep the research question fixed.
- Keep fixed:
  - static baselines (sgd, adamw, lion, muon), with their tuned LRs, checkpoints and rows;
  - every existing `control_*` run;
  - splits, architecture, augmentation, label smoothing, batch size, schedule;
  - the 1080 / 448 step budgets, the agent LLM and `src/cifar_predict.py`;
  - all GSM8K artifacts.
- Make no decision on test data. Every gate uses the 5k validation split carved from train.
- The compute invariant applies: the login node does orchestration only, and all result-changing work runs in Slurm via the dsi-slurm-native skill.

## Expected artifacts to update
- Code:
  - `src/cifar_experiment.py`: the `SCREEN8_*` and `GUARD8_*` constants, `--stage screen8` and `promote8`, the `agentic_v8` and `control_hparam_policy_v8` methods;
  - `src/agent.py`: `version="v8"` anchors;
  - `src/optim_lib.py` only if the lr_mult plumbing for the main group needs it.
- Results:
  - `results/cifar10_hparam_screen_v7.jsonl`, with appended `screen="v8"` rows;
  - `results/cifar10_runs.jsonl`;
  - `results/v1_agentic_archive.jsonl`.
- Only if promoted:
  - `results/ckpt/cifar10_agentic_s{0..4}.pt` and `results/ckpt/cifar10_control_hparam_policy_v8_s{0..4}.pt`, which add 5 inodes;
  - `results/logs/cifar10_agentic_s*_decisions.jsonl` and the control logs;
  - `results/scoring_manifest.json`.
- Reporting: `results/analysis.json`, the CIFAR figures, and REPORT.md (a new §0 for v8: screen tables, rule outcome, guard and caveats).
- `dsi-slurm-artifacts/<JOB_ID>/` for each job.

## Success expectation
- **Target.** Raise the bottleneck `cifar10_gain_over_best_static` from +0.0023 to ≥ +0.003. Also raise `cifar10_agentic_test_accuracy` from 0.93398 toward 0.935.
- **What the screen needs.** On test, val gains have transferred at about half their size. A val gain over G of about +0.15 to +0.25 pp from the extended wd/lr would therefore give about +0.08 to +0.12 pp on test, which is enough to close the 0.07 pp gap.
- **Basis.** The monotone wd trend (×4 → ×6 → ×8), with no shrinkage on fresh seeds, makes some gain past ×8 plausible. Policy K brackets the optimum in case the gain turns over.
- **Downside protection.** If the screen or the guard fails, the canonical v7 checkpoints stay in place. The score stays at the current 0.0023 / 0.93398, and `gsm8k_gain_over_best_static` is unaffected either way.
