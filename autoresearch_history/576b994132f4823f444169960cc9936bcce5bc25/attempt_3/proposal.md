# AutoResearch Proposal

## Target
Experiment-stage modification only.

## Previous attempts from this node
Both earlier attempts from parent `576b994` were rejected with scores identical to the parent. In both, the pre-registered screen hit STOP, so the v7 checkpoints stayed canonical.

- `cifar10_agentic_test_accuracy` 0.93398 (target 0.935).
- `cifar10_gain_over_best_static` +0.0023 (target 0.003). This is the **bottleneck**; best static = adamw at 0.93168.
- `gsm8k_gain_over_best_static` +0.077 (satisfied).

**attempt_1 (v8, child `5e58707`).** Extended constant per-group lr/wd around policy G (main lr ×1, wd ×8 = 0.8; normbias wd 0, lr ×2).
- Result vs G on argmax val (T21):
  - wd ×12: −0.07 pp; ×16: −0.11 pp; ×24: −0.41 pp.
  - lr ×0.7 with wd ×16: −0.16 pp on fresh seeds.
  - lr ×1.4: −0.12 pp.
- **Conclusion:** G is a local optimum in constant lr/wd.

**attempt_2 (v9, child `eaf1c18`).** Screened AdamW betas and within-run wd/lr schedules (T24).
- B3, betas (0.85, 0.95): +0.147 pp (z 3.3) in discovery, shrank to +0.076 pp (z 1.2, 12/24 seeds) on fresh seeds.
- LR tilt: +0.07 → +0.02 pp.
- β2 0.95 or 0.999: about 0.
- Front- or back-loaded wd: −0.06 to −0.08 pp.
- **Conclusion:** G is also a local optimum for betas and simple lr/wd schedules. Best-of-6 discovery gains roughly halve on fresh seeds, so n = 24 confirmation is too weak against selection bias.

**Facts carried forward:**
- A no-LLM screen run takes about 11 s on one GPU, so the whole pipeline fits in one job (T20).
- The v8 and v9 code is **not** in this parent. It still exists as git objects in the rejected commits `5e58707` and `eaf1c18`. Port what you need with `git show eaf1c18:src/...`:
  - the parameterized `screen9_*` stages;
  - `env.anchor_at(step)` step-dependent anchors;
  - `scripts/v9_job.sbatch`;
  - `scripts/v9_unit_checks.py` with cudnn-deterministic bit-identity (T25).
- User direction (T27/T28): the in-training decisions must matter, and this must be shown with a frozen-mid-run-actions ablation.

**Do not retry:**
- lr, wd, betas or wd/lr schedules around G;
- averaging, lookahead or EMA variants (T8);
- family switching;
- free-form LLM tuning.

## Proposed modification
**Agent v10: a late-phase, mid-training switch of the update rule to sharpness-aware AdamW (SAM-AdamW).** This adds an optimizer intervention on a new axis: the geometry of the update, not lr, wd or β.

The controller keeps policy G from step 0. At a decision point in the second half of the run, it turns on SAM. Each optimizer step then uses an ascent-perturbed gradient. The optimizer step count stays at 1080.

Why this axis:
- Late-phase SAM is known to recover most of full SAM's generalization gain when applied only near the end of training.
- It is a genuinely mid-run intervention, which matches T27/T28.
- The existing `control_hparam_policy_v7` (identical pipeline, no mid-run change) is exactly the frozen-actions ablation the user asked for.

**Compute invariant.** All work runs in Slurm. Read `.claude/skills/dsi-slurm-native/SKILL.md` and follow it.
- The login node only edits code and submits or monitors jobs. No unit checks, smoke tests, screens, training or evaluation run there.
- Jobs write their logs and `job.json` under `dsi-slurm-artifacts/<JOB_ID>/`.
- Submit with `--exclude=j004-ds,j002-ds`.
- Use **one** 1-GPU job (`scripts/v10_job.sbatch`, modelled on v9's) with `set -e` and `--requeue`, resumable by row. Its stages, in order: unit check → integrity → smoke → screen → full runs → promote.

### 1. `src/optim_lib.py`: SAM wrapper, off by default
- Add `sam_rho` state, plus a helper `sam_step(model, opt, loss_fn, batch, rho)` that does:
  1. Run the first forward/backward pass.
  2. Perturb the params: e = rho · g / (‖g‖₂ + 1e-12), with the norm taken over all trainable params.
  3. Run the second forward/backward pass at w + e.
  4. Restore w.
  5. Call `opt.step()` with the second gradient. This is the only optimizer update, so `optimizer_steps` counts it once.
- **Freeze the BN running statistics during the perturbed pass.** Save and restore the buffers, or set momentum to 0 for that pass. The stored running stats must come only from the unperturbed forward pass.
- Gradients are unscaled bf16-autocast grads, the same as the current loop.
- **Unit check (inside the job).** With `sam_rho = 0`, or SAM never switched on:
  - static AdamW seed 0 must be bit-identical to the pre-change code over all 1080 steps (val and weights);
  - so must the v7 policy-G path.
  
  Use `torch.backends.cudnn.deterministic = True` and `benchmark = False` (T25).

### 2. `src/cifar_experiment.py`: `--stage screen10` (validation only, no checkpoints, no test)
Use the same setup as the v7/v9 screens: `HparamPolicyController`, AdamW with `split_normbias=True`, policy G throughout, 1080 steps, the unchanged schedule, the v3 candidate set and argmax select. Add one new knob, `sam_rho` with an onset step that snaps to a 135-step decision point.

Before submitting, pre-register these constants as `SCREEN10_*`:

| name | SAM onset step | rho | extra gradient evaluations |
|---|---|---|---|
| G | never | — | 0 (reference = v7) |
| S1 | 540 | 0.05 | +50% |
| S2 | 540 | 0.10 | +50% |
| S3 | 540 | 0.20 | +50% |
| S4 | 810 | 0.10 | +25% |
| S5 | 810 | 0.20 | +25% |

The compute cap is pre-registered: there is no full-run SAM, and extra gradient evaluations are ≤ +50%.

**Seeds and sample size.** Use larger samples, because of the T24 shrinkage.
- Discovery: seeds **700–731** (n = 32).
- Confirmation: fresh seeds **800–847** (n = 48), for G plus the top 2 non-G policies by discovery.
- Never use 0–4, 100–223, 300–423 or 500–623.

**Metric.** The paired difference vs G of the argmax-candidate val acc. Also report:
- the final-weights gain;
- the gain of each fixed candidate (`step_1080`, `ema_0.99`);
- the wall time per run.

**Winner.** The best confirmation policy, provided that:
- its gain vs G is ≥ **+0.15 pp**,
- gain / paired SE is ≥ 2.5, and
- it is positive in ≥ 29 / 48 seeds.

**No winner:** STOP. Keep v7 and leave the canonical checkpoints untouched. Write up the null.

**Records.** Append rows to `results/cifar10_hparam_screen_v7.jsonl` with `screen="v10"` and `kind="run10"`; do not create new files (inode quota). The total is about 192 + 144 runs at about 13 s each, roughly 1.2 h.

### 3. `src/agent.py` / `CifarEnv`: agent v10 (only if the screen passes)
- `version="v10"` uses the v7 mechanics plus step-dependent anchors (port `anchor_at` from `eaf1c18`). The anchor for `sam_rho` is 0 before the winner's onset and the winner's rho from the onset on.
- **New LLM knob:** `sam_mult` ∈ {0, 0.5, 1, 2}, in anchored units, where 1 is the screened rho at that step.
  - It is only accepted at decision points with step ≥ 540. Earlier requests become `keep` and are logged as blocked.
  - The prompt shows the v10 screen table in anchored units.
  - At the onset decision point, the prompt states explicitly that SAM turns on now under the default.
- A rollback restores that snapshot's `sam_rho`.
- Log the absolute `sam_rho` and the cumulative `grad_evals` in every decision record.
- Add `control_hparam_policy_v10`: the same winner schedule as a fixed rule, with the same candidates and argmax select.
- **Ablation (T27).**
  - The frozen-mid-run-actions pipeline is the existing `control_hparam_policy_v7`. Compare v10 against it per seed on val.
  - Also report how often the LLM deviated from ×1. Bit-identity with `control_hparam_policy_v10` must be stated plainly if it holds.

### 4. Integrity check, full runs and promotion (`--stage integrity`, then `promote10`)
1. **Integrity first (T19/T26).** The on-disk `results/ckpt/cifar10_agentic_s*.pt` should be v7: val 0.9326 / 0.9390 / 0.9308 / 0.9362 / 0.9340. If they are not, use the measured on-disk val as the reference and report the mismatch.
2. **Full runs.** Train `agentic_v10` (with the LLM) and `control_hparam_policy_v10` on seeds 0–4. Write checkpoints to temporary names only.
3. **Guard (pre-registered, `GUARD10_*`).** Promote only if:
   - the mean val of v10's submitted checkpoints is ≥ the mean on-disk val + **0.0010**, **and**
   - v10's val is ≥ the on-disk val in ≥ **4 / 5** seeds.
4. **On a pass:**
   - move the checkpoints and decision logs to the canonical names;
   - archive the v7 agentic rows in `results/v1_agentic_archive.jsonl` as `agent_version="v7"`;
   - add the `control_hparam_policy_v10` rows and checkpoints;
   - rebuild the manifest, with every CIFAR run at `optimizer_steps` = 1080;
   - run the integrity check again and confirm 0 mismatches;
   - regenerate `results/analysis.json` and the figures.
5. **On a fail:** keep v7 and archive the v10 rows as `v10_rejected`.
6. **Either way:** record the checkpoint mtimes and job IDs in REPORT.md (T26).

### Honesty requirements (REPORT.md: a new §0 for v10)
Include:
- the screen tables and rule outcome;
- the guard result;
- the v8 and v9 nulls, stated briefly.

**Disclose the compute asymmetry explicitly.** SAM keeps `optimizer_steps` = 1080, which is the scored budget, but it uses up to 1.5× gradient evaluations. Report `grad_evals` per run. A static AdamW+SAM baseline was not run, so part of any gain would also be available to a static recipe with equal gradient compute. State that `control_hparam_policy_v10` is the fair counterpart, and give the LLM's actual contribution.

Keep the existing caveats:
- the tuning-budget asymmetry;
- the static adamw baseline stays the single-group recipe tuned for LR only.

## Keep fixed
- Do not rerun resource finding.
- Do not modify scoring/interface.md.
- Do not read or modify hidden scoring files.
- Keep the research question fixed.
- Keep the static baselines (sgd, adamw, lion, muon): their tuned LRs, checkpoints and rows. Do **not** add any new non-`control_` method name.
- Keep every existing `control_*` run, checkpoint and log.
- Keep the splits (45k train / 5k val carved from train), architecture, augmentation, label smoothing, batch size and global schedule.
- Keep the 1080 / 448 optimizer-step budgets, the agent LLM and `src/cifar_predict.py`.
- Keep all GSM8K code, runs, generations and logs.
- Make no decision on test data.
- All result-changing work runs in Slurm via the dsi-slurm-native skill.

## Expected artifacts to update
- **Code:**
  - `src/optim_lib.py`: the SAM helper, with the default path bit-identical;
  - `src/cifar_experiment.py`: `SCREEN10_*` and `GUARD10_*`, `--stage screen10` and `promote10`, the `agentic_v10` and `control_hparam_policy_v10` methods, and the `--stage integrity` port if missing;
  - `src/agent.py`: `version="v10"`, `sam_mult` and `anchor_at`.
- **Scripts:** `scripts/v10_job.sbatch`, `scripts/v10_unit_checks.py`, and `dsi-slurm-artifacts/<JOB_ID>/`.
- **Results:**
  - `results/cifar10_hparam_screen_v7.jsonl` (appended `screen="v10"` rows);
  - `results/cifar10_runs.jsonl`;
  - `results/v1_agentic_archive.jsonl`.
- **Only if promoted:**
  - `results/ckpt/cifar10_agentic_s{0..4}.pt` and `results/ckpt/cifar10_control_hparam_policy_v10_s{0..4}.pt`;
  - the matching decision logs;
  - `results/scoring_manifest.json`;
  - `results/analysis.json` and the CIFAR figures.
- **REPORT.md:** the v10 section.

## Success expectation
- **Goal.** Raise the bottleneck `cifar10_gain_over_best_static` from +0.0023 to ≥ +0.003, and `cifar10_agentic_test_accuracy` from 0.93398 to ≥ 0.935. The static adamw mean (0.93168) is unchanged, so the agentic checkpoints need about +0.07 to +0.10 pp more on test.
- **Required val gain.** Val gains have transferred to test at about half their size, and the winner rule requires ≥ +0.15 pp confirmed val gain over G on n = 48 fresh seeds. That implies about +0.07 to +0.10 pp on test.
- **Why SAM might deliver it.** Late-phase SAM acts on flatness and generalization, not on the lr/wd/β levels that v8 and v9 showed are saturated. Generalization gains, rather than fit gains, are also the kind most likely to survive the val→test transfer.
- **If the screen or guard fails,** v7 stays canonical and the scores are unchanged. The report then gains a third, independent null, on update geometry.
- **GSM8K.** `gsm8k_gain_over_best_static` is unaffected either way.
