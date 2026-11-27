# AutoResearch Proposal

## Target
Experiment-stage modification only.

## Previous attempts from this node
There are no earlier attempts from parent node `a7a96e3`; `attempt_history` is empty. This node is the result of agent v3, whose state is:

- **Agent v3 design.** The final `select` is anchored on the validation argmax. Free shadow-EMA candidates are kept (decays 0.99, 0.995 and 0.998), each with BN recalibration, and the prompt carries a stop hint.
- **Public scores.**
  - `gsm8k_gain_over_best_static` = 0.077, target 0.02. **Satisfied.** The agent submits the step-0 base model.
  - `cifar10_agentic_test_accuracy` = 0.93272, target 0.935. Gap −0.0023.
  - `cifar10_gain_over_best_static` = +0.00104, target 0.003. Gap −0.0020. **This is the bottleneck.**
- **CIFAR comparison.**
  - Best static method: `adamw`, 0.93168 ± 0.0011.
  - `control_snapshot_select`: 0.93214.
  - Every agentic seed trains AdamW ×1 for the full budget and submits `ema_0.99` or the final weights.
- **What is exhausted.** The EMA/selection mechanism is worth only about +0.1 pp. Longer EMAs (0.995, 0.998) and an early uniform average are worse than the final weights (whiteboard T6). Another +0.2 pp on test has to come from a better *training trajectory*, not from better selection among the same trajectory's snapshots.

## Proposed modification
**Give the CIFAR agent a new optimizer-level action, `lookahead`, and nudge it to switch this on for the second half of training.** `lookahead` is an airbench-style pull-back that periodically resets the AdamW fast weights onto a slow EMA of themselves. Do not change GSM8K.

Background: airbench, whose CifarNet architecture we already use, gets a reliable gain in short-budget training from a Lookahead/EMA that *feeds back* into the trajectory. Our current shadow EMAs are passive: they never influence the weights being trained, so they can only be selected at the end. Lookahead is a wrapper around the base optimizer and changes the trajectory itself. That makes it an "optimizer hyperparameter the agent chooses during training", which is squarely within the research question. A static baseline does not get it unless the agent enables it.

Implementation steps for comment mode:

1. **`src/optim_lib.py`: add a Lookahead wrapper.** It wraps the current base optimizer.
   - Every `k = 5` optimizer steps, after `opt.step()`:
     - `slow = slow + α_t · (fast − slow)`;
     - then `fast ← slow`, for parameters and also for BN running buffers, as airbench does.
   - Use an airbench-like schedule for α. Airbench uses `ema decay = 0.95**5`, raised to an increasing power as training ends; anneal the effective decay toward 1.0 over the final 10% of training.
   - The wrapper must not call `opt.step()` itself and must add **no optimizer steps**, so `optimizer_steps` stays exactly 1080. Pulling weights back is a parameter copy, not an update.
   - Keep the base optimizer's state, including AdamW moments, untouched when lookahead is enabled or disabled.
2. **`src/agent.py` and `src/cifar_experiment.py`: expose the action.**
   - Add `"lookahead": "on" | "off"` to the decision JSON. It is valid at any decision point and goes through the existing parse/validate path; unparseable output means no change.
   - Log `lookahead` in each decision record, alongside the existing `step`, `optimizer` and `action`. When it toggles, set `action` to `"set_lookahead"`.
   - **Prompt text.** Add one menu line: *"lookahead: periodically pulls the weights back to a slow average of recent weights; costs no optimizer steps; known to improve final accuracy in short CIFAR runs when enabled from roughly the middle of training onward."*
   - **Observation.** Add a line comparing the passive `ema_0.99` validation accuracy with the current weights, using paired SE. If the EMA is ahead, the agent has evidence that pulling back would help.
   - Keep all existing gates, the argmax-anchored select, the free EMA candidates and BN recalibration. The final weights (with lookahead on, these are the slow weights) remain a candidate. Validation argmax still decides what is submitted.
3. **Pilot first, on train-carved validation only, inside Slurm.** Use one job and development seeds that are **not** 0–4 (for example 100–102).
   - Run `smoketest_scripted` or a scripted variant that turns lookahead on at step 540 (the halfway decision point), and compare it with plain AdamW ×1 on the 5k validation split.
   - Also check that the checkpoint loads through `src/cifar_predict.py` on CPU and CUDA, with keys and shapes identical to the static checkpoints.
   - If the pilot's mean val gain is clearly negative, try enabling at step 270 with `k = 5` before the full run. Do not iterate further.
   - Never look at test.
   - Delete the smoke and pilot artifacts afterwards; inode headroom is small (whiteboard T2/T7).
4. **Full run: re-run only CIFAR `agentic`, seeds 0–4.**
   - First append the current v3 CIFAR agentic rows to `results/v1_agentic_archive.jsonl` with `agent_version="v3"`, and remove them from `results/cifar10_runs.jsonl`. Otherwise the script skips existing (method, seed) pairs (T2).
   - Overwrite `results/ckpt/cifar10_agentic_s{0..4}.pt` and `results/logs/cifar10_agentic_s*_decisions.jsonl`.
   - Rebuild `results/scoring_manifest.json` with `src/build_manifest.py`. `optimizer_steps` must equal 1080.
5. **Optional, only if it fits in the same job:** add a fixed-rule `control_lookahead`, meaning AdamW ×1 with lookahead on from step 540 and no LLM, 5 seeds. It attributes the gain between the LLM's decision and the mechanism, as `control_snapshot_select` did. It is named `control_*`, so it is not a static baseline.

**Compute.**
- All pilots, smoke tests and full runs must run under Slurm. Read and follow `.claude/skills/dsi-slurm-native/SKILL.md`.
- Use `sbatch --exclude=j004-ds,j002-ds` (T1/T4), and write logs and `job.json` under `dsi-slurm-artifacts/<JOB_ID>/`. Use `scripts/record_final.sh <JOBID>` to rewrite `job.json` with the final job state.
- The login node is for submission and reporting only.

## Keep fixed
- Do not rerun resource finding.
- Do not modify scoring/interface.md.
- Do not read or modify hidden scoring files.
- Keep the research question fixed.
- Keep fixed:
  - all static baselines (sgd, adamw, lion, muon), their tuned LRs, checkpoints and generations;
  - all existing `control_*` runs;
  - data splits, architecture, augmentation, label smoothing, batch size and schedule;
  - the 1080 / 448 step budgets;
  - the agent LLM (local Qwen2.5-7B-Instruct);
  - `src/cifar_predict.py` behaviour (TTA and normalization), which is shared by all methods.
- Do not touch the GSM8K agentic runs or generations. That property is already satisfied.
- Do not use test data for any decision. Pilot seeds must not be 0–4.

## Expected artifacts to update
- `src/optim_lib.py`: Lookahead wrapper.
- `src/agent.py`: action, prompt and observation line, logging.
- `src/cifar_experiment.py`: wiring; the lookahead state is included in rollback/snapshot handling.
- `results/cifar10_runs.jsonl`: new agentic v4 rows. `results/v1_agentic_archive.jsonl`: archived v3 rows.
- `results/ckpt/cifar10_agentic_s{0..4}.pt` and `results/logs/cifar10_agentic_s{0..4}_decisions.jsonl`.
- `results/scoring_manifest.json` (rebuilt) and `results/analysis.json`, plus the CIFAR figures (`src/analyze.py`).
- `REPORT.md`: a new "Agent v4 (lookahead action)" section with validation-only numbers, how often lookahead was enabled, the pilot result, and attribution against `control_lookahead` if it was run.
- `dsi-slurm-artifacts/<JOB_ID>/` for each job.

## Success expectation
- **CIFAR properties.**
  - The new action changes the agentic CIFAR trajectory itself, not just the selection, so it should raise `cifar10_agentic_test_accuracy` above the current 0.93272.
  - The static AdamW mean (0.93168) is unchanged, so every gain passes directly into `cifar10_gain_over_best_static` (currently +0.00104, target 0.003).
  - A realistic outcome is +0.1 to +0.3 pp. This would close part or all of the 0.002 gap, and possibly reach 0.935 on `cifar10_agentic_test_accuracy`.
- **GSM8K.** `gsm8k_gain_over_best_static` stays at its current satisfied value, because nothing on GSM8K changes.
- **Downside protection.** Validation-argmax selection still includes the final weights and the EMA candidates. If lookahead does not help on validation, the submitted models should stay close to the v3 level.
- **Validity.** `optimizer_steps` stays at 1080, so the change carries no validity risk.
