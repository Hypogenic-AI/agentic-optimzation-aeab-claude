# AutoResearch Proposal

## Target
Experiment-stage modification only.

## Previous attempts from this node
None. `attempt_history` for parent node 7df7c67 is empty. The node itself (commit "AutoResearch candidate iteration 1") introduced agent v2: snapshots, rollback, stop, `start_average`, a final LLM `select`, switch gates and the `control_snapshot_select` control.

Public score for this node:
- `cifar10_agentic_test_accuracy` = 0.9321. Not satisfied.
- `cifar10_gain_over_best_static` = +0.0004 against adamw 0.9317. This is the bottleneck, and it is not satisfied.
- `gsm8k_gain_over_best_static` = −0.016. Agentic is at 0.358 and lion, the best static method, is at 0.374. Not satisfied.

The failures recorded in the public logs and the report:
- **GSM8K.** All 3 agent seeds rolled back to `step_0` but never chose `stop`. At the final `select` every seed submitted `step_384`, which was neither the best validation candidate nor the base model. The LLM's selection prompt says "differences smaller than 2 SE are noise", and the LLM used that to dismiss a base-model lead of 1.7–2.7 SE. The no-LLM `control_snapshot_select` uses the same mechanism but argmax-selects on validation. It submitted the base model, scoring 0.456 test EM, about +8 pp over every static method.
- **CIFAR.** Agent v2 chose AdamW ×1 and kept it in all 5 seeds. It never used `start_average`. In seed 2 it selected `step_945` over the better final weights, and its stated justification was factually wrong. The free candidates beyond the final weights are few and weak: a single uniform tail average, which the agent never started.

## Proposed modification
**Agent v3: a selection anchored on a validation argmax, plus a richer set of candidates that cost no optimizer steps. The LLM still drives training decisions.** All changes go in the shared driver `src/agent.py` (`run_v2`, `LLMControllerV2`, `build_select_prompt`, `build_user_prompt_v2`), with small environment hooks in `src/cifar_experiment.py` and `src/gsm8k_experiment.py`. Only the `agentic` method is re-run: 5 CIFAR seeds and 3 GSM8K seeds. Static runs and controls are left untouched.

1. **Final `select` defaults to the validation argmax, and the LLM must justify any override.**
   - Rank the candidates in the select prompt by validation metric, with the paired difference and SE relative to the top candidate. Mark the argmax as `DEFAULT`.
   - Replace the sentence "differences smaller than 2 SE are noise" with: "Submit the DEFAULT (highest validation metric) unless another candidate is ≥ 2 paired SE better on the metric. Being 'within noise' is not a reason to prefer a lower-scoring candidate."
   - Enforce this in code, in the same style as the existing gates. If the LLM picks a candidate that is not ≥ 2 paired SE better than the argmax, apply the argmax instead.
     - Log the requested pick and the applied pick separately, as `requested_select` and `selected`, with `select_gate` = applied or overridden. The choice is then still the agent's output, passed through a gate.
   - On ties, use the existing `best_candidate` tie-break: lower validation loss.
2. **A clearer `stop` signal.** When the "Is training helping?" verdict says the base model or an earlier snapshot is significantly better, add one line to the decision prompt: "If you roll back and training again degrades the metric, prefer `stop` — unused budget is not penalized." Leave the gates unchanged. Rollback, stop and `optimizer_steps` accounting stay exactly as in v2: every `opt.step()` counts, and the budget is ≤ 1080 / 448.
3. **More candidates that cost no optimizer steps (mainly to help CIFAR).**
   - From step 0, keep shadow EMAs of the weights at decays {0.99, 0.995, 0.998}. They are maintained in memory and use no optimizer steps.
   - A rollback resets them, the same way it already discards the average.
   - At the end, offer as `select` candidates:
     - each EMA, plus the existing uniform tail average if the agent started one;
     - on CIFAR, each of these with **BatchNorm recalibrated** using the existing recalibration routine, which runs forward passes only.
   - In the decision prompt, tell the agent that `start_average` is free and creates an extra candidate.
   - On GSM8K, memory may be tight: one fp32 EMA of 0.5B parameters is about 2 GB of CPU RAM. Keep a single EMA (0.995) there, or skip EMAs on GSM8K if RAM is limited. GSM8K's gain is expected to come from point 1.
   - All candidates are evaluated only on the train-carved validation split: 5k images on CIFAR, 300 questions on GSM8K.
4. **Write the submitted weights to the scored artifacts.**
   - CIFAR: write the selected weights, including BN buffers for EMA and average candidates, to `results/ckpt/cifar10_agentic_s{seed}.pt`. Check that `src/cifar_predict.py` loads them unchanged; the architecture and state-dict keys must be identical.
   - GSM8K: generate test-set outputs from the selected candidate. If it is `step_0`, this is the base model.
   - Every decision record keeps `step`, `optimizer` and `action`. The `select` record now also carries the gate fields.

**Execution.**
- All smoke tests, training and generation run under Slurm. Read and follow `.claude/skills/dsi-slurm-native/SKILL.md`, and write Slurm logs and `job.json` under `dsi-slurm-artifacts/<JOB_ID>/`. Nothing result-changing runs on the login node.
- Submit with `--exclude=j004-ds,j002-ds` (whiteboard tips T1 and T4).
- Order:
  1. A short `--smoke` job using `smoketest_scripted`, to check the EMA, BN-recalibration and select-gate paths. Delete the smoke artifacts afterwards to save inodes.
  2. One CIFAR job covering 5 agentic seeds.
  3. One or two GSM8K jobs covering 3 agentic seeds.
- Before re-running, move the current v2 agentic rows out of `results/cifar10_runs.jsonl`, `results/gsm8k_runs.jsonl` and `results/gsm8k_claims.jsonl` into the archive, tagged `agent_version="v2"`, so the runners do not skip those seeds (tip T2).
- Overwrite the agentic checkpoints, generation files and decision logs in place, so the file count stays the same.
- Rebuild `results/scoring_manifest.json` with `src/build_manifest.py`.

## Keep fixed
- Do not rerun resource finding.
- Do not modify scoring/interface.md.
- Do not read or modify hidden scoring files.
- Keep the research question fixed.
- Keep everything else fixed:
  - static baselines (`sgd`, `adamw`, `lion`, `muon`), their tuned LRs, checkpoints and generations;
  - all `control_*` runs;
  - data splits, architectures, schedules and the per-task step budgets (1080 / 448);
  - the agent LLM (local Qwen2.5-7B-Instruct), the optimizer menu and the switch, rollback and stop gates.
- The method name stays exactly `agentic`. Do not train extra seeds, and do not use the test split for any decision.

## Expected artifacts to update
- `src/agent.py`: select prompt and gate, EMA candidate support in `run_v2`, the stop-hint line, v3 version tag.
- `src/cifar_experiment.py` and `src/gsm8k_experiment.py`: environment hooks for EMA update, reset and load, plus BN recalibration of EMA candidates (CIFAR).
- `results/ckpt/cifar10_agentic_s{0..4}.pt`, `results/gsm8k/agentic_s{0..2}.jsonl`, `results/logs/{cifar10,gsm8k}_agentic_s*_decisions.jsonl`.
- `results/cifar10_runs.jsonl`, `results/gsm8k_runs.jsonl`, `results/gsm8k_claims.jsonl`, and the archive of the v2 agentic rows.
- `results/scoring_manifest.json`, `results/analysis.json`, and the agent-trace and final-metric figures.
- `REPORT.md`: a new "Agent v3" section giving validation numbers only, the applied vs requested selections, and EMA candidate usage. It must state honestly that any GSM8K gain comes from the agent declining to keep the fine-tuned weights (submitting the base snapshot), not from better optimization. It must also compare the agent against `control_snapshot_select` for H3.

## Success expectation
- **`gsm8k_gain_over_best_static`: the main expected improvement.**
  - The agent already rolls back to `step_0` in every seed. The base snapshot was the top validation candidate in the control's runs and was ahead of every agent candidate by 1.7–2.7 SE.
  - With argmax-anchored selection, the agent should submit the base snapshot in most seeds and land near the control's public test EM of about 0.456, against lion at 0.374.
  - That would move the gain from −0.016 to a clearly positive value, likely above +0.05. This would satisfy the property even if one seed picks a fine-tuned candidate.
- **`cifar10_gain_over_best_static` and `cifar10_agentic_test_accuracy`: modest, uncertain improvement.**
  - Argmax selection removes errors like the seed-2 `step_945` pick. Seed 2 scored 0.9300 on test, against about 0.932 for the other seeds.
  - BN-recalibrated EMA candidates offer the free gain that weight averaging usually gives.
  - Expected: agentic around 0.933–0.934, a gain over adamw (0.9317) of roughly +0.1 to +0.2 pp.
  - Reaching the full +0.3 pp and 0.935 is plausible but not assured. CIFAR may stay the bottleneck, and the report should say so plainly.
- **Validity.** `optimizer_steps` stays ≤ the static budget. The decision logs stay non-empty with the required fields, and the required methods and seed counts are unchanged. No validity errors are expected.
