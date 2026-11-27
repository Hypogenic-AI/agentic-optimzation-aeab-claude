# AutoResearch Proposal

## Target
Experiment-stage modification only.

## Previous attempts from this node
None. This is attempt 1 from parent node `961c6de`. The scored state of that node:

- **`cifar10_gain_over_best_static` = −0.0064 (the bottleneck).** Agentic scores 0.9253; the best static method is `adamw` at 0.9317, and `muon` scores 0.9261.
- **`cifar10_agentic_test_accuracy` = 0.9253.**
- **`gsm8k_gain_over_best_static` = −0.0200.** Agentic scores 0.3538; the best static method is `lion` at 0.3738.
- **Validity errors:** none.

The REPORT and the decision logs identify three failure modes of the current agent:

1. **CIFAR.** It always starts with Muon. In 3 of 5 seeds it switches Muon→AdamW at step 135 and throws away the optimizer state. Muon is worse than AdamW on held-out data.
2. **GSM8K.** It explores early, with 2.3 family switches per run. Each switch resets state and re-warms on a 448-step budget. It reacts to a 100-question validation EM whose noise (SE ≈ ±5 pp) is larger than the effects it chases.
3. **GSM8K.** SFT itself lowers validation EM: the base model scores 0.583, and every SFT run scores ≤ 0.563. Neither the agent nor any static method can act on this, because the agent cannot keep, return to or stop at a better earlier checkpoint.

## Proposed modification
**Implement "Agent v2": a checkpoint-aware, noise-aware and state-preserving controller.** Re-run only the `agentic` runs on both tasks, plus two new `control_` attribution runs. The research question, tasks, budgets, static baselines and their checkpoints/generations all stay unchanged. Do **not** re-run the static methods; reuse their existing artifacts.

Change `src/agent.py`, `src/optim_lib.py`, `src/cifar_experiment.py` and `src/gsm8k_experiment.py` as follows.

1. **Checkpoint snapshots and a final-model selection action.** This is the main lever, and it is what "an agent that sees checkpoints" can do and a static optimizer cannot.
   - At every decision point, keep an in-memory (CPU) snapshot of the model weights. GSM8K includes the **step-0 base model** as a snapshot.
   - Add the actions:
     - `rollback`: restore the weights of a named earlier snapshot and continue from it with a fresh optimizer. The steps already spent stay counted.
     - `stop`: end training now. `optimizer_steps` records the steps actually taken, which is ≤ the static budget and therefore allowed.
   - At the end, the agent makes one final `select` decision. It picks which snapshot becomes the submitted model, based only on train-carved validation, and gives a reason.
   - Log every one of these decisions in the decision log, using the existing schema fields `step`, `optimizer` and `action`.
   - Do not write snapshots to disk. The inode quota is tight; keep one final checkpoint per run.

2. **Agent-triggered tail weight averaging (CIFAR and GSM8K).**
   - Add an action `start_average`. From that step on, keep a uniform running average of the weights.
   - The averaged model becomes one extra candidate for the final `select`, which the agent judges on validation.
   - This uses no optimizer steps. For CIFAR, the averaged model's BatchNorm statistics must be recomputed with forward passes over the train split; these are not optimizer steps.

3. **Switch discipline and state preservation.**
   - Add a minimum dwell of 2 decision intervals before any family switch.
   - Allow a switch only if the observation shows a validation gap larger than 2× its reported standard error.
   - When switching between AdamW and Muon, carry the first and second moments of the parameters that both families manage with AdamW (Muon's auxiliary AdamW groups). Carry the momentum buffer into Muon/SGD where the shapes match.
   - Reduce the re-warmup from 20 steps to 5.

4. **Noise-aware observations.**
   - GSM8K: evaluate EM on all 300 validation questions at each decision point instead of 100. Show the mean ± SE and the step-0 base-model EM as a reference, labelled "is training helping?".
   - CIFAR: show validation accuracy ± SE on the full 5k split.
   - Rewrite the tuning table in the prompt as "mean ± SE" so that the agent stops reading 0.0003 differences as signal.

5. **Two honest attribution controls.** These are non-static, so they are named `control_*`, and they use the same seeds and budget as the agent:
   - `control_snapshot_select`: AdamW static training plus the same snapshot/average/select mechanism, driven by a fixed rule (choose the best validation candidate). No LLM.
   - `control_random_switch`: keep the existing runs unchanged.

   These let REPORT.md separate the gain due to the agent's reasoning from the gain due to the checkpoint mechanism, which keeps H3 answerable.

**Compute.** Every training, generation, smoke-test and evaluation step must run in Slurm jobs. Before submitting, read `.claude/skills/dsi-slurm-native/SKILL.md` and follow it: `sbatch` from the workspace, 1 GPU per job, `--requeue`, with Slurm logs and `job.json` under `dsi-slurm-artifacts/<JOB_ID>/`. The login node is only for editing code, submitting jobs and writing reports.

Plan:
- One short smoke job: 1 CIFAR agentic seed with a reduced step count, and a GSM8K agentic run of a few steps. Check that the decision log, the snapshot/rollback logic and the `optimizer_steps` accounting are correct.
- Then the full jobs:
  - CIFAR: agentic ×5 seeds and `control_snapshot_select` ×5 seeds, about 25 min.
  - GSM8K: agentic ×3 seeds and `control_snapshot_select` ×2 seeds, including 1,319-question greedy test generation from each selected model.
  - The GSM8K runs can be split across 2–3 parallel worker jobs, as before.

If DSI Slurm access or the configuration is unavailable, stop and report that blocker. Do not switch backend.

**Fairness invariants to keep, and to state in the report.**
- `optimizer_steps` for agentic runs is ≤ 1080 (CIFAR) and ≤ 448 (GSM8K), and includes any steps taken before a rollback.
- All selection uses only train-carved validation. Test data is never touched for any decision.
- Static runs remain single-family and use their tuned LR.

## Keep fixed
- Do not rerun resource finding.
- Do not modify scoring/interface.md.
- Do not read or modify hidden scoring files.
- Keep the research question fixed.
- Keep the static baselines (`sgd`, `adamw`, `lion`, `muon`), their tuned LRs, their checkpoints and generations, the data splits, the architectures, the batch sizes, the step budgets and the agent LLM (local Qwen2.5-7B-Instruct) unchanged.
- Keep the method name `agentic` and the manifest schema. New adaptive methods must use the `control_` prefix.

## Expected artifacts to update
- `src/agent.py`: new actions (`rollback`, `stop`, `start_average`, `select`), dwell/SE gating, and the prompt rewrite with SE values and the base-model reference.
- `src/optim_lib.py`: state carry-over on switch, and a shorter re-warmup.
- `src/cifar_experiment.py` and `src/gsm8k_experiment.py`: in-memory snapshots, running weight average, BatchNorm recalibration (CIFAR), full 300-question validation EM at decision points (GSM8K), the actual-steps accounting, and the new `control_snapshot_select` method.
- `results/ckpt/cifar10_agentic_s{0..4}.pt` (overwrite) and `results/ckpt/cifar10_control_snapshot_select_s{0..4}.pt`. These must remain loadable by the unchanged `src/cifar_predict.py`. If averaging changes the state-dict format, update `predict_logits` to match.
- `results/gsm8k/agentic_s{0..2}.jsonl` (overwrite) and `results/gsm8k/control_snapshot_select_s{0,1}.jsonl`.
- `results/logs/*agentic*_decisions.jsonl` (overwrite) and the control decision logs.
- `results/cifar10_runs.jsonl`, `results/gsm8k_runs.jsonl` and `results/analysis.json`, via `src/analyze.py`.
- `results/scoring_manifest.json`, via `src/build_manifest.py`, with accurate per-run `optimizer_steps`.
- `figures/*agent_traces*.png`.
- REPORT.md: v2 results, the attribution comparison against `control_snapshot_select`, and how often each action was used. Keep v1 agent results documented as a prior variant.

## Success expectation
- **`gsm8k_gain_over_best_static`** (currently −0.020) is the property most likely to improve.
  - Static SFT moves the model away from a stronger initialization: base validation EM is 0.583, while SFT runs score ≤ 0.563.
  - An agent that can see that "training is not helping", and then `stop`, `rollback` to the base snapshot or select an earlier or averaged snapshot, should match or exceed every static SFT run. It also removes the early-switch losses.
  - A positive gain is plausible if the base-model advantage carries over to test.
- **`cifar10_gain_over_best_static`** (bottleneck, currently −0.0064) and **`cifar10_agentic_test_accuracy`** (currently 0.9253):
  - Dwell gating and state carry-over remove the Muon→AdamW reset losses. This should bring agentic up to at least the AdamW/Muon level, about 0.926–0.932.
  - An agent-triggered tail average with BatchNorm recalibration, selected on validation, gives a modest extra chance of a small positive gain over the best static method.
  - Reaching the CIFAR targets is uncertain. The realistic expectation is that the gap closes from −0.64 pp to roughly 0 ± 0.3 pp.
- **Validity.** No property should become invalid. Steps stay within budget, all required methods and seeds remain, and the decision logs are non-empty.
- **Honest reporting.** REPORT.md will show, through `control_snapshot_select`, whether any gain comes from the LLM's reasoning or only from the checkpoint mechanism.
