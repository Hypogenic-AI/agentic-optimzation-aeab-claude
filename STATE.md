# Research State

- Current phase: `None`
- Pipeline completed: `True`

## Previous phases

resource_finder (succeeded), rule_maker (succeeded), experiment_runner (succeeded), scorer (succeeded)

## Current phase context

- Phase: `scorer`
- Status: `completed`
- Started: `2026-11-26T06:50:31.056668Z`

## Workspace check

- Root: `/net/spaces/scratch/chenhao/NeuriCo/workspaces/agentic_optimzation_20261126_024832_3d982ca3`
- Directory usable: `True`

## Output validation

- Valid: `True`
- Expected: `scoring/results.json`
- Missing: None
- Outside workspace: None

## Agent notes

<!-- NEURICO_AGENT_NOTES_START -->
### resource_finder
<!-- NEURICO_AGENT_NOTES_START:resource_finder -->
**Phase:** resource_finder — COMPLETE (2026-11-26).

**Done:**
- 22 papers in `papers/` (text in `papers/text/`; index in `papers/README.md`).
- 4 datasets in `datasets/`: CIFAR-10, CIFAR-100, Fashion-MNIST, GSM8K.
- 3 models in `models/`:
  - Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B are the post-training targets.
  - Qwen2.5-7B-Instruct is the local agent LLM.
- 6 repos in `code/`: interactive-training, ai-training-manager, cifar10-airbench, muon, schedule_free, pytorch_optimizer.
- Documentation: `literature_review.md`, `resources.md` (includes the direction scoring table).

**Key findings:**
- The closest prior work is LLMZero (2606.18388; an agent proposes checkpoint-resumed RL post-training hyperparameters via tree search) and Interactive Training 1/2 (2510.02297 and 2607.18314; an LLM babysits the LR, plus a Muon/AdamW example).
- No paper benchmarks an LLM agent switching *optimizer family* against **tuned** static optimizers on both vision and post-training. That is the gap we target.
- SWATS shows that the timing of an Adam→SGD switch matters.
- Fantastic Optimizers: compare at the end of the budget, with equal tuning for every optimizer.

**Directions kept (top 3):**
- D1: an LLM agent switching optimizer and LR at checkpoints on CIFAR-10/100.
- D2: the same protocol for SFT of Qwen2.5-0.5B or 1.5B on GSM8K.
- D3: controls (random-switch policy, SWATS or fixed switch, bandit/PBT, ablation of what the agent sees).
- Pruned: D4 GRPO RL, D5 broken-recipe recovery, D6 optimizer-code discovery, D7 learned optimizers, D8 per-layer optimizers. Reasons are in `resources.md`.

**Critical environment facts:**
1. **Inode quota.** The Lustre project quota allows 237,700 files and about 232k are used, leaving roughly 5.6k free. Avoid many small files, and keep checkpoints few and overwritten.
2. **`.venv` is a symlink** to `/home/chenhao/.neurico_venvs/agentic_optimzation_3d982ca3`, which is NFS and visible from compute nodes. To add packages, use `UV_CACHE_DIR=/home/chenhao/.cache/uv-neurico uv add --project . <pkg>`.
3. **torch 2.15+cu132:** CUDA was verified on an A100 node through Slurm.
4. **The login node has no GPU.** All training goes through sbatch, using the dsi-slurm-native skill and the `general` partition.
5. **No OpenAI or Anthropic API key** is in the environment. Use the local Qwen2.5-7B-Instruct as the agent (transformers or vLLM inside the job), and record this as a limitation.

**Next (experiment_runner):**
1. Build a fast CIFAR-10 harness (airbench CifarNet or ResNet-18) with a validation split carved from train.
2. Tune the static baselines (SGD-m, AdamW, Muon+AdamW, Lion) on an LR grid.
3. Implement the agent loop: K decision points, JSON action from a bounded menu, re-initialize optimizer state on a switch.
4. Run the controls from D3.
5. Use ≥3 seeds.
6. Then GSM8K SFT.

**Uncertainty:**
- A 7B local agent may reason poorly.
- The paper-finder service was down; the search was done manually.
<!-- NEURICO_AGENT_NOTES_END:resource_finder -->

### rule_maker
<!-- NEURICO_AGENT_NOTES_START:rule_maker -->
**Phase:** rule_maker, attempt 2. Complete (2026-11-26).

- **Restored files.** I restored `scoring/eval.py`, `scoring/targets.json` and `scoring/rule_maker_log.md` byte for byte from the attempt-1 transcript, and regenerated `data/.test/` (the official CIFAR-10 and GSM8K test splits).
- **Interface unchanged.** `scoring/interface.md` is the same file the runner already built against.
- **Properties:** `cifar10_agentic_test_accuracy`, `cifar10_gain_over_best_static`, `gsm8k_gain_over_best_static`.
- **Success rule:** `ALL_PROPERTIES_SATISFIED`.
- **Preflight:** run with the real `src/cifar_predict.py`, 9 real checkpoints and dummy GSM8K generations. It exited 0 in about 105 s on CPU with no errors. I removed the temporary files afterwards.
- **For the runner:** the scorer needs `results/scoring_manifest.json`. The runner must create it (for example with `build_manifest.py`).
<!-- NEURICO_AGENT_NOTES_END:rule_maker -->

### experiment_runner
<!-- NEURICO_AGENT_NOTES_START:experiment_runner -->
**Phase:** experiment_runner — COMPLETE (2026-11-26 ~07:00 UTC). All phases are done, and no Slurm jobs are running.

**Artifacts.**
- `results/scoring_manifest.json`, built by `src/build_manifest.py`.
  - CIFAR: 7 methods × 5 seeds, all at 1,080 steps.
  - GSM8K: 5 methods × 3 seeds plus `control_random_switch` × 2, all at 448 steps.
  - Every path in it was verified to exist.
- `src/cifar_predict.py` matches the interface.
- `REPORT.md`, `README.md`, `results/analysis.json`, `figures/*.png`.

**Findings (validation, carved from train).**
- CIFAR: agentic 0.9284 vs Muon 0.9300 / AdamW 0.9297, which is a tie (p = 0.17).
- GSM8K: agentic 0.493 vs AdamW / Muon 0.540, which is worse (p = 0.22). Agentic equals random switching.
- The base model without SFT (0.583) beats every fine-tuned model.
- The job-side test results point the same way. Following scoring mode, REPORT gives no test values.

**Fixes this session.**
- `analyze.py`: the tuning plot crashed on the `{"complete": true}` marker rows; it now skips them.
- The `job.json` files were updated with their final sacct states.

**Uncertainty / limitations.**
- The agent is a local 7B model, because no API key was available.
- The inode quota is nearly full (about 1.2k files free), so no further experiments were run.
- The ablation of what the agent observes was not run.
<!-- NEURICO_AGENT_NOTES_END:experiment_runner -->

### scorer
<!-- NEURICO_AGENT_NOTES_START:scorer -->
Update this section at the end of the `scorer` phase.
<!-- NEURICO_AGENT_NOTES_END:scorer -->

<!-- NEURICO_AGENT_NOTES_END -->
