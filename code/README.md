# Cloned Repositories (6)

All are shallow clones (`--depth 1`). None were user-specified; they were selected from the literature search.

## 1. interactive-training (Interactive Training 2)
- URL: https://github.com/yuntian-group/interactive-training  (paper: arXiv 2510.02297, 2607.18314)
- Location: `code/interactive-training/`
- Purpose: a control plane for steering live training runs. Training code registers typed knobs and actions with a `TrainingSession`, and changes are applied at explicit control points. It also includes an optional plan/act/reflect `LLMAgent` (an OpenAI-compatible client, so a local vLLM/OpenAI-style server works).
- Key files:
  - `src/interactive_training/core/` (session, knobs, actions, checkpoints)
  - `src/interactive_training/agents/agent.py` (LLMAgent, OpenAIClient, prompts)
  - `src/interactive_training/recipes/optimizer.py` (an optimizer control surface)
  - `examples/muon_gpt.py`: an LLM babysitting Muon versus fixed Muon and an AdamW reference, with a 3-seed protocol. This is the closest existing experiment to our hypothesis.
  - `examples/layerwise_lr_gpt.py`, `examples/rlvr_grpo_countdown.py` (post-training with GRPO).
- Notes:
  - The README recommends tag `v2.0.2`; our clone is the default branch.
  - The agent needs an OpenAI-compatible endpoint, and **no external API key is set in this environment**. Use a local server (e.g. vLLM serving `models/Qwen2.5-7B-Instruct`), or reuse only the prompt and knob design.
  - Not run here: the login node has no GPU, and running anything heavy there is against cluster policy.

## 2. ai-training-manager
- URL: https://github.com/NikAdvani16/AI-Training-Manager  (arXiv 2606.29871)
- Location: `code/ai-training-manager/`
- Purpose: a two-stage, bounded LLM training manager. Stage 1 assesses the regime and decides on an intervention; stage 2 compiles it into a structured action. A deterministic verifier then checks it against the allowed actions.
- Key files:
  - `manager.py` (`TrainingRecipe`, `allowed_actions`, the verifier, `openai_chat_json`)
  - `prompts/` (stage1/stage2 examples)
  - `run_experiment.py`, `configs/`
  - `env.py` (the PPO reacher environment)
- Use for: the bounded action-space design (multiplier choices, value lists, always allowing no action) and prompt templates.

## 3. cifar10-airbench
- URL: https://github.com/KellerJordan/cifar10-airbench  (arXiv 2404.00498)
- Location: `code/cifar10-airbench/`
- Purpose: very fast CIFAR-10 training. `airbench94_muon.py` reaches 94% in about 3 s on an A100 using Muon, and `airbench96_faster.py` reaches 96% in about 27 s. Each script is self-contained, with its own `CifarNet`, a GPU data loader (`CifarLoader`), `Muon`, and `evaluate` with test-time augmentation.
- Use for: a fast vision workload, so that many seeds, baselines and agent decision points fit the budget. The SGD/Nesterov and Muon parameter groups are already split. Swap the optimizer per phase to build the agent's action menu.
- Notes:
  - It downloads CIFAR through torchvision into `cifar10/`. Our HF copy is in `datasets/cifar10`; convert it to tensors, or let torchvision download, which is only a few files.
  - The `legacy/` folder holds the paper versions (airbench94/95/96 with SGD).

## 4. muon
- URL: https://github.com/KellerJordan/Muon
- Location: `code/muon/` (`muon.py`)
- Purpose: the reference Muon implementation, including `MuonWithAuxAdam` for mixed parameter groups: Muon on hidden 2-D weights, AdamW on embeddings, head and gains. Install with `pip install git+https://github.com/KellerJordan/Muon`, or import the file directly.

## 5. schedule_free
- URL: https://github.com/facebookresearch/schedule_free
- Location: `code/schedule_free/`
- Purpose: `SGDScheduleFree` and `AdamWScheduleFree`, strong static baselines that need no schedule (`pip install schedulefree`). Note that these must be switched between `.train()` and `.eval()` modes.

## 6. pytorch_optimizer
- URL: https://github.com/kozistr/pytorch_optimizer
- Location: `code/pytorch_optimizer/`
- Purpose: more than 100 optimizers (Lion, SOAP, Shampoo, Adan, Sophia, Prodigy, LAMB, …) and schedulers behind a single API (`pip install pytorch_optimizer`; `load_optimizer('lion')`). This is the easiest way to fill the agent's optimizer menu.

**Note (experiment_runner):** to relieve the project inode quota, `pytorch_optimizer/`, `interactive-training/` and `schedule_free/` were packed losslessly into `<name>.tar`. Restore with `tar -xf <name>.tar`.

**Note (experiment_runner, 2026-11-26):** the project inode quota on `/net/spaces` was exhausted, which blocked Slurm log creation. `pytorch_optimizer/`, `interactive-training/` and `schedule_free/` were not used by the experiments, so they were moved, unchanged and verified with `diff -r`, to `/home/chenhao/neurico_archive/agentic_optimzation_3d982ca3/code/`. Re-clone them from the URLs above, or copy them back.
