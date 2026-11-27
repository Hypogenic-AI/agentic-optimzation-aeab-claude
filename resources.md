# Resources Catalog — Agentic Optimization

## Summary
This catalog covers the papers, datasets, models and code gathered for testing whether an LLM agent can beat strong static optimizers (AdamW, SGD and others). The agent sees the training state or checkpoints and chooses or switches the optimizer, and its hyperparameters, during training. It is tested on image classification and then LLM post-training.

## Papers
22 papers were downloaded. Details are in `papers/README.md`, and extracted text is in `papers/text/`.

| Title | Year | File | Key info |
|---|---|---|---|
| Interactive Training | 2025 | papers/2510.02297_interactive_training.pdf | An o4-mini agent halves or doubles the LR from log summaries. Only a recovery-from-bad-LR demo. |
| Interactive Training 2 | 2026 | papers/2607.18314_interactive_training2.pdf | A control plane with knobs and actions plus a plan/act/reflect agent; includes a Muon/AdamW example. |
| LLMZero | 2026 | papers/2606.18388_llmzero_adaptive_rl_posttraining.pdf | MCTS over checkpoint-resumed phases; an LLM proposer diagnoses the dynamics; GRPO; +6–15% relative over grid search. |
| AI Training Manager | 2026 | papers/2606.29871_ai_training_manager.pdf | A bounded two-stage LLM controller with a verifier; tested on induced failures. |
| AgentHPO | 2024 | papers/2402.01881_agenthpo.pdf | LLM HPO across trials. |
| LLMs for HPO | 2023 | papers/2312.04528_llms_for_hpo.pdf | LLM HPO roughly matches Bayesian optimization. |
| OPRO | 2023 | papers/2309.03409_llms_as_optimizers_opro.pdf | The LLM-as-optimizer meta-prompt. |
| SWATS (Adam→SGD) | 2017 | papers/1712.07628_swats_adam_to_sgd.pdf | Rule-based optimizer switch; the switch timing matters. |
| PBT | 2017 | papers/1711.09846_population_based_training.pdf | Adaptive HP schedules via a population. |
| RL LR control | 2017 | papers/1705.11159_rl_learning_rate_control.pdf | An RL learning-rate controller. |
| Hypergradient descent | 2017 | papers/1703.04782_hypergradient_descent.pdf | Online LR adaptation. |
| GANNO | 2023 | papers/2311.18598_ganno_agents_nn_optimisation.pdf | Multi-agent RL, layer-wise LR. |
| SOLAR | 2026 | papers/2609.34681_solar_online_lr_scheduler.pdf | Bounded residual LR control anchored to a base schedule. |
| VeLO | 2022 | papers/2211.09760_velo_learned_optimizer.pdf | A learned optimizer. |
| JF-HPO | 2026 | papers/2606.03073_hpo_llm_rl.pdf | Efficient HPO for LLM RL. |
| Crowded Valley | 2020 | papers/2007.01547_crowded_valley_optimizer_benchmark.pdf | No optimizer dominates. |
| AlgoPerf | 2023 | papers/2306.07179_algoperf_benchmark.pdf | Fair benchmarking protocol for training algorithms. |
| Fantastic Pretraining Optimizers | 2025 | papers/2509.02046_fantastic_pretraining_optimizers.pdf | Tuned baselines matter; compare at the end of the budget. |
| Muon is Scalable | 2025 | papers/2502.16982_muon_scalable.pdf | Muon recipe; finetuning optimizer mismatch. |
| SOAP | 2024 | papers/2409.11321_soap.pdf | Shampoo plus Adam. |
| Lion | 2023 | papers/2302.06675_lion_symbolic_discovery.pdf | Lion optimizer. |
| MLRC-Bench | 2025 | papers/2504.09702_mlrc_bench.pdf | Agents rarely beat strong baselines. |

## Datasets
4 datasets were downloaded. Details are in `datasets/README.md`.

| Name | Source | Size | Task | Location |
|---|---|---|---|---|
| CIFAR-10 | HF uoft-cs/cifar10 | 50k/10k | 10-class image classification | datasets/cifar10/ |
| CIFAR-100 | HF uoft-cs/cifar100 | 50k/10k | 100-class image classification | datasets/cifar100/ |
| Fashion-MNIST | HF zalando-datasets/fashion_mnist | 60k/10k | 10-class (smoke tests) | datasets/fashion_mnist/ |
| GSM8K | HF openai/gsm8k (main) | 7,473/1,319 | Math reasoning SFT/RL post-training | datasets/gsm8k/ |

## Models
Details are in `models/README.md`.

| Model | Role | Location |
|---|---|---|
| Qwen2.5-0.5B-Instruct | Post-training target | models/Qwen2.5-0.5B-Instruct |
| Qwen2.5-1.5B (base) | Post-training target | models/Qwen2.5-1.5B |
| Qwen2.5-7B-Instruct | Local agent (controller) LLM | models/Qwen2.5-7B-Instruct |

## Code repositories
6 repositories were cloned. Details are in `code/README.md`.

| Name | URL | Purpose | Location |
|---|---|---|---|
| interactive-training | github.com/yuntian-group/interactive-training | Live training control plane, LLM agent, Muon/AdamW example | code/interactive-training/ |
| ai-training-manager | github.com/NikAdvani16/AI-Training-Manager | Bounded LLM manager and verifier | code/ai-training-manager/ |
| cifar10-airbench | github.com/KellerJordan/cifar10-airbench | Fast CIFAR-10 training (seconds per run) | code/cifar10-airbench/ |
| muon | github.com/KellerJordan/Muon | Reference Muon implementation | code/muon/ |
| schedule_free | github.com/facebookresearch/schedule_free | Schedule-free SGD/AdamW baselines | code/schedule_free/ |
| pytorch_optimizer | github.com/kozistr/pytorch_optimizer | Large optimizer library (Lion, SOAP, …) | code/pytorch_optimizer/ |

## Resource gathering notes

### Search strategy
- The paper-finder service was unavailable (`localhost:8000` was down).
- I used the arXiv API with about 30 targeted queries (`scripts/arxiv_search.py`, `logs/arxiv_search*.txt`).
- Semantic Scholar was mostly HTTP 429 rate-limited.
- Web searches found the closest LLM-in-the-loop papers: Interactive Training 1/2, LLMZero, AI Training Manager and AgentHPO.

### Selection criteria
1. Direct prior work on LLM agents controlling training.
2. Non-LLM adaptive or switching baselines.
3. Fair optimizer-benchmarking methodology.
4. The optimizers to include in the agent's menu.

### Challenges encountered
1. **Inode quota.** The Lustre project quota for `/net/spaces` (project 1014) has a hard limit of **237,700 files**, and it was full. Byte usage is fine (261 GB of 1 TB). The first torch install failed with "Disk quota exceeded".
   - Workaround: the workspace venv now lives on `/home`, which is NFS and visible from compute nodes (I verified this with an `srun` on g009). It is reached through the symlink `.venv -> /home/chenhao/.neurico_venvs/agentic_optimzation_3d982ca3`, and uses a separate uv cache at `/home/chenhao/.cache/uv-neurico`.
   - **The experiment runner must avoid creating many small files** (per-step checkpoints, image folders, many log files). Keep checkpoints few and overwrite them.
2. **No GPU on the login node** (cluster policy). All training must go through `sbatch`. Partitions include `general` with A40, A100, H100, H200 and L40S GPUs.
3. **No external LLM API key** in the environment (no OpenAI or Anthropic key). The agent must be a local LLM (Qwen2.5-7B-Instruct in `models/`, served with transformers or vLLM inside the Slurm job). Alternatively, the experiment runner itself can act as the agent at checkpoint boundaries between jobs, but that makes the method hard to replicate automatically.
4. **torch install, verified.** torch 2.15.0+cu132 works on the compute nodes. A Slurm test job (2340690) on an A100 80GB node with driver 620.70.06 returned `torch.cuda.is_available() == True`. The first import is slow over NFS, roughly 1–3 minutes.
5. **Inode headroom after setup:** 232,034 of 237,700 files are used, so about 5.6k are free. The experiment runner must keep its file count small.

### Gaps and workarounds
- No official LLMZero code was found, so its design is described in `literature_review.md`.
- There is no validation split in any dataset; carve one out of train.

## Research directions (Phase 1 direction budget: keep the top 3)
Scores are 1–5 on each criterion: Evidence / Relevance / Information gain / Feasibility.

| # | Direction | E | R | IG | F | Total | Decision |
|---|---|---|---|---|---|---|---|
| D1 | **Checkpoint-level LLM agent switching the optimizer family and LR on image classification.** CIFAR-10 primary, CIFAR-100 secondary, with a fast ResNet or airbench net. Compared against each *tuned* static optimizer (SGD-m, AdamW, Muon, Lion) at matched budget. | 4 | 5 | 5 | 5 | 19 | **KEEP** |
| D2 | **The same agent protocol on LLM post-training:** SFT of Qwen2.5-0.5B-Instruct or 1.5B on GSM8K. The agent chooses AdamW, Muon, Lion or SGD and the LR per phase; evaluated by GSM8K test exact match and validation loss. | 4 | 5 | 4 | 4 | 17 | **KEEP** |
| D3 | **Controls that separate agent reasoning from switching flexibility:** a random policy over the same menu, a SWATS/fixed-epoch switch, a bandit or PBT over the menu, and an ablation of the information the agent sees (loss only versus loss plus grad and update statistics plus checkpoint eval). | 5 | 4 | 5 | 4 | 18 | **KEEP** |
| D4 | RL post-training (GRPO on GSM8K) with an agent controlling the optimizer | 3 | 4 | 3 | 2 | 12 | Pruned. LLMZero already covers RL hyperparameter control at huge compute, and GRPO is expensive and noisy. Revisit only if D2 finishes early. |
| D5 | Recovering from a deliberately broken recipe (bad LR) | 4 | 3 | 2 | 5 | 14 | Pruned as a main direction. Already shown by Interactive Training and AI Training Manager, and gives low information against tuned baselines. It may be kept as a cheap robustness side-test inside D1. |
| D6 | An agent that writes new optimizer code (Lion/OPRO style) | 3 | 2 | 3 | 2 | 10 | Pruned. This is optimizer *discovery*, not state-dependent selection, and its cost is high. |
| D7 | Meta-learned optimizers (VeLO-style) as the controller | 3 | 2 | 2 | 1 | 8 | Pruned. Meta-training cost is prohibitive, and the question is different. |
| D8 | Per-layer optimizer assignment by the agent | 2 | 3 | 3 | 2 | 10 | Pruned. The action space explodes and there is little evidence for it. |

## Recommendations for experiment design
1. **Primary datasets:** CIFAR-10 (with a validation split carved from train), then CIFAR-100, then GSM8K SFT.
2. **Baselines:**
   - Tuned static SGD-Nesterov, AdamW, Muon(+AdamW) and Lion, each with the same LR-grid budget and a cosine schedule.
   - SWATS-style Adam→SGD switching.
   - A random-switch policy.
   - Optionally PBT or a bandit.
   - Matched total compute, which must include any extra runs the agent uses.
3. **Metrics:** final test accuracy (vision) or GSM8K exact match (post-training); validation loss; time to target; GPU-hours; number of interventions. Use ≥3 seeds, report mean ± std, and use paired tests.
4. **Code to reuse:**
   - airbench's `CifarNet`, loader and Muon for fast vision runs.
   - Muon's `MuonWithAuxAdam`.
   - `pytorch_optimizer` for Lion and SOAP.
   - The knob, action and prompt ideas from interactive-training and the ai-training-manager verifier.
   - HF transformers/peft/trl for SFT.
5. **Agent:**
   - A local Qwen2.5-7B-Instruct, run inside the same Slurm job.
   - About 5–10 decision points per run.
   - A JSON action from a bounded menu, with no-op as the default.
   - Re-initialize optimizer state on a switch.
   - Log the prompt, response and action.
