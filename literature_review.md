# Literature Review — Agentic Optimization

**Hypothesis.** An LLM agent that sees training dynamics and/or checkpoints, and can choose or change the optimizer (and its hyperparameters) depending on the state of training, will do better than Adam or any other fixed optimizer. We test this first on simple image classification and then on LLM post-training.

Search method: the paper-finder service was down (`localhost:8000` not running). I searched manually with the arXiv API (`logs/arxiv_search*.txt`), Semantic Scholar (mostly rate-limited, `logs/s2_search.txt`) and web search. I downloaded 22 PDFs and extracted their text into `papers/text/`. I read the four closest papers in depth: Interactive Training, Interactive Training 2, LLMZero and AI Training Manager.

## 1. Research area overview

The work sits where three lines of research meet:

1. **Fixed optimizer choice and benchmarking.** Adam/AdamW, SGD with momentum, Lion, Muon and SOAP are each chosen once, before a run starts. Large benchmarks (Crowded Valley; AlgoPerf; Fantastic Pretraining Optimizers) find that no optimizer dominates. Most claimed speedups shrink once the baselines are tuned fairly. Optimizer rankings can **flip during training**, because the learning-rate decay changes which optimizer is ahead.
2. **Non-LLM adaptive control within a single run.** Examples are SWATS (a single rule-based switch from Adam to SGD), hypergradient learning rates, RL learning-rate controllers (Xu 2017; GANNO; SOLAR) and Population Based Training. All of these show that schedules which adapt to the state of training can beat static ones. They act on a narrow set of controls with hand-designed signals. Only SWATS changes the *optimizer type*.
3. **LLMs as optimizers, HPO agents and training babysitters.** OPRO, LLM-HPO (Zhang 2023) and AgentHPO tune *across* trials. Interactive Training 1/2, AI Training Manager and LLMZero intervene *within* a run, or resume from checkpoints, based on the training dynamics they observe.

**Positioning.** No paper we found has a strong LLM agent pick the *optimizer family* (e.g. SGD, AdamW, Muon or Lion) per phase from training-state information, and then benchmark that against **well-tuned** static optimizers on both vision and post-training. The two closest papers are LLMZero, which covers RL post-training hyperparameters (its checkpoint resumption technically allows a change of optimizer type), and the Muon–AdamW example in Interactive Training 2.

## 2. Key papers (in-depth)

### Interactive Training (Zhang, Lu, Deng — EMNLP 2025 demo, arXiv 2510.02297)
- **Contribution:** a control server through which humans or agents change optimizer hyperparameters, training data and checkpoints during a live run. Built on the HF Trainer (v1).
- **LLM case study:** GPT-2 finetuned on Wikitext-2, starting from a deliberately bad fixed learning rate of 5e-3 with no scheduler. At each step o4-mini receives a text summary of current and past train/val loss, the learning rate and the step count. It chooses {double, halve, keep} for the learning rate. The agent recovers from the bad learning rate; the paper reports this with a figure only, no tables.
- **Baselines:** only the broken static run (the human case study uses a linear-decay baseline at 1e-5).
- **Limitations the authors name:** reproducibility (different agents act differently) and agents lacking expertise. They suggest "health indicators" (e.g. dead-neuron statistics) and specialized intervention agents as future work.
- **Gap for us:** it never compares against a tuned optimizer and schedule, and never switches optimizer type.

### Interactive Training 2 (arXiv 2607.18314; code in `code/interactive-training`)
- A control plane that does not depend on any one training framework. Training code registers typed *knobs* and *actions* with a `TrainingSession`, and requests are applied only at safe control points. An optional plan/act/reflect `LLMAgent` (OpenAI-compatible client) keeps a reflection journal across rounds.
- **Examples:** BERT/IMDB, data mixing, layer-wise learning rates for GPT, **Muon–AdamW babysitting** on a small Qwen model trained from scratch (`examples/muon_gpt.py`, with `--no-agent` and `--optimizer adamw` reference arms and a 3-seed protocol), and GRPO Countdown.
- **Useful to us:** a ready-made knob/action abstraction and agent prompts, plus a protocol that compares the agent against fixed defaults and an AdamW reference.

### LLMZero (Fang et al., Amazon 2026, arXiv 2606.18388)
- **Method:** tree search (a modified MCTS with UCT) over *training phases*. Each node is one full hyperparameter configuration resumed from a parent checkpoint.
  - The **proposer agent** reads text summaries and plots of the metrics (reward, KL, validation score, grad-norm) and does four things: (1) diagnoses the run's health, (2) proposes coordinated changes to several hyperparameters, (3) chooses which checkpoint to resume from, and (4) sets the epoch budget.
  - It resumes **only the weights** and re-initializes the optimizer state, so the optimizer type *can* change between phases.
  - An **agentic early stopper** (CONTINUE/STOP every 15 minutes, comparing the run's curve to the incumbent) kills 62% of nodes and saves 40–60% of GPU time.
  - A forced from-scratch ratio of 0.2 prevents the search anchoring on a bad default.
  - Hand-written descriptions of each metric are injected into the prompt to ground the agent.
- **Setup:** GRPO via VeRL on 4 tasks (ChemCoTBench, PaperSearchQA, SSMR-Bench, WildSci), each subsampled to 5k/500/500. Qwen3-4B with LoRA rank 64; scaling runs on 0.6B–8B. Budget of 16 iterations; 32–64 A100s.
- **Baselines:** a practitioner recipe, random search (8 trials), grid search (8 trials over LR × LoRA rank), and a "skill-based" Claude Code agent (Opus 4.6). The Claude Code agent costs 73× more in API fees.
- **Results:** LLMZero gains 9–140% over the base model and 6–15% relative over grid search, and is best on all 4 tasks. **Finding:** capacity parameters (response length, rollouts) grow monotonically, while regularization parameters (KL, clip, LR) oscillate with the dynamics.
- **Gap:** compute is enormous; the work is RL-only; LoRA rank is fixed; and switching optimizer family is not studied explicitly.

### AI Training Manager (Rao, Advani 2026, arXiv 2606.29871; code in `code/ai-training-manager`)
- **Method:** a two-stage, bounded LLM controller. GPT-5.4 (temperature 0.6) assesses the regime and chooses an intervention; GPT-5.4-mini compiles it into a structured action. A deterministic verifier checks the schema and action bounds, and "no action" is always allowed. The manager runs asynchronously from training.
- **Results on deliberately induced failures:** on a GPT-2-style model trained on TinyStories with induced overfitting, final validation loss falls 54.3% compared with the same stressed recipe. On a PPO reacher, safe success rises from 0.41 to 0.71 (conservative stress) and from 0.12 to 0.76 (aggressive stress).
- **Lessons:** a bounded action space plus a verifier, a no-action default, and logging every decision.
- **Gap:** baselines are stressed recipes, not tuned ones.

### SWATS (Keskar & Socher 2017, arXiv 1712.07628)
- Starts with Adam and switches to SGD when a projection of the Adam step onto the gradient stabilizes; that projection also sets the SGD learning rate. Tested on CIFAR-10/100 (ResNet, DenseNet, PyramidNet) and PTB/WT2.
- **Key evidence for our hypothesis:** *when* to switch matters. On DenseNet/CIFAR-10, switching too early hurts and switching too late (after 80 epochs) loses the generalization gain. This is exactly the decision an agent watching training dynamics could make. SWATS is the natural rule-based baseline to compare against.

## 3. Other papers (summary)

| Paper | Takeaway for us |
|---|---|
| LLM-HPO (Zhang 2023) | LLM-proposed configs match Bayesian optimization at small budgets. This is the "LLM across-trial HPO" baseline family. |
| AgentHPO (Liu 2024) | Two-agent (Creator/Executor) HPO over 12 tasks; matches the best human trials. |
| OPRO (Yang 2023) | A meta-prompt containing past (solution, score) pairs; a template for the agent's prompt history. |
| PBT (Jaderberg 2017) | Exploit/explore across a population gives adaptive HP schedules. The strongest non-LLM adaptive baseline, but needs N parallel runs. |
| Hypergradient (Baydin 2017); RL-LR (Xu 2017); GANNO (2023); SOLAR (2026) | Learned or analytic online LR control. SOLAR: bounded residuals anchored to a base schedule, plus a circuit breaker, are what make online control stable. |
| VeLO (Metz 2022) | Meta-learned optimizers; strong but expensive. Out of scope beyond a citation. |
| JF-HPO (2026) | Proxy models, dynamics-based early stopping and checkpoint reuse make HPO for RL post-training affordable. |
| Crowded Valley (Schmidt 2020) | Across 15 optimizers and 8 problems, none dominates. Tuning matters as much as the choice of optimizer. |
| AlgoPerf (Dahl 2023) | Time-to-target metric, held-out workload variants, strict tuning rules. Use this protocol for fairness. |
| Fantastic Pretraining Optimizers (Wen 2025) | Unequal tuning inflates speedups; compare **at the end of the budget**; rankings flip mid-run. Matrix-based optimizers (Muon, SOAP) are fastest at small scale. |
| Muon is Scalable (Liu 2025) | Weight decay and matching update RMS let Muon reuse AdamW hyperparameters. An optimizer mismatch between pretraining and finetuning can hurt, which is relevant to switching optimizers in post-training. |
| SOAP (Vyas 2024); Lion (Chen 2023) | Candidate optimizers for the agent's menu. |
| MLRC-Bench (2025) | LLM agents rarely beat strong baselines on real ML research tasks: a caution about over-claiming. |

## 4. Common methodologies
- **Checkpoint-and-resume phases** (LLMZero; Interactive Training), where the agent acts at discrete decision points. This is cheaper and more robust than acting at every step.
- **Bounded action spaces with a no-op default** (AI Training Manager; SOLAR), e.g. LR multipliers in {×0.5, ×1, ×2} and a fixed menu of optimizers.
- **Text summaries of metrics, optionally with plots** (LLMZero, Interactive Training). Hand-written descriptions of each metric reduce hallucination.
- **Re-initializing optimizer state on a switch** (LLMZero), or migrating the state when the target optimizer can reuse it (e.g. AdamW's second moment is not reusable by SGD).

## 5. Standard baselines
1. **Tuned static optimizers**, each with its own LR grid and a cosine or warmup-stable-decay schedule: AdamW, SGD with Nesterov momentum, Muon (with AdamW for embeddings, head and biases), and Lion. The best of these per task is the main bar to beat.
2. **Rule-based switching:** SWATS (Adam→SGD), and a fixed hand-designed switch at a tuned epoch.
3. **Non-LLM adaptive controllers:** PBT or a bandit over the same action menu; ReduceLROnPlateau.
4. **Random-policy agent** over the same menu and decision points. This isolates whether the *reasoning* matters, as opposed to switching per se.
5. **Across-trial LLM HPO** (AgentHPO/LLM-HPO style) with the same compute.

## 6. Evaluation metrics
- **Image classification:** final top-1 test accuracy; also time or steps to a target accuracy (AlgoPerf style); train loss; generalization gap.
- **Post-training:** for supervised finetuning (SFT), final validation loss/perplexity and exact-match accuracy on the GSM8K test set; for RL post-training, reward and test accuracy.
- **Report** mean ± std over ≥3 seeds, plus paired tests against the best tuned static baseline.
- **Compute accounting:** total GPU-hours including any search, LLM calls and tokens per run, and the number of interventions.
- **Robustness:** sensitivity to the initial learning rate (the "bad initial LR" stress test from Interactive Training), and performance from multiple starting optimizers.

## 7. Datasets in the literature
- CIFAR-10/100: SWATS, Crowded Valley, airbench.
- Fashion-MNIST/MNIST: Crowded Valley (as a quick test problem).
- Wikitext-2 / TinyStories: Interactive Training and AI Training Manager (small LM finetuning).
- GSM8K / Countdown / math sets: RL post-training (Interactive Training 2's GRPO Countdown example; LLMZero-style tasks).
- FineWeb: Interactive Training 2's Muon example.

## 8. Gaps and opportunities
1. **No tuned baselines.** The LLM-in-the-loop papers (Interactive Training, AI Training Manager) mostly compare against *broken or stressed* recipes. The open question is whether an agent beats the **best tuned** static optimizer under matched compute.
2. **Switching optimizer family is under-explored.** It has been studied only with SWATS's single rule-based switch, and implicitly as one of LLMZero's possible transitions.
3. **No ablations separating the agent's reasoning from the extra flexibility.** The needed controls are a random policy, rule-based switching and PBT.
4. **No evaluation spanning vision and post-training** with one shared agent protocol.
5. **No measurement of which training-state signals matter** (loss curves, grad-norms, sharpness, update/weight ratios, checkpoint evaluation).

## 9. Recommendations for our experiment
- **Datasets:**
  - CIFAR-10 is the primary vision task (ResNet-18 or airbench-style fast net, so several seeds and baselines fit the budget).
  - CIFAR-100 is the harder vision task.
  - Fashion-MNIST is for smoke tests.
  - For post-training, SFT Qwen2.5-0.5B-Instruct or Qwen2.5-1.5B (base) on GSM8K and evaluate exact match on its test set. RL (GRPO) on GSM8K is a stretch goal.
- **Agent design:**
  - The agent acts at K decision points, e.g. every 10% of the budget. It sees a compact state summary: train/val loss curve, accuracy, grad-norm, update-to-weight ratio, current optimizer and learning rate, and the remaining budget.
  - It chooses from a bounded menu: {keep, switch optimizer ∈ {SGD-m, AdamW, Muon, Lion}, LR ×{0.3, 0.5, 1, 2}, rollback to the last checkpoint}.
  - On a switch, re-initialize the optimizer state; for the LR, match the update RMS (as in Muon is Scalable).
  - Default to no action, and log every decision.
- **LLM for the agent:** no OpenAI or Anthropic API key is set in this environment. Use a local instruction model on a cluster GPU; Qwen2.5-7B-Instruct is already downloaded to `models/`. If an API key becomes available, a stronger model can be swapped in.
- **Baselines:** the tuned static optimizers (equal per-optimizer LR grid), SWATS, a random policy and PBT/bandit over the same menu, all with compute matched to the agent.
- **Compare at the end of the budget** (Fantastic Pretraining Optimizers); use ≥3 seeds and report compute.
