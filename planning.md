# Planning — Agentic Optimization

## Motivation & Novelty Assessment

### Why This Research Matters
Practitioners choose an optimizer (AdamW, SGD, Muon, Lion, ...) once, before training starts, and then only tune its learning rate (LR). Benchmarks show that no optimizer dominates, and that the ranking can change during a run. An agent that reads the training dynamics and switches optimizer or LR when the state of training calls for it could therefore beat every fixed choice. Without a fair, budget-matched benchmark against *tuned* static optimizers, the claim "an LLM babysitter helps" is untested.

### Gap in Existing Work
From `literature_review.md`:
- **Interactive Training 1/2 and AI Training Manager.** An LLM adjusts the LR or recovers from deliberately broken recipes. There is no tuned static baseline and no switching of optimizer family.
- **LLMZero.** Searches post-training hyperparameters with tree search over checkpoint-resumed branches. It spends a lot of compute and does not switch optimizer family.
- **SWATS.** A hand-written Adam→SGD rule.

No study benchmarks an LLM agent choosing or switching the **optimizer family** mid-training against **equally tuned** static optimizers, at **equal optimizer-step budget**, on both vision and LLM post-training.

### Our Novel Contribution
A controlled benchmark of an *LLM optimizer controller*:
- A local Qwen2.5-7B-Instruct sees a compact state summary at about 6–8 checkpoints:
  - train-loss trend, gradient norms and update/parameter ratios;
  - validation loss and accuracy on data carved out of the train split;
  - its own decision history.
- At each checkpoint it chooses `keep`, `set_lr` or `switch` from the menu {SGD-Nesterov, AdamW, Lion, Muon} × LR multiplier.

It is compared against tuned static optimizers and against non-LLM switching controls, on CIFAR-10 and on GSM8K SFT of Qwen2.5-0.5B-Instruct.

### Experiment Justification
- **Exp 1, static baseline tuning (CIFAR-10 and GSM8K).** An LR grid for each optimizer family, scored on validation data carved from train. Without this the comparison is not fair: Fantastic Optimizers / AlgoPerf show that untuned baselines inflate gains. The agent also receives the tuned LRs as menu anchors.
- **Exp 2, CIFAR-10 agentic vs static.** Five seeds of each condition at equal steps (1,080). This is the cheap, low-noise core test of the hypothesis.
- **Exp 3, CIFAR-10 controls.** `control_random_switch` uses the same menu with random decisions, which separates *switching flexibility* from *agent reasoning*. `control_adamw_to_sgd` is a fixed SWATS-style switch, a hand-written schedule baseline.
- **Exp 4, GSM8K SFT agentic vs static.** At least 2–3 seeds at equal steps (448, one epoch). Tests whether the idea transfers to post-training, where the pretrained AdamW state and the optimizer mismatch (Muon paper) make the choice nontrivial.

## Research Question
Does an LLM agent that observes training dynamics and checkpoint evaluations reach higher final held-out performance than the best *tuned* static optimizer, at an equal optimizer-step budget, when it may switch optimizer family and LR during training?

## Hypothesis Decomposition
- **H1 (vision).** On CIFAR-10, the mean test accuracy of the agentic runs is greater than that of the best tuned static optimizer.
- **H2 (post-training).** On GSM8K SFT, the agentic exact match is greater than that of the best tuned static optimizer.
- **H3 (mechanism).** Any gain comes from the agent's reasoning, not from switching as such: agentic > `control_random_switch`.
- **Null.** Agentic is no better than the best static optimizer. We consider this likely given the literature (MLRC-Bench: agents rarely beat tuned baselines).

Variables:
- Independent: the controller (static family, agentic, controls).
- Dependent: test accuracy or exact match; validation curves.
- Controlled: architecture, data, augmentation, batch size, step budget, schedule shape, seeds.

## Proposed Methodology

### Approach
- **CIFAR-10.** The airbench CifarNet architecture, run in fp32 with bf16 autocast and no `torch.compile`, so that all optimizers treat it the same way.
  - 45k train / 5k validation, carved from train with a fixed seed.
  - Batch 500, 1,080 steps (12 epochs), flip and translate augmentation, label smoothing 0.2.
  - Schedule: 5% linear warmup, then linear decay to 0.
- **GSM8K.** Full fine-tuning of Qwen2.5-0.5B-Instruct on the GSM8K train rationales (with `<<…>>` calculator annotations removed). Loss only on answer tokens.
  - 7,173 train / 300 validation, carved from train.
  - Batch 16, 448 steps (about one epoch), warmup 20 steps then linear decay to 10%, gradient clip 1.0, bf16 autocast with fp32 master weights.
  - Greedy decoding on the full test split (1,319 questions) only for final models.
- **Optimizer families.**
  - SGD with Nesterov momentum 0.9.
  - AdamW with β=(0.9, 0.99).
  - Lion with β=(0.9, 0.99).
  - Muon with Nesterov momentum 0.95, Newton–Schulz orthogonalization and Moonlight RMS-matching scale 0.2·√max(m,n). It is applied to ≥2-D hidden weights, with an auxiliary AdamW for all other parameters at the same LR.
  - Weight decay is fixed per family (CIFAR) or 0 (GSM8K).
- **Agentic controller.**
  - Decision points: CIFAR every 135 steps (8 decisions, including step 0); GSM8K every 64 steps (7 decisions).
  - Observation: the state summary described above, plus the tuning table (validation score of each family at its tuned LR) and the menu.
  - Output: JSON `{"action": keep|set_lr|switch, "optimizer": …, "lr_mult": 0.25|0.5|1|2|4, "reason": …}`.
  - A switch rebuilds the optimizer with fresh state and a 20-step re-warmup. The LR is `tuned_lr[family] × lr_mult × global_schedule(step)`.
  - Unparseable output defaults to `keep`. The prompt and response are logged.
- **Budget.** The agent gets the same optimizer steps as the static runs, with no branching, probes or discarded segments, so `optimizer_steps` is identical. Validation forward passes are not optimizer steps. Every method gets the same LR-tuning budget: the agent reuses the static tuning results as anchors and does no tuning of its own.

### Baselines
- Static, CIFAR-10: `sgd`, `adamw`, `lion`, `muon`, each tuned.
- Static, GSM8K: `adamw`, `sgd`, `lion`, `muon`, each tuned.
- Controls (CIFAR): `control_random_switch` and `control_adamw_to_sgd`.
- Controls (GSM8K): `control_random_switch`, if time allows.

### Evaluation Metrics
- CIFAR-10 test top-1 accuracy, with flip test-time augmentation (TTA) in `predict_logits`. The scorer computes this.
- GSM8K test exact match on the number after `####`, or on the last number if the marker is absent.
- Secondary: validation curves, decision traces and the number of switches.

### Statistical Analysis Plan
- Report mean ± std over seeds.
- Welch t-test of agentic vs the best static method and vs `control_random_switch`, plus a bootstrap 95% CI of the mean difference. α = 0.05.
- With 5 seeds (CIFAR) or 2–3 seeds (GSM8K), power is low, so we emphasize effect sizes.
- The best static method is chosen by test mean, which favors the static side. That is conservative for H1 and H2.
- **Scoring-mode caveat.** The scorer is the authoritative source for scored metrics. REPORT.md reports our own job-side evaluations, labelled as such.

## Expected Outcomes
- Supporting H1/H2: agentic beats the best static method by more than about 1 std across seeds.
- Refuting: agentic is at or below the best static method. Because the agent starts from the tuned static optimizers, the plausible outcome is "about equal, or slightly worse if it switches unnecessarily".

## Timeline and Milestones
1. Code: about 1.5 h.
2. Smoke test job: about 15 min, plus the queue wait. The cluster is very contended.
3. Full CIFAR job and full GSM8K job, run in parallel: about 1–3 h.
4. Analysis and report: about 1 h.

## Potential Challenges
- **GPU queue contention.** Everything is packed into 1-GPU jobs; the scripts are resumable at run granularity and use `--requeue`.
- **Inode quota.** About 5k files are free, so we write one checkpoint per run and one JSONL per run.
- **A 7B agent may produce invalid JSON or poor reasoning.** We use a robust parser with a `keep` fallback and log the failure rate.
- **No external LLM API keys** (`OPENROUTER_KEY` is not set), so the agent is the local Qwen2.5-7B-Instruct. This is a limitation: a frontier model could reason better.

## Success Criteria
The research succeeds if all of the following exist and the hypothesis is answered honestly, positive or negative:
- every required artifact (manifest, checkpoints, generations, decision logs);
- a fair, budget-matched comparison;
- a report with statistics.

## Direction budget (from resources.md; top 3 kept)
- **Kept.**
  - D1: CIFAR agentic switching.
  - D2: GSM8K SFT agentic switching.
  - D3: controls (random switch, fixed Adam→SGD switch).
- **Pruned.**
  - D4 GRPO: cost and noise.
  - D5 broken-recipe recovery: already shown in prior work, and gives low information against tuned baselines.
  - D6 optimizer code discovery: a different question.
  - D7 learned optimizers: cost.
  - D8 per-layer assignment: action-space blow-up.
- Within D3, the ablation of what the agent observes was dropped because of time and GPU contention.

## Interface ambiguities
- **`optimizer_steps`.** We count optimizer updates of the final model's trajectory, which is the only training the agent performs. LR-tuning runs are a shared preprocessing cost, used equally by all methods, and are not counted in any run's `optimizer_steps`. We document this.
- **CIFAR training data.** Final models train on the 45k split only. The 5k validation split is used for agent decisions and tuning.
