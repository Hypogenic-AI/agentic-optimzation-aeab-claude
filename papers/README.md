# Downloaded Papers (22)

Extracted plain text for every PDF is in `papers/text/<same-stem>.txt` (grep-able).
Tier A = closest prior work (read in depth); B = baselines / optimizers; C = context.

## Tier A — LLM agents controlling training online (closest prior work)
1. **Interactive Training: Feedback-Driven Neural Network Optimization** — Zhang, Lu, Deng (2025, EMNLP demo). arXiv 2510.02297. `2510.02297_interactive_training.pdf`. Control server for live hyperparameter/data/checkpoint edits; o4-mini agent halves/doubles LR of GPT-2 finetune from log summaries. Only a recovery-from-bad-LR demo; no comparison to tuned baselines and no optimizer switching.
2. **Interactive Training 2: Auditable Control Plane for Live Model Training** — Zhang, Pan, Zhou, Lu, Deng (2026). arXiv 2607.18314. `2607.18314_interactive_training2.pdf`. Framework-independent control plane; plan/act/reflect LLM agent; examples include Muon–AdamW babysitting. Code: code/interactive-training.
3. **LLMZero: Discovering Adaptive Training Strategies for RL Post-Training via LLM Agents** — Fang et al., Amazon (2026). arXiv 2606.18388. `2606.18388_llmzero_adaptive_rl_posttraining.pdf`. MCTS over checkpoint-resumed training phases; LLM proposer diagnoses dynamics (text+plots) and proposes multi-HP transitions; agentic early stopping. GRPO on 4 tasks, Qwen3-4B LoRA; beats grid/random search by 6–15% rel.
4. **AI Training Manager: Bounded Closed-Loop Control of Adaptive Training Recipes** — Rao, Advani (2026). arXiv 2606.29871. `2606.29871_ai_training_manager.pdf`. Two-stage LLM manager (GPT-5.4 assess + GPT-5.4-mini compile), bounded action surface + deterministic verifier. Induced failures (GPT-2/TinyStories overfit; PPO reacher). Code: code/ai-training-manager.
5. **Large Language Model Agent for Hyper-Parameter Optimization (AgentHPO)** — Liu, Gao, Li (2024/CPAL 2025). arXiv 2402.01881. `2402.01881_agenthpo.pdf`. Creator/Executor LLM agents, across-trial HPO on 12 tasks.
6. **Using Large Language Models for Hyperparameter Optimization** — Zhang et al. (2023). arXiv 2312.04528. `2312.04528_llms_for_hpo.pdf`. LLM proposes configs iteratively; matches BO in small budgets.
7. **Large Language Models as Optimizers (OPRO)** — Yang et al. (2023). arXiv 2309.03409. `2309.03409_llms_as_optimizers_opro.pdf`. LLM as black-box optimizer via meta-prompt of past solutions+scores.

## Tier B — Adaptive / switching / learned control of optimization (non-LLM baselines)
8. **Improving Generalization Performance by Switching from Adam to SGD (SWATS)** — Keskar, Socher (2017). arXiv 1712.07628. `1712.07628_swats_adam_to_sgd.pdf`. Rule-based single switch Adam→SGD; switch timing matters (too early/late hurts). Key non-LLM switching baseline.
9. **Population Based Training of Neural Networks (PBT)** — Jaderberg et al. (2017). arXiv 1711.09846. `1711.09846_population_based_training.pdf`. Exploit/explore of HP schedules across a population; the canonical adaptive-schedule baseline.
10. **Reinforcement Learning for Learning Rate Control** — Xu et al. (2017). arXiv 1705.11159. `1705.11159_rl_learning_rate_control.pdf`.
11. **Online Learning Rate Adaptation with Hypergradient Descent** — Baydin et al. (2017). arXiv 1703.04782. `1703.04782_hypergradient_descent.pdf`.
12. **GANNO: Generalisable Agents for Neural Network Optimisation** — (2023). arXiv 2311.18598. `2311.18598_ganno_agents_nn_optimisation.pdf`. MARL per-layer LR control.
13. **SOLAR: State-Driven Online LR Scheduler for LLM Pretraining** — (2026). arXiv 2609.34681. `2609.34681_solar_online_lr_scheduler.pdf`. Bounded residual LR corrections anchored to base schedule + circuit breaker; beats tuned static schedules, AdamW & Muon.
14. **VeLO: Training Versatile Learned Optimizers by Scaling Up** — Metz et al. (2022). arXiv 2211.09760. `2211.09760_velo_learned_optimizer.pdf`.
15. **Efficient HPO for LLM Reinforcement Learning (JF-HPO)** — (2026). arXiv 2606.03073. `2606.03073_hpo_llm_rl.pdf`. Proxy models + dynamics-based early stopping + checkpoint reuse.

## Tier B — Optimizers & benchmarking methodology
16. **Descending through a Crowded Valley — Benchmarking DL Optimizers** — Schmidt, Schneider, Hennig (2020). arXiv 2007.01547. `2007.01547_crowded_valley_optimizer_benchmark.pdf`. No optimizer dominates; tuning budget matters as much as choice.
17. **Benchmarking Neural Network Training Algorithms (AlgoPerf)** — Dahl et al. (2023). arXiv 2306.07179. `2306.07179_algoperf_benchmark.pdf`. Time-to-target protocol, workload variants, fair tuning rules.
18. **Fantastic Pretraining Optimizers and Where to Find Them** — Wen et al. (2025). arXiv 2509.02046. `2509.02046_fantastic_pretraining_optimizers.pdf`. Well-tuned AdamW baseline shrinks claimed speedups; rankings flip mid-training due to LR decay → must compare at end of budget.
19. **Muon is Scalable for LLM Training** — Liu et al. (2025). arXiv 2502.16982. `2502.16982_muon_scalable.pdf`. Weight decay + update RMS matching to AdamW; notes AdamW-pretrained→Muon-finetuned mismatch.
20. **SOAP: Improving and Stabilizing Shampoo using Adam** — Vyas et al. (2024). arXiv 2409.11321. `2409.11321_soap.pdf`.
21. **Symbolic Discovery of Optimization Algorithms (Lion)** — Chen et al. (2023). arXiv 2302.06675. `2302.06675_lion_symbolic_discovery.pdf`.

## Tier C — Agent benchmarks for ML research
22. **MLRC-Bench: Can Language Agents Solve ML Research Challenges?** — (2025). arXiv 2504.09702. `2504.09702_mlrc_bench.pdf`.
