# Published AutoResearch snapshot

- Workspace checkpoint (current best): `576b994132f4823f444169960cc9936bcce5bc25`
- AutoResearch iterations completed: 12
- Produced by NeuriCo (https://github.com/ChicagoHAI/NeuriCo) with the `dsi-slurm-native` backend.
- The sealed scorer (`scoring/eval.py`, targets, held-out test data) is not included.

## Decisions (oldest first)

| Parent | Attempt | Decision | Scores |
| --- | --- | --- | --- |
| `961c6de` | attempt_1 | accepted | cifar10_agentic_test_accuracy=0.9321, cifar10_gain_over_best_static=0.0004, gsm8k_gain_over_best_static=-0.0159 |
| `7df7c67` | attempt_1 | accepted | cifar10_agentic_test_accuracy=0.9327, cifar10_gain_over_best_static=0.0010, gsm8k_gain_over_best_static=0.0768 |
| `a7a96e3` | attempt_2 | rejected | cifar10_agentic_test_accuracy=0.9318, cifar10_gain_over_best_static=0.0001, gsm8k_gain_over_best_static=0.0768 |
| `a7a96e3` | attempt_3 | rejected | cifar10_agentic_test_accuracy=0.9318, cifar10_gain_over_best_static=0.0001, gsm8k_gain_over_best_static=0.0768 |
| `a7a96e3` | attempt_4 | accepted | cifar10_agentic_test_accuracy=0.9340, cifar10_gain_over_best_static=0.0023, gsm8k_gain_over_best_static=0.0768 |
| `576b994` | attempt_1 | rejected | cifar10_agentic_test_accuracy=0.9340, cifar10_gain_over_best_static=0.0023, gsm8k_gain_over_best_static=0.0768 |
| `576b994` | attempt_2 | rejected | cifar10_agentic_test_accuracy=0.9340, cifar10_gain_over_best_static=0.0023, gsm8k_gain_over_best_static=0.0768 |
| `576b994` | attempt_4 | rejected | not scored: AutoResearch scoring seal failed: Missing or unreadable sealed evaluator manifest. |
| `576b994` | attempt_5 | rejected | not scored: AutoResearch scoring seal failed: Missing or unreadable sealed evaluator manifest. |
| `576b994` | attempt_6 | rejected | not scored: AutoResearch scoring seal failed: Missing or unreadable sealed evaluator manifest. |
| `576b994` | attempt_7 | rejected | not scored: AutoResearch scoring seal failed: Missing or unreadable sealed evaluator manifest. |
| `576b994` | attempt_8 | rejected | not scored: AutoResearch scoring seal failed: Missing or unreadable sealed evaluator manifest. |

## Files left out (over 50 MB)

- `data/cifar10_uint8.npz` (176 MB)
