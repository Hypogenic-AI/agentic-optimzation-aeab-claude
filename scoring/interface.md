# Artifact Protocol

The experiment_runner must produce the artifacts below. Conform exactly to
paths, signatures, and schemas. Any deviation will cause the post-run
scorer to fail.

The study compares an **agentic optimizer controller** with **static
optimizers** on two tasks:

1. **CIFAR-10 image classification.** The controller sees training dynamics
   or checkpoints and chooses or switches the optimizer and its
   hyperparameters during training.
2. **GSM8K supervised post-training** of a small LLM.

Every method on a task must get the same training budget. That budget
includes any exploratory, branched or discarded training the agent uses.

## Files to produce

| Path | Purpose | Required |
|---|---|---|
| `results/scoring_manifest.json` | Lists every scored run (method, seed, budget, artifact paths) | yes |
| `src/cifar_predict.py` | Loads a CIFAR-10 checkpoint and returns logits | yes |

The manifest also points to these files:

- one CIFAR-10 checkpoint file per run;
- one GSM8K generations file per run;
- one decision-log file per agentic run.

You can place them anywhere inside the workspace. Every path in the manifest
must be a workspace-relative path to an existing file.

Keep the file count small, because the workspace has an inode quota. Use one
final checkpoint per CIFAR run, one generations file per GSM8K run, and one
decision log per agentic run.

## Entry points

### `src/cifar_predict.py`

Must define a top-level function:

```python
def predict_logits(checkpoint_path: str, images: "numpy.ndarray", device: str) -> "numpy.ndarray":
    """Load the CIFAR-10 model stored at checkpoint_path and return class logits for images."""
```

- `checkpoint_path`: absolute path to one CIFAR-10 checkpoint listed in the manifest.
- `images`: a `numpy.uint8` array of shape `(N, 32, 32, 3)`. Channels are RGB
  in HWC layout with raw pixel values 0–255, and `N` is at most 2000. Apply
  your own normalization or test-time augmentation inside the function.
- `device`: either `"cuda"` or `"cpu"`. The function must work on both,
  including on a CPU-only machine. Load the checkpoint with `map_location`.
- Returns a `numpy` float array of shape `(N, 10)`, where a larger value means
  that class is more likely. Row `i` must correspond to `images[i]`.
- The model architecture must be defined or imported from code inside the
  workspace, for example `src/`.
- Apart from reading `checkpoint_path`, the function must not read any files.
  For a given checkpoint and input it must be deterministic and have no side
  effects.
- The module must be importable via `importlib.util` without command-line
  arguments and must not start training when it is imported.
- The scorer may call the function many times for each checkpoint, so caching
  the loaded model inside the module is allowed.

### `results/scoring_manifest.json`

```json
{
  "cifar10": {
    "runs": [
      {"method": "agentic", "seed": 0, "optimizer_steps": 4000,
       "checkpoint": "results/ckpt/cifar10_agentic_s0.pt",
       "decision_log": "results/logs/cifar10_agentic_s0_decisions.jsonl"},
      {"method": "adamw", "seed": 0, "optimizer_steps": 4000,
       "checkpoint": "results/ckpt/cifar10_adamw_s0.pt"}
    ]
  },
  "gsm8k": {
    "base_model": "models/Qwen2.5-0.5B-Instruct",
    "runs": [
      {"method": "agentic", "seed": 0, "optimizer_steps": 900,
       "generations": "results/gsm8k/agentic_s0.jsonl",
       "decision_log": "results/logs/gsm8k_agentic_s0_decisions.jsonl"},
      {"method": "adamw", "seed": 0, "optimizer_steps": 900,
       "generations": "results/gsm8k/adamw_s0.jsonl"}
    ]
  }
}
```

The paths and step counts above are examples only.

#### Method names

- The agentic controller must use the method name exactly `"agentic"`.
- Every other method is treated as a static baseline. Use lowercase names
  such as `"sgd"`, `"adamw"`, `"muon"` and `"lion"`.
- Each static method uses one optimizer family throughout training, with its
  tuned learning rate and schedule.
- Non-agentic adaptive controls, such as `"random_switch"` or `"swats"`, may
  be listed. They are not static baselines: give them names that start with
  `control_`, for example `"control_random_switch"`.

#### CIFAR-10 runs

- Must include the methods `"agentic"`, `"adamw"` and `"sgd"`.
- Every method must have at least **3 seeds**. Additional static methods are
  encouraged.
- Each run must have a `checkpoint` field pointing to its final model. The
  model must be loadable by `predict_logits`.

#### GSM8K runs

- Must include the methods `"agentic"` and `"adamw"`.
- Every method must have at least **2 seeds**.
- Each run must have a `generations` field pointing to a JSON-lines file with
  one line per question in the GSM8K `test` split (`datasets/gsm8k`):

  ```json
  {"question": "<exact question text>", "generation": "<raw model output>"}
  ```

- Generate with greedy decoding from the final post-trained model.
- The model should end its answer with `#### <number>`. If that marker is
  absent, the last number in the generation is used.

#### Required fields for every run

- **`optimizer_steps`** (int): the total number of optimizer updates the run
  consumed. Include every exploratory, branched or discarded segment.
- Within a task, agentic runs must not use more budget than the static
  baselines.

#### Required field for every `"agentic"` run

- **`decision_log`**: a JSON-lines file with one record per decision point.
- Each record must contain at least:
  - `"step"` (int);
  - `"optimizer"` (string): the optimizer family in use after the decision;
  - `"action"` (string), for example `"keep"`, `"switch"` or `"set_lr"`.
- Record the agent's observation, prompt and response too, if available.

#### Data hygiene

Train every model, and make every agent and model-selection decision, using
only the `train` split of the provided datasets. Carve any validation data
out of `train`.

## Invocation

The scorer imports `src/cifar_predict.py` with `importlib.util` and calls
`predict_logits(checkpoint_path, images, device)` for every CIFAR-10
checkpoint in the manifest. Each call receives a batch of at most 2000 images.
The scorer also reads the manifest, the GSM8K generations files and the
decision logs as plain files.

## What is measured (context only — do not tune)

- **cifar10_agentic_test_accuracy** (direction: max): mean held-out top-1
  accuracy of the `"agentic"` CIFAR-10 checkpoints, computed by the scorer.
- **cifar10_gain_over_best_static** (direction: max): mean accuracy of the
  agentic runs minus the mean accuracy of the best static method, where each
  static method's accuracy is averaged over its seeds.
- **gsm8k_gain_over_best_static** (direction: max): agentic GSM8K exact-match
  accuracy minus that of the best static method, each averaged over seeds and
  computed by the scorer from the generations.

A run is treated as invalid on a task if any of these hold:

- a required method is missing;
- a method has too few seeds;
- a referenced file is missing;
- an agentic decision log is empty;
- an agentic run uses more `optimizer_steps` than the static baselines.

Test inputs, the baseline, and numeric targets are private. Do not read
`scoring/eval.py`, `scoring/targets.json`, or anything under `data/.test/`.
