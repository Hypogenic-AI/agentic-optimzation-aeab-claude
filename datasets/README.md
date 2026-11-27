# Downloaded Datasets

Data files are NOT committed to git (see `datasets/.gitignore`). All were saved with
HuggingFace `datasets.save_to_disk`; re-download with `bash datasets/download.sh`
(runs `scripts/download_datasets.py`). Small label/text samples live in `*/samples/samples.json`.

Load any of them with:
```python
from datasets import load_from_disk
ds = load_from_disk("datasets/cifar10")   # DatasetDict with 'train' and 'test'
```

| Name | HF source | Splits | Size on disk | Features | Role |
|------|-----------|--------|--------------|----------|------|
| cifar10 | `uoft-cs/cifar10` | train 50,000 / test 10,000 | ~131 MB | `img` (PIL 32x32 RGB), `label` (10 cls) | **Primary vision task** |
| cifar100 | `uoft-cs/cifar100` | train 50,000 / test 10,000 | ~130 MB | `img`, `fine_label` (100), `coarse_label` (20) | Harder vision task |
| fashion_mnist | `zalando-datasets/fashion_mnist` | train 60,000 / test 10,000 | ~36 MB | `image` (PIL 28x28 L), `label` (10) | Smoke tests / cheap sweeps |
| gsm8k | `openai/gsm8k` (config `main`) | train 7,473 / test 1,319 | ~4.5 MB | `question`, `answer` (rationale + `#### <number>`) | **Post-training task** (SFT / GRPO) |

## Download instructions
```python
from datasets import load_dataset
load_dataset("uoft-cs/cifar10").save_to_disk("datasets/cifar10")
load_dataset("uoft-cs/cifar100").save_to_disk("datasets/cifar100")
load_dataset("zalando-datasets/fashion_mnist").save_to_disk("datasets/fashion_mnist")
load_dataset("openai/gsm8k", "main").save_to_disk("datasets/gsm8k")
```

## Sample data
GSM8K train[0]:
```json
{"question": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
 "answer": "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\nNatalia sold 48+24 = <<48+24=72>>72 clips altogether in April and May.\n#### 72"}
```
CIFAR-10 train[:3] labels: 0 (airplane), 6 (frog), 0. CIFAR-100 train[:3] fine labels: 19, 29, 0.

## Notes
- No validation split is provided for any dataset: **carve a held-out validation split from train**
  (e.g. 45k/5k for CIFAR, ~500 examples for GSM8K). The agent must make decisions on validation data
  only; the test split must stay untouched until final evaluation.
- For fast GPU training, convert CIFAR images to a uint8 tensor once (N×3×32×32) and keep on GPU
  (airbench style); per-sample PIL decoding is slow.
- GSM8K evaluation: extract the number after `####` in the gold answer; exact match on the
  final number in the model output (strip commas/`$`).
- Workspace has an **inode (file-count) quota** (~237k files for the project) — avoid writing
  thousands of small files (e.g., image folders, per-step checkpoints). Keep checkpoints few.
