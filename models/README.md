# Local model weights (not committed)

Downloaded with `hf download <id> --local-dir models/<name>`.

| Dir | HF id | Size | Role |
|-----|-------|------|------|
| Qwen2.5-0.5B-Instruct | Qwen/Qwen2.5-0.5B-Instruct | ~1 GB | Post-training target (cheap SFT / GRPO on GSM8K) |
| Qwen2.5-1.5B | Qwen/Qwen2.5-1.5B (base) | ~2.9 GB | Post-training target (SFT on GSM8K from base) |
| Qwen2.5-7B-Instruct | Qwen/Qwen2.5-7B-Instruct | ~15 GB | **Local agent / controller LLM** (no external LLM API key in env) |

Load: `AutoModelForCausalLM.from_pretrained("models/Qwen2.5-0.5B-Instruct", torch_dtype="bfloat16")`.
