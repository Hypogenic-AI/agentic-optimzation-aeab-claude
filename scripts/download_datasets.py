from datasets import load_dataset
import json, os
specs = {"cifar10": ("uoft-cs/cifar10", None), "cifar100": ("uoft-cs/cifar100", None),
         "fashion_mnist": ("zalando-datasets/fashion_mnist", None), "gsm8k": ("openai/gsm8k", "main")}
for name, (hf, cfg) in specs.items():
    ds = load_dataset(hf, cfg)
    ds.save_to_disk(f"datasets/{name}")
    print(name, {k: len(v) for k, v in ds.items()}, ds["train"].features)
    os.makedirs(f"datasets/{name}/samples", exist_ok=True)
    rows = ds["train"].select(range(3))
    out = [{k: (str(v) if not isinstance(v, (int, str, float)) else v) for k, v in r.items() if k not in ("img","image")} for r in rows]
    json.dump(out, open(f"datasets/{name}/samples/samples.json","w"), indent=2)
