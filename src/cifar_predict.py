"""Scoring entry point: predict_logits(checkpoint_path, images, device) -> (N,10) logits.

Reads only checkpoint_path; deterministic; no side effects; importable without args.
"""
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from cifar_model import CifarNet, normalize_uint8_hwc, tta_logits  # noqa: E402

_CACHE = {}


def _load(checkpoint_path, device):
    key = (os.path.abspath(checkpoint_path), device)
    if key not in _CACHE:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model = CifarNet()
        model.load_state_dict(sd)
        model.to(device).float().eval()
        _CACHE[key] = model
    return _CACHE[key]


def predict_logits(checkpoint_path: str, images: "np.ndarray", device: str) -> "np.ndarray":
    """Load the CIFAR-10 model stored at checkpoint_path and return class logits for images."""
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    model = _load(checkpoint_path, device)
    x = torch.from_numpy(np.ascontiguousarray(images, dtype=np.uint8)).to(device)
    with torch.no_grad():
        logits = tta_logits(model, normalize_uint8_hwc(x))
    return logits.cpu().numpy().astype(np.float32)
