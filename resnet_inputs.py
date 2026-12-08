"""Inputs shared by the ResNet-18 compiler examples."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18


CAT_IMAGE = Path(__file__).with_name("cat.png")


def image_tensor(path):
    with Image.open(path) as image:
        return ResNet18_Weights.DEFAULT.transforms()(image.convert("RGB")).unsqueeze(0)


def make_model(weights):
    if weights == "imagenet":
        return resnet18(weights=ResNet18_Weights.DEFAULT).eval()
    if weights != "none":
        raise ValueError(f"Unknown weights: {weights}")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        return resnet18(weights=None).eval()


def check_logits(values, backend, *, expected_shape=None):
    """Return finite scores for one image or raise before parity/classification."""
    values = np.asarray(values)
    if values.ndim != 2 or values.shape[0] != 1 or values.shape[1] == 0:
        raise ValueError(f"{backend}: expected one nonempty row of logits, got {values.shape}")
    if expected_shape is not None and values.shape != expected_shape:
        raise ValueError(f"{backend}: expected logits shape {expected_shape}, got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError(f"{backend}: non-finite logits")
    return values
