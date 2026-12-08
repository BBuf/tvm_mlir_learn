"""Inputs shared by the ResNet-18 compiler examples."""
from pathlib import Path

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
