"""Run a PyTorch ExportedProgram in TVM Relax on LLVM and compare CPU inference."""
import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
import tvm
from torchvision.models import ResNet18_Weights
from tvm import relax
from tvm.relax.frontend.torch import from_exported_program

from resnet_inputs import CAT_IMAGE, check_logits, image_tensor, make_model


def time_cpu_call(call, repeats):
    call()
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        call()
        samples.append((perf_counter() - start) * 1000)
    return median(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", choices=("imagenet", "none"), default="imagenet")
    parser.add_argument("--image", type=Path, default=CAT_IMAGE)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    model = make_model(args.weights)
    image = image_tensor(args.image)
    program = torch.export.export(model, (image,))
    mod = from_exported_program(program, unwrap_unit_return_tuple=True)
    vm = relax.VirtualMachine(tvm.compile(mod, target="llvm"), tvm.cpu())
    image_tvm = tvm.runtime.tensor(image.numpy())

    def run_tvm():
        return vm["main"](image_tvm)

    with torch.inference_mode():
        reference = check_logits(model(image).numpy(), "PyTorch")
        actual = check_logits(run_tvm().numpy(), "TVM", expected_shape=reference.shape)
        np.testing.assert_allclose(actual, reference, rtol=2e-4, atol=3e-5)
        for name, call in (("PyTorch eager", lambda: model(image)), ("TVM Relax", run_tvm)):
            print(f"{name} CPU median ({args.repeats} runs): {time_cpu_call(call, args.repeats):.3f} ms")
    index = actual.argmax(axis=1).item()
    print(f"top-1 class index {index}")
    if args.weights == "imagenet":
        print(ResNet18_Weights.DEFAULT.meta["categories"][index])


if __name__ == "__main__":
    main()
