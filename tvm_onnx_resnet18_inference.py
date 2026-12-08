"""Compile a local, trusted ResNet-18 ONNX model for LLVM with TVM 0.27."""
import argparse
from pathlib import Path

import numpy as np
import onnx
import tvm
from tvm import relax
from tvm.relax.frontend.onnx import from_onnx

from resnet_inputs import CAT_IMAGE, check_logits, image_tensor


def single_input_name(model):
    params = {initializer.name for initializer in model.graph.initializer}
    names = [value.name for value in model.graph.input if value.name not in params]
    if len(names) != 1:
        raise ValueError(f"Expected one image input, found {names}")
    return names[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("resnet18.onnx"))
    parser.add_argument("--image", type=Path, default=CAT_IMAGE)
    parser.add_argument("--verify", action="store_true", help="Compare every logit against ONNX Runtime")
    args = parser.parse_args()
    onnx.checker.check_model(str(args.model))
    model = onnx.load(str(args.model))
    name = single_input_name(model)
    image = image_tensor(args.image).numpy()
    mod = from_onnx(model, shape_dict={name: image.shape})
    vm = relax.VirtualMachine(tvm.compile(mod, target="llvm"), tvm.cpu())
    actual = check_logits(vm["main"](tvm.runtime.tensor(image)).numpy(), "TVM")
    if args.verify:
        import onnxruntime as ort

        session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
        reference, = session.run(None, {name: image})
        check_logits(reference, "ONNX Runtime", expected_shape=actual.shape)
        np.testing.assert_allclose(actual, reference, rtol=2e-4, atol=3e-5)
    print(f"Input {name}: logits {actual.shape}, top-1 class index {actual.argmax(axis=1).item()}")


if __name__ == "__main__":
    main()
