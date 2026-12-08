"""Export ResNet-18. Use --weights none for an offline compiler fixture."""
import argparse
from pathlib import Path

import numpy as np
import onnx
import torch

from resnet_inputs import CAT_IMAGE, check_logits, image_tensor, make_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=CAT_IMAGE)
    parser.add_argument("--weights", choices=("imagenet", "none"), default="imagenet")
    parser.add_argument("--output", type=Path, default=Path("resnet18.onnx"))
    parser.add_argument("--verify", action="store_true", help="Compare against CPU ONNX Runtime")
    args = parser.parse_args()
    model = make_model(args.weights)
    image = image_tensor(args.image)
    with torch.inference_mode():
        reference = check_logits(model(image).numpy(), "PyTorch")
        torch.onnx.export(
            model, (image,), str(args.output), input_names=["image"], output_names=["logits"],
            dynamo=True, opset_version=18, external_data=False,
        )
    onnx.checker.check_model(str(args.output))
    if args.verify:
        import onnxruntime as ort

        session = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
        actual, = session.run(["logits"], {"image": image.numpy()})
        check_logits(actual, "ONNX Runtime", expected_shape=reference.shape)
        np.testing.assert_allclose(actual, reference, rtol=1e-4, atol=2e-5)
    print(f"{args.output}  top-1 class index {reference.argmax(axis=1).item()}")


if __name__ == "__main__":
    main()
