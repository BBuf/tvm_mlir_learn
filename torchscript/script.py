"""Compare historical TorchScript scripting and tracing on a shape-dependent branch."""
import io

import torch
from torch import nn


class MyModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 3, 3)
        self.conv2 = nn.Conv2d(2, 3, 3)

    def forward(self, x):
        if x.size(1) == 1:
            return self.conv1(x)
        return self.conv2(x)


def main():
    torch.manual_seed(0)
    model = MyModule().eval()
    one = torch.rand(1, 1, 8, 8)
    two = torch.rand(1, 2, 8, 8)
    scripted = torch.jit.script(model)
    traced = torch.jit.trace(model, one)
    with torch.no_grad():
        torch.testing.assert_close(traced(one), model(one))
        try:
            traced(two)
        except RuntimeError as error:
            if "channel" not in str(error):
                raise
        else:
            raise AssertionError("Tracing unexpectedly preserved the second convolution")

        # Only load bytes produced by this example.
        buffer = io.BytesIO()
        torch.jit.save(scripted, buffer)
        buffer.seek(0)
        restored = torch.jit.load(buffer)
        for image in (one, two):
            torch.testing.assert_close(scripted(image), model(image))
            torch.testing.assert_close(restored(image), model(image))
    print(scripted.code)


if __name__ == "__main__":
    main()
