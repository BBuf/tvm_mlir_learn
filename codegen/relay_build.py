"""Generate ResNet-18 in the historical Relay environment (TVM v0.8.0)."""

from tvm import relay
from tvm.relay import testing
import tvm

# Resnet18 workload
resnet18_mod, resnet18_params = relay.testing.resnet.get_workload(num_layers=18)


with tvm.transform.PassContext(opt_level=0):
    factory = relay.build(resnet18_mod, target="llvm", params=resnet18_params)

# print relay ir
print(resnet18_mod.astext(show_meta_data=False))

# print source code
print(factory.get_lib().get_source())
