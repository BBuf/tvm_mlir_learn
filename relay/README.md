# Constant folding in Relax

Run `python relay/relax_fold_constant.py` from the repository root with the [TVM 0.27.0.post1 CPU wheel](../compile_tvm_in_docker.md#try-the-wheel-first).

[The script](relax_fold_constant.py) builds `x * ([2, -1, 0] + [3, 2, -4])`. Before [FoldConstant](https://github.com/apache/tvm/blob/v0.27.0.post1/src/relax/transform/fold_constant.cc) there are two calls. After the pass there is only a multiply.

| Before | After |
| --- | --- |
| `R.add(metadata["ir.GenericConst"][0], metadata["ir.GenericConst"][1])` | The compiler evaluates the addition. |
| `R.multiply(x, lv)` | `R.multiply(x, metadata["ir.GenericConst"][0])` |

The index `[0]` belongs to each printed module’s own metadata table. Its value has changed. To see what the second module multiplies by, pass in three ones.

```sh
python - <<'PY'
import numpy as np
import tvm
from tvm import relax
from relay.relax_fold_constant import build_module

mod = relax.transform.FoldConstant()(build_module())
vm = relax.VirtualMachine(tvm.compile(mod, target="llvm"), tvm.cpu())
print(vm["main"](tvm.runtime.tensor(np.ones(3, dtype="float32"))).numpy())
PY
```

The result is `[5, 1, -4]`. The script also compiles both versions and checks two inputs. All zeros would pass with any finite multiplier. The second input, `[2, -3, 7]`, checks all three coefficients and gives `[10, -3, -28]`.

## Relay and AutoTVM archive

The earlier examples here use the TVM 0.8.0.dev APIs. Keep that environment separate from the Relax example.

- [simplenet.py](simplenet.py) builds a convolution, batch normalization and ReLU in Relay.
- [use_pass_infra.py](use_pass_infra.py) defines and runs Relay passes in Python.
- [tune_relay_cuda.py](tune_relay_cuda.py) extracts the ResNet-50 convolutions for AutoTVM. The checked-in target is `nvidia/jetson-nano` with `sm_53`. Check both settings before trying another GPU. The original tuning setup also used `psutil`, `xgboost`, `tornado` and `cloudpickle`.
- [Jetson Nano deployment](jetsonnano/README.md) describes the device setup and the model artifacts.
