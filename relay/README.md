## Run a current pass with TVM 0.27

From the repository root, run `python relay/relax_fold_constant.py` with the LLVM-enabled CPU wheel. The example visits the actual call nodes around the pass. Two constant vectors can be added before execution, while multiplying their sum by a runtime argument must remain in the module. Both versions execute and check all output elements. The original Relay tutorial below describes the earlier IR and pass API. [Current Relax implementation](https://github.com/apache/tvm/blob/v0.27.0.post1/src/relax/transform/fold_constant.cc)

The CPU example prints these right-hand sides around `FoldConstant`. The first
constant in the **after** module contains the elementwise sum `[5, 1, -4]`.

| Before | After |
| --- | --- |
| `R.add(metadata["ir.GenericConst"][0], metadata["ir.GenericConst"][1])` | Folded during compilation |
| `R.multiply(x, lv)` | `R.multiply(x, metadata["ir.GenericConst"][0])` |

For input `[2, -3, 7]` both compiled modules must return `[10, -3, -28]`.
The CPU workflow also executes the tiled matmul and factored reduction examples.

# TVM Realy Learn

## 1. Overview
Learn TVM Relay, include how to use relay build a network, introduction of tvm pass infra, how to run a dl network in jetsonnano, 
how to autotune(by AutoTVM) conv2d op in target(2080Ti, JetsonNano) and so on.


## 2. Scripts
+ `simplenet.py`: how to use relay build a conv+bn+relu simplenet.
+ `tvm_relay_cuda.py`: how to autotune(by AutoTVM) conv2d op in target(2080Ti, JetsonNano).
+ `use_pass_infra.py`: introdction of tvm pass infra and how to define a pass in python level.
+ `jetsonnao`: how to use tvm relay in jetsonnano.

## 3. requirements

```sh
tvm == 0.8.0.dev
psutil 
xgboost 
tornado 
cloudpickle
```
