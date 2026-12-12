# Four compiler investigations

[Reading collection](compiler-readings.md) · [Zhihu articles](zhihu-compiler-readings.md) · [Runnable examples](../README.md#choose-an-experiment)

Start with a question you can answer by inspecting a program. Each path ends with something to check. The 25 links below include nine engineering posts from 2026 and sixteen reference or tutorial pages. Links checked December 12, 2026. Dates refer to posts, and the documentation can change independently. The local TVM runs used the [LLVM-enabled 0.27.0.post1 environment](../compile_tvm_in_docker.md). Keep its imports when comparing it with the online TIRx examples.

| Question | Start here | What to save |
| --- | --- | --- |
| Why did an operator disappear? | [Capture and fusion](#1-capture-and-fusion) | The first IR where it disappears and a numerical check |
| How do 13 values fit into four partial sums? | [Reduction and layout](#2-reduction-and-layout) | The index expression, identity and final result |
| When can a buffer be reused? | [Storage and lifetime](#3-storage-and-lifetime) | Last reader, outstanding work and legal reuse point |
| Where did the result change? | [Regression diagnosis](#4-regression-diagnosis) | An isolated input, pipeline and check that fails before the fix |

## 1. Capture and fusion

**Start with a counterexample.** Run `python relay/relax_fold_constant.py` from the repository root. The [script](../relay/relax_fold_constant.py) visits the calls on both sides of a single pass. The two constant vectors add to `[5, 1, -4]`. Multiplication still needs a runtime argument.

| Observation on CPU | Before FoldConstant | After FoldConstant |
| --- | --- | --- |
| Relax call counts | 1 add, 1 multiply | 1 multiply |
| Result for `[2, -3, 7]` | `[10, -3, -28]` | `[10, -3, -28]` |

The missing add here was evaluated by the compiler. To diagnose an unfamiliar graph, inspect the new operand of the multiply before attributing the disappearance to fusion.

1. **Establish what was captured.** In [PyTorch 2.15, torch.export](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export.html), follow the shared batch dimension in the `dynamic_shapes` example. Then open [this repository’s PyTorch frontend](../tvm_pytorch_resnet18_inference.py) and identify where an example input is passed to export. The local call supplies no dynamic-shape specification.
2. **Identify a graph break.** William Wen’s [Nested Graph Breaks](https://docs.pytorch.org/devlogs/dynamo/2026-05-13-dynamo-nested-graph-breaks-update/) (May 13) explains how resuming a nested call changes graph boundaries in Dynamo. Compare per-graph operation counts with the number of operations executed. The article studies `torch.compile`. An export that cannot capture the full program has different failure behavior.
3. **Watch the boundary move into TVM.** In [Transforming Relax programs](https://tvm.apache.org/docs/deep_dive/relax/tutorials/relax_transformation.html), find the first `call_tir` after legalization. Follow the matmul, add and ReLU into their fused function. Pair it with [Operator Fusion](https://tvm.apache.org/docs/arch/fusion.html) to distinguish deciding which operators belong together (`FuseOps`) from combining tensor functions (`FuseTIR`). The tutorial uses its own model.
4. **Change the boundary deliberately.** Jessica Zhong and collaborators describe a different choice in [Local Compile in TorchTitan](https://docs.pytorch.org/devlogs/distributed/2026-12-10-local-compile-in-torchtitan/) (December 10). Trace the RMSNorm, gate and cast example. Mark which intermediate tensors an eager implementation would write and read between launches. Check which surrounding operations stay eager.

**Check your reading.** If a call vanished, look for a replacement constant, a call into a generated function, or a transition back to Python. A count of nodes in one graph alone cannot distinguish these cases.

## 2. Reduction and layout

**Predict the output first.** The [factored row sum](../scheduler/rfactor_stir.py) splits the reduction by four. Which values contribute to the first partial sum, 1 through 4 or 1, 5, 9 and 13? Run this from the repository root.

```sh
python - <<'PY'
import numpy as np
import tvm
from scheduler.rfactor_stir import factor_row_sum

mod = factor_row_sum(1, 13)
print(mod.script())
x = np.arange(1, 14, dtype="float32").reshape(1, 13)
partials = [int(x[0, i::4].sum()) for i in range(4)]
out = tvm.runtime.empty((1,), "float32", tvm.cpu())
tvm.compile(mod, target="llvm")["main"](tvm.runtime.tensor(x), out)
print("reference partials", partials, "compiled total", out.numpy().tolist())
assert partials == [28, 18, 21, 24]
np.testing.assert_array_equal(out.numpy(), [sum(partials)])
PY
```

The CPU build printed this final line.

```text
reference partials [28, 18, 21, 24] compiled total [91.0]
```

The printed IR indexes the input as `4 * k_0 + k_1` and the temporary as `sum_rf[i, k_1]`. Holding `k_1` fixed gives each row below. The reference computes the partials independently in NumPy. Only the final sum is read from compiled code.

| Partial index | Contributions, including zero padding | Sum |
| --- | --- | ---: |
| 0 | 1 + 5 + 9 + 13 | 28 |
| 1 | 2 + 6 + 10 + 0 | 18 |
| 2 | 3 + 7 + 11 + 0 | 21 |
| 3 | 4 + 8 + 12 + 0 | 24 |

1. **Read the transformation.** The [TVM TensorIR transformation tutorial](https://tvm.apache.org/docs/deep_dive/tensor_ir/tutorials/tir_transformation.html) takes a matmul and ReLU through loop tiling, producer/consumer placement and reduction decomposition. Read its final schedule trace backwards. Find the step that separates initialization from updates. Compare with the local `rfactor` call, which creates an extra partial-sum dimension.
2. **Translate the question into MLIR.** In [Structured Linalg operations](https://mlir.llvm.org/docs/Tutorials/transform/Ch0/), use the contraction’s indexing maps to locate the reduction iterator. Then follow [Combining existing transformations](https://mlir.llvm.org/docs/Tutorials/transform/Ch1/) until a consumed handle is used again. Which result handle now denotes the transformed operation?
3. **Separate a logical index from a hardware lane.** Try a coordinate in the [TIRx Tensor Layout demo](https://tvm.apache.org/docs/tirx/layout.html) and trace it to the named physical axes. In [IREE Lowering Configs](https://iree.dev/developers/lowering-config/), compare `lane_basis` with `subgroup_basis` on a reduction. Four logical partials in the CPU example establish no GPU lane mapping.
4. **Read the layout in both directions.** In [Triton Linear Layout: Examples](https://www.lei.chat/posts/triton-linear-layout-examples/) (January 10), Lei Zhang composes index mappings and follows data from a distributed layout to shared memory. His [Triton Bespoke Layouts](https://www.lei.chat/posts/triton-bespoke-layouts/) (January 25) gives the other view. Pick a blocked layout and distinguish the work owned by a thread from the placement of values in shared memory.

**Check your reading.** Inspect the existing script’s width-1 case. Only the first partial can receive a real value. An empty partial must still contribute zero.

## 3. Storage and lifetime

Start with [the MLIR matmul](../paper_reading/lowering_matmul.mlir). Its output is a caller-provided memref. A 2 × 3 all-ones matrix times a 3 × 4 all-ones matrix contributes 3 to each output element. An output initialized to 7 therefore ends at 10. This hand calculation depends on the old output being read.

| Read in order | Question to answer |
| --- | --- |
| [MLIR Bufferization](https://mlir.llvm.org/docs/Bufferization/) | In the destination-passing examples, find a later read of the old tensor that would conflict with an in-place update. The local matmul already uses memrefs, so read the tensor examples here to study the earlier decision. |
| [IREE November roundup](https://iree.dev/blog/2026-12-01-iree-ecosystem-roundup-november-2026/) (December 1) | Separate the packed constant weights in the 3.14 release from the proposal for carrying storage encodings across compiler boundaries. Which parts require a consumer that understands the layout? |
| [Making torch_remat work in TorchTitan](https://docs.pytorch.org/devlogs/distributed/2026-11-19-torch-remat-in-torchtitan/), Animesh Jain (November 19) | Draw the tensor shapes on both sides of a collective. Saving fewer activations may replay communication or repeat a side effect. Identify which state must be preserved. |
| [Cross-stream memory management](https://docs.pytorch.org/devlogs/eager/2026-09-29-cross-stream-memory-without-record-stream/), Wei Feng (September 29) | Draw the producer and consumer queues. Mark the last consumer use, its completion event and the point at which the producer can safely overwrite storage. Explain why ordering the initial read alone leaves a reuse hazard. |
| [NVFP4 inference in vLLM with TorchInductor](https://docs.pytorch.org/devlogs/inductor/2026-11-24-nvgemm-nvfp4-vllm/), Michael Lazos (November 24) | In the candidate-measurement section, track which weight and scale buffers rotate, which layouts are retained and how graph replay is amortized. A cache-sensitive ranking needs the measurement conditions alongside it. |

**Check your reading.** For any proposed reuse, record which old value is still observable and what orders the next write after the last read. For a performance claim, also record whether the timed runs reuse the same addresses. None of the GPU measurements in these posts were reproduced by the CPU examples here.

## 4. Regression diagnosis

Use the [existing MLIR lowering walkthrough](../README.md#follow-one-matrix-multiply-through-lowering) as the baseline. A useful check is that the value loaded from C participates in the addition and that the sum is stored back to the same element. Counting three loops would also accept a broken lowering that overwrote C with just the final product.

1. **Choose a dump boundary.** In [TVM Code Generation](https://tvm.apache.org/docs/arch/codegen.html), follow target dispatch into the LLVM and source-code families. In [MLIR Pass Infrastructure](https://mlir.llvm.org/docs/PassManagement/), find the IR printing flags and local reproducer generation. In [OpenXLA’s HLO dump guide](https://openxla.org/xla/hlo_dumps), use the pass-name regex to narrow down snapshots. These are alternative tools for their respective stacks.
2. **Locate the first divergent value.** [IREE model development debugging](https://iree.dev/developers/debugging/model-development/) distinguishes VM execution tracing from tracing a dispatch’s tensors. The [GPU debugging playbook](https://iree.dev/developers/debugging/gpu/) explains how to isolate a dispatch, compare against a CPU path and try a different lowering pipeline. Keep the inputs and output tolerance fixed.
3. **Write the smallest check that preserves the failure.** The [MLIR Testing Guide](https://mlir.llvm.org/getting_started/TestingGuide/) distinguishes diagnostics, textual IR checks and integration tests. Read [FileCheck](https://llvm.org/docs/CommandGuide/FileCheck.html) alongside it. A `CHECK-LABEL` can isolate the target function. Reuse captured SSA names to assert data dependencies. A `CHECK-NOT` only excludes a match within its checked interval.
4. **Verify the runner, too.** In [Improving lit](https://blog.llvm.org/posts/2026-gsoc-improving-lit/) (October 12), Prasoon Kumar tracks a regression visible at high core counts. Compare the cost of repeatedly scanning the pending work with registering a completion callback. Separate time spent scheduling tests from time spent inside the compiler.

**Save a reproducible report.** Include the input, compiler revision, target, pass pipeline, first differing IR or tensor and the expected result. For the matmul, a nonzero initial C helps distinguish an accumulation error from a missing product.
