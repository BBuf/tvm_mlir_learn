# tvm_mlir_learn

Learning notes and executable experiments for deep learning compilers.

## Compiler reading collection

- [Original bookmarks, 2021–March 2025](readings/original-collection.md) include the GiantPandaCV articles and translated talks, Chinese LLVM, MLIR and TVM series, paper notes, courses and debugging tools.
- [43 additional readings and talks, 2022–2026](readings/compiler-readings.md) are indexed by year and topic. Follow a compiler pass, inspect the generated code, or compare how different systems express a schedule.
- [46 compiler articles and answers on Zhihu, 2017–2026](readings/zhihu-compiler-readings.md) cover Relay and Relax, tensor scheduling, MLIR and IREE lowering, LLVM passes and Triton layouts.

## Choose an experiment

| Question | Entry point | Requirements |
| --- | --- | --- |
| How can I check this checkout quickly? | `bash scripts/check_archive_examples.sh` | Python 3, Bash, a C++11 compiler with UBSan |
| How does loop tiling guard a tail? How are partial sums initialized? | [Audit the generated tile predicate](scheduler/README.md) and [factor a reduction](scheduler/rfactor_stir.py) | Apache TVM 0.27.0.post1 with LLVM, NumPy |
| Which operations survive a compiler pass? | [Relax constant folding](relay/README.md) and [MLIR lowering](paper_reading/lowering_matmul.mlir) | TVM CPU wheel or LLVM 23 MLIR tools, respectively |
| How do model import routes compare? | [PyTorch export to ONNX](pytorch_resnet18_export_onnx.py), [ONNX to Relax](tvm_onnx_resnet18_inference.py), [PyTorch export to Relax](tvm_pytorch_resnet18_inference.py) | PyTorch, torchvision, TVM, ONNX and ONNX Runtime for ONNX verification |
| How do I read an ODS definition? | [ODS notes and generator commands](mlir-ods/MLIR%20ODS%E8%A6%81%E7%82%B9%E6%80%BB%E7%BB%93.md) | Matching MLIR TableGen and headers |
| Which archived experiments can run without a GPU? | [PET boundary correction](paper_reading/pet_boundary.py), [Roller tile traffic](paper_reading/roller_tile.py) and [Ansor measurements](optimize_gemm/auto_scheduler/inspect_log.py) | NumPy for PET, standard-library Python for the others |
| Which platform does the Nano deployment need? | [Jetson Nano instructions](relay/jetsonnano/README.md) | Matching historical Relay runtime, device artifacts and JetPack |

## Follow one matrix multiply through lowering

The following operation multiplies a 2 × 3 matrix by a 3 × 4 matrix and adds into the caller’s 2 × 4 output buffer. Initialize that buffer to zero to compute a plain matrix product.

```mlir
linalg.matmul ins(%a, %b : memref<2x3xf32>, memref<3x4xf32>)
              outs(%c : memref<2x4xf32>)
```

[Open the input module](paper_reading/lowering_matmul.mlir). Run the following from the repository root with LLVM 23 MLIR tools.

```sh
mlir-opt paper_reading/lowering_matmul.mlir -convert-linalg-to-loops
```

The pass emits three `scf.for` loops with trip counts 2, 4 and 3. Inside the reduction loop, the generated code reads the partial sum, accumulates one product, and writes back to the same element.

```mlir
%0 = memref.load %arg0[%arg3, %arg5] : memref<2x3xf32>
%1 = memref.load %arg1[%arg5, %arg4] : memref<3x4xf32>
%2 = memref.load %arg2[%arg3, %arg4] : memref<2x4xf32>
%3 = arith.mulf %0, %1 : f32
%4 = arith.addf %2, %3 : f32
memref.store %4, %arg2[%arg3, %arg4] : memref<2x4xf32>
```

[Continue from loops to the LLVM dialect](paper_reading/MLIR%3A%20A%20Complier%20Infrastructure%20for%20the%20End%20of%20Moore%27s%20Law.md) for the next pass and its output.

## Reproduce the model frontend comparison

After preparing a CPU environment, run the following commands from the repository root. The offline fixture uses the same seeded weights and local cat image in the two model routes. Both routes check every output logit. The ONNX artifact is about 45 MiB; choose an output directory with space for it.

```sh
python pytorch_resnet18_export_onnx.py --weights none --output resnet18.onnx --verify
python tvm_onnx_resnet18_inference.py --model resnet18.onnx --verify
python tvm_pytorch_resnet18_inference.py --weights none --repeats 2
```

Use `--weights imagenet` when class labels are needed. The release-pinned [TVM setup](compile_tvm_in_docker.md) explains the LLVM check. The earlier TE, Relay, AutoTVM and TorchScript material remains available under [scheduler](scheduler), [codegen](codegen), [relay](relay), [dataflow and control flow](dataflow_controlflow) and [torchscript](torchscript). When comparing code across releases, look at the namespace and emitted IR as well as the computation. The November 2026 TVM design note describes the current TIRx direction. [TVM project blog](https://tvm.apache.org/2026/11/03/rethinking-abstractions-in-the-agentic-era)

## Related repositories

- [CUDA and GPU optimization](https://github.com/BBuf/how-to-optim-algorithm-in-cuda)
- [Deep learning framework notes](https://github.com/BBuf/how-to-learn-deep-learning-framework)
