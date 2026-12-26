# tvm_mlir_learn

I keep my TVM and MLIR notes here alongside the programs I use to read compiler output. One small detail is easy to miss in [the two matmul examples](#follow-one-matrix-multiply-through-lowering). Both update C with a multiply-add. If C starts at 7, why does one give 3 and the other 10?

## Choose an experiment

Run commands from the repository root. The [CPU workflow](.github/workflows/archive-cpu.yml) has two independent jobs.

**Without TVM**, run `bash scripts/check_archive_examples.sh` with Bash, Python 3 and a C++11 compiler with UBSan. It reads [70 archived Ansor trials](optimize_gemm/auto_scheduler/inspect_log.py), checks a [tile traffic estimate](paper_reading/roller_tile.py) and runs the [4×4 GEMM kernel on five shapes](optimize_gemm/how_to_optimize_gemm/test_fringe.cpp). The last case has K = 0. Even with no products to add, the caller’s initial C and the padding at the end of each row must survive.

**With TVM**, use the [LLVM-enabled TVM wheel](compile_tvm_in_docker.md#try-the-wheel-first). The four scripts below ran on macOS arm64 on December 26, 2026 with Python 3.11, Apache TVM 0.27.0.post1 and NumPy 2.4.6.

```sh
python scheduler/tile_stir.py
python scheduler/audit_tiles.py
python scheduler/rfactor_stir.py
python relay/relax_fold_constant.py
```

- [Tiling](scheduler/README.md) explains why the 5 × 3 output needs 105 of the 224 candidate updates. [Factoring a reduction](readings/compiler-engineering.md#2-reduction-and-layout) shows why the first partial sum of 1 through 13 is 28.
- [Constant folding](relay/README.md) shows where an add went. Feed the compiled function three ones to recover the constant hidden by the IR printer.

## Follow one matrix multiply through lowering

[This MLIR function](paper_reading/lowering_matmul.mlir) takes three memrefs from its caller. Suppose A and B contain ones and C starts at 7. Each dot product adds 3, so the first element of C should end at 10. Zero C before the call if you want just the product.

```mlir
linalg.matmul ins(%a, %b : memref<2x3xf32>, memref<3x4xf32>)
              outs(%c : memref<2x4xf32>)
```

The loop dump below illustrates the first pass in the [LLVM 23 walkthrough](paper_reading/MLIR%3A%20A%20Complier%20Infrastructure%20for%20the%20End%20of%20Moore%27s%20Law.md). The command uses the standalone MLIR tools.

```sh
mlir-opt paper_reading/lowering_matmul.mlir -convert-linalg-to-loops
```

The three `scf.for` loops run 2, 4 and 3 times respectively. The clue is `%2`. The first iteration reads the caller’s value, and the store feeds the next iteration.

```mlir
%0 = memref.load %arg0[%arg3, %arg5] : memref<2x3xf32>
%1 = memref.load %arg1[%arg5, %arg4] : memref<3x4xf32>
%2 = memref.load %arg2[%arg3, %arg4] : memref<2x4xf32>
%3 = arith.mulf %0, %1 : f32
%4 = arith.addf %2, %3 : f32
memref.store %4, %arg2[%arg3, %arg4] : memref<2x4xf32>
```

Now try [the TVM version](scheduler/README.md#does-c-keep-its-old-value) with the same inputs. The original and tiled versions both write 3 to every element. The reduction has its own initializer, visible in the printed `T.init()` block.

## Reproduce the model frontend comparison

Use the TVM environment above. The Dynamo ONNX exporter needs `onnxscript`. With `--weights none`, both PyTorch entry points initialize ResNet-18 with seed 0 and read the local [cat image](cat.png). The ONNX file takes about 45 MiB.

```sh
python -m pip install torch==2.16.0 torchvision==0.29.2 pillow==13.0.0 \
    onnx==1.24.0 onnxscript==0.7.2 onnxruntime==1.32.0
python pytorch_resnet18_export_onnx.py --weights none --output resnet18.onnx --verify
python tvm_onnx_resnet18_inference.py --model resnet18.onnx --verify
python tvm_pytorch_resnet18_inference.py --weights none --repeats 2
```

All three comparisons passed on the same Mac with the versions above (`OMP_NUM_THREADS=2`, `TVM_NUM_THREADS=2`). Each script reported class index 238. The useful check is the agreement across all 1,000 logits.

| Script | Values compared |
| --- | --- |
| [Export to ONNX](pytorch_resnet18_export_onnx.py) | ONNX Runtime against PyTorch eager |
| [Import ONNX into Relax](tvm_onnx_resnet18_inference.py) | TVM against ONNX Runtime on the same file |
| [Import a PyTorch ExportedProgram](tvm_pytorch_resnet18_inference.py) | TVM against PyTorch eager, bypassing ONNX |

Random weights make the class index meaningless as a prediction. For ImageNet labels, replace both occurrences of `--weights none` with `--weights imagenet` and rerun the three scripts in order. The last script warms each callable once before timing. Its median excludes export and compilation.

## Compiler reading collection

- [Four worked examples](readings/compiler-engineering.md) connect graph capture, reduction order, buffer reuse and compiler regressions to the code above.
- [Original bookmarks, 2021–March 2025](readings/original-collection.md) include GiantPandaCV articles, translations, courses and debugging tools.
- [43 readings and talks, 2022–2026](readings/compiler-readings.md) are organized by year. [46 articles and answers on Zhihu](readings/zhihu-compiler-readings.md) are grouped by topic.

The [ODS notes](mlir-ods/MLIR%20ODS%E8%A6%81%E7%82%B9%E6%80%BB%E7%BB%93.md) use MLIR TableGen and matching headers. For a small example with just NumPy, [PET’s boundary correction](paper_reading/pet_boundary.py) shows how packing two images changes the values at their seam.

Older examples include [TE schedules](scheduler), [code generation](codegen), [Relay and Jetson Nano](relay/README.md#relay-and-autotvm-archive), [dataflow and control flow](dataflow_controlflow) and [TorchScript](torchscript).

## Related repositories

- [CUDA and GPU optimization](https://github.com/BBuf/how-to-optim-algorithm-in-cuda)
- [Deep learning framework notes](https://github.com/BBuf/how-to-learn-deep-learning-framework)
