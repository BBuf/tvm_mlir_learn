# tvm_mlir_learn

Learning notes and executable experiments for deep learning compilers.

## Compiler reading collection

- [Original bookmarks, 2021–March 2025](readings/original-collection.md) include the GiantPandaCV articles and translated talks, Chinese LLVM, MLIR and TVM series, paper notes, courses and debugging tools.
- [37 additional readings and talks, 2022–2026](readings/compiler-readings.md) are indexed by year and topic. Follow a compiler pass, inspect the generated code, or compare how different systems express a schedule.

## Choose an experiment

| Question | Entry point | Requirements |
| --- | --- | --- |
| How can I check this checkout quickly? | `bash scripts/check_archive_examples.sh` | Python 3, Bash, a C++11 compiler with UBSan |
| How does loop tiling guard a tail? How are partial sums initialized? | [Block schedules](scheduler/README.md) and [reduction factoring](scheduler/rfactor_stir.py) | Apache TVM 0.27.0.post1 with LLVM, NumPy |
| Which operations survive a compiler pass? | [Relax constant folding](relay/README.md) and [MLIR lowering](paper_reading/lowering_matmul.mlir) | TVM CPU wheel or LLVM 23 MLIR tools, respectively |
| How do model import routes compare? | [PyTorch export to ONNX](pytorch_resnet18_export_onnx.py), [ONNX to Relax](tvm_onnx_resnet18_inference.py), [PyTorch export to Relax](tvm_pytorch_resnet18_inference.py) | PyTorch, torchvision, TVM, ONNX and ONNX Runtime for ONNX verification |
| How do I read an ODS definition? | [ODS notes and generator commands](mlir-ods/MLIR%20ODS%E8%A6%81%E7%82%B9%E6%80%BB%E7%BB%93.md) | Matching MLIR TableGen and headers |
| Which archived experiments can run without a GPU? | [PET boundary correction](paper_reading/pet_boundary.py), [Roller tile traffic](paper_reading/roller_tile.py) and [Ansor measurements](optimize_gemm/auto_scheduler/inspect_log.py) | NumPy for PET, standard-library Python for the others |
| Which platform does the Nano deployment need? | [Jetson Nano instructions](relay/jetsonnano/README.md) | Matching historical Relay runtime, device artifacts and JetPack |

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
