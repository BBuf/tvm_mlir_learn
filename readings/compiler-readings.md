# Compiler readings, 2022–2026

43 additions to the [original reading collection](original-collection.md), selected through December 8, 2026. Dates refer to the linked publication, talk or course edition. BBuf’s personal notes use the earliest dated copy in his repository, including earlier paths. Titles follow the source language.

For hands-on study, see [four compiler investigations](compiler-engineering.md). The companion guide adds 25 sources, including nine engineering posts from 2026, with exercises on graph capture, reductions, buffer lifetime and regression diagnosis. Its entries are separate from the annual counts below.

[2022](#2022) · [2023](#2023) · [2024](#2024) · [2025](#2025) · [2026](#2026)

| Topic | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | --- | --- | --- | --- |
| Talks and course lessons | [1](#talks-and-course-lessons-in-2022) | [1](#talks-and-course-lessons-in-2023) | — | [2](#talks-and-course-lessons-in-2025) | [2](#talks-and-course-lessons-in-2026) |
| GiantPandaCV and BBuf notes | — | [4](#giantpandacv-notes-in-2023) | [1](#giantpandacv-notes-in-2024) | [2](#bbuf-notes-in-2025) | [2](#bbuf-notes-in-2026) |
| LLVM and code generation | [2](#llvm-and-code-generation-in-2022) | — | [1](#llvm-and-code-generation-in-2024) | [1](#llvm-and-code-generation-in-2025) | [1](#llvm-and-code-generation-in-2026) |
| TVM and MLC | — | [2](#tvm-and-mlc-in-2023) | [1](#tvm-and-mlc-in-2024) | [1](#tvm-and-mlc-in-2025) | [2](#tvm-and-mlc-in-2026) |
| MLIR and IREE | — | [2](#mlir-and-iree-in-2023) | — | [2](#mlir-and-iree-in-2025) | [2](#mlir-and-iree-in-2026) |
| Compiler designs and papers | [1](#compiler-designs-and-papers-in-2022) | [1](#compiler-designs-and-papers-in-2023) | [2](#compiler-designs-and-papers-in-2024) | [2](#compiler-designs-and-papers-in-2025) | [2](#compiler-designs-and-papers-in-2026) |
| Compiler tools | — | — | [2](#compiler-tools-in-2024) | — | [1](#compiler-tools-in-2026) |

## 2022

### Talks and course lessons in 2022

- **Matthias Springer and Nicolas Vasilache** (2022-01-13). Trace a tensor update to a buffer write. The read-after-write diagrams show when an in-place update would overwrite a value another operation still needs. [One-Shot Function Bufferization of Tensor Programs](https://mlir.llvm.org/OpenMeetings/2022-01-13-One-Shot-Bufferization.pdf)

### LLVM and code generation in 2022

- **Fangrui Song (MaskRay)** (2022-07-10). Follow a RISC-V call as the linker shortens its instruction sequence. Symbol anchors explain how lld keeps later relocations and alignment correct when bytes disappear. [RISC-V linker relaxation in lld](https://maskray.me/blog/riscv-linker-relaxation-in-lld)
- **Nikita Popov** (2022-12-20). The opaque-pointer migration explains why the frontend must remember pointee types and why unnecessary pointer bitcasts used to obstruct optimization. Compare the LLVM IR before and after. [This year in LLVM (2022)](https://www.npopov.com/2022/12/20/This-year-in-LLVM-2022.html)

### Compiler designs and papers in 2022

- **Yuka Ikarashi, Gilbert Louis Bernstein et al.** (2022-06-17, PLDI talk date). The accelerator example takes a reference computation through loop transformations and instruction replacement. Follow which properties Exo checks as the author edits the schedule. [Exocompilation for Productive Programming of Hardware Accelerators](https://www.cs.cornell.edu/~yuka/pdf/exo_pldi2022_full.pdf) · [PLDI session](https://pldi22.sigplan.org/details/pldi-2022-pldi/21/Exocompilation-for-Productive-Programming-of-Hardware-Accelerators)

## 2023

### Talks and course lessons in 2023

- **Thomas Raoux, Chinese write-up by GiantPandaCV** (2023-12-11, Chinese write-up archived). Follow the softmax example from blocked Python code to the compiler’s choices about work distribution and memory access. The write-up links to Raoux’s recording. [PyTorch Conference 2023 · Triton 编译器](https://github.com/BBuf/giantpandacv.com/blob/master/docs/project/PyTorch/《PytorchConference2023%20翻译系列》6-Triton编译器.md)

### GiantPandaCV notes in 2023

- **GiantPandaCV** (2023-05-27). Extend a Triton matmul to strided batches and compare it with cuBLAS and CUTLASS. The kernel timings explain why a Python benchmark can rank two implementations differently. [OpenAI/Triton MLIR 第二章: Batch GEMM benchmark](https://github.com/BBuf/giantpandacv.com/blob/master/docs/project/部署优化/深度学习编译器/OpenAITriton%20MLIR%20第二章%20Batch%20GEMM%20benchmark.md) · [Dated publisher copy](https://cloud.tencent.com/developer/article/2314934)
- **BBuf, GiantPandaCV** (2023-05-28). Two OneFlow IR tests expose the role of operation names and scope IDs in CSE. Follow the handling of these attributes, side effects and dead operations through the pass. [深度学习编译器之公共子表达式消除和死代码消除实现](https://github.com/BBuf/giantpandacv.com/blob/master/docs/project/部署优化/深度学习编译器/深度学习编译器之公共子表达式消除和死代码消除实现.md) · [Dated publisher copy](https://cloud.tencent.com/developer/article/2314956)
- **BBuf, GiantPandaCV** (2023-09-26). Use BBuf’s pinned 2023 source snapshot to trace an RWKV model through Relax construction, prefill and decode entry points, graph passes and module generation. [mlc-llm 推理优化和大语言模型搭建解析](https://github.com/BBuf/giantpandacv.com/blob/master/docs/project/部署优化/深度学习编译器/mlc-llm%20推理优化和大语言模型搭建解析.md) · [Dated publisher copy](https://cloud.tencent.com/developer/article/2333308)
- **GiantPandaCV** (2023-12-18). Build triton-shared-opt and read its dot test before and after the Triton-to-Linalg pass. The resulting MLIR shows what a new backend can reuse. [OpenAI/Triton MLIR 第三章: Triton-shared开箱](https://github.com/BBuf/giantpandacv.com/blob/master/docs/project/部署优化/深度学习编译器/OpenAI-Triton%20MLIR%20第三章%20Triton-shared开箱.md) · [Dated publisher copy](https://cloud.tencent.com/developer/article/2372957)

### TVM and MLC in 2023

- **Zihao Ye (yzh119)** (2023-03-31). Use sampled dense-dense matrix multiplication to see how sparse axes describe a format. Follow the three IR stages down to ordinary index arithmetic and TensorIR scheduling. [SparseTIR as a new dialect in TVM](https://discuss.tvm.apache.org/t/rfc-sparsetir-as-a-new-dialect-in-tvm/14645)
- **Ruihang Lai et al.** (2023-11-01, first preprint). Read the symbolic-shape matmul example and follow a graph calling a tensor program. The paper explains which shape information survives that call and how memory planning can use it. [Relax: Composable Abstractions for End-to-End Dynamic Machine Learning](https://arxiv.org/abs/2311.02103)

### MLIR and IREE in 2023

- **Lei Zhang** (2023-04-01). Follow compiled work into IREE’s runtime. Resource pools, recorded command buffers and synchronization explain what must happen between generating a kernel and executing it. [Single-node ML Runtime Foundation](https://www.lei.chat/posts/single-node-ml-runtime-foundation/)
- **Jeremy Kun** (2023-10-23). Lower polynomial operations to standard dialects and trace how a type converter and rewrite patterns cooperate. The companion patch makes the conversion target and its legality rules easy to inspect. [MLIR — Dialect Conversion](https://www.jeremykun.com/2023/10/23/mlir-dialect-conversion/)

### Compiler designs and papers in 2023

- **Yihong Zhang et al.** (2023-04-10, first preprint). Compare hand-written e-class analyses with rules and functions in egglog. The examples connect equality propagation with the relational queries needed to apply rewrites. [Better Together: Unifying Datalog and Equality Saturation](https://arxiv.org/abs/2304.04332)

## 2024

### GiantPandaCV notes in 2024

- **GiantPandaCV** (2024-02-22). Compare the LLVM build and the Triton matmul configurations used on AMD hardware. The benchmark script shows which block sizes the 2024 setup tested. [OpenAI/Triton MLIR 第四章: ROCm-triton配置](https://github.com/BBuf/giantpandacv.com/blob/master/docs/project/部署优化/深度学习编译器/OpenAI%20Triton%20MLIR%20第四章%20ROCm-triton配置.md) · [Dated publisher copy](https://cloud.tencent.com/developer/article/2392136)

### LLVM and code generation in 2024

- **Vinicius Espindola** (2024-09-30). Follow a C structure across a function boundary. The ClangIR changes show where aggregate argument and return types must acquire target-specific calling conventions. [GSoC 2024: ABI Lowering in ClangIR](https://blog.llvm.org/posts/2024-09-07-abi-lowering-in-clangir/)

### TVM and MLC in 2024

- **MLC Community** (2024-06-13). Trace a model into a WebAssembly library and WebGPU shaders. The worker examples explain how model execution and the browser UI can run independently. [WebLLM: A High-Performance In-Browser LLM Inference Engine](https://blog.mlc.ai/2024/06/13/webllm-a-high-performance-in-browser-llm-inference-engine)

### Compiler designs and papers in 2024

- **Teodor V. Marinov and Alekh Agarwal** (2024-10-23). Trace the inlining choices selected for each training program and how the next policy imitates them. Measuring binary size gives the authors a way to judge each iteration. [Scalable self-improvement for compiler optimization](https://research.google/blog/scalable-self-improvement-for-compiler-optimization/)
- **Lei Zhang** (2024-12-31). Start with ownership of matrix elements by registers, threads and warps. Deriving the basis vectors for these mappings explains how Triton can compose layouts with XOR. [Triton Linear Layout: Concept](https://www.lei.chat/posts/triton-linear-layout-concept/)

### Compiler tools in 2024

- **Shourya Goel** (2024-10-21). The tool extracts tunable compiler thresholds, varies them across input files and records compile time, size and optimization statistics. The per-file plots show why a single threshold is a compromise. [GSoC 2024: The 1001 thresholds in LLVM](https://blog.llvm.org/posts/2024-08-31-the-1001-thresholds-in-llvm/)
- **Lei Zhang** (2024-12-25). Force recompilation, dump IR around individual passes and override a kernel artifact. Use these techniques to narrow a lowering change to the stage that introduced it. [Triton Compiler Development Tips](https://www.lei.chat/posts/triton-compiler-development-tips/)

## 2025

### Talks and course lessons in 2025

- **Alex Zinenko** (2025-04-15). Once an operation has reached the LLVM dialect, how does it become an LLVM instruction? The keynote follows the translation interface and explains why calling conventions still matter. [Deep Dive into the MLIR to LLVM IR Translation Mechanism](https://www.youtube.com/watch?v=hkgWi0oN_L8) · [Slides](https://llvm.org/devmtg/2025-04/slides/keynote/zinenko_deep_dive.pdf)
- **Cornell CS 6120** (Fall 2025, course edition). Work through the conditions for hoisting an instruction to a loop preheader, then try the Bril implementation task. The lesson includes the lecture recording. [Lesson 8: Loop Optimization](https://www.cs.cornell.edu/courses/cs6120/2025fa/lesson/8/)

### BBuf notes in 2025

- **BBuf** (2025-09-30, first archived by the author). Start with a mixed prefill/decode capture log, find the FX pass that partitions the graph at attention, and follow how each compiled subgraph is cached for general and specific shapes. [vLLM PIECEWISE CUDA Graph 技术学习笔记](https://github.com/BBuf/how-to-optim-algorithm-in-cuda/blob/master/large-language-model/vllm/vLLM%20PIECEWISE%20CUDA%20Graph%20技术学习笔记.md)
- **BBuf** (2025-10-09, first archived by the author). Trace sparse index selection and attention from the PyTorch reference into TileLang. Compare which copies can be lowered to TMA with the irregular gathers that explicitly disable that path. [从DeepSeek V3.2 DSA算子看TileLang编译器的细节](https://github.com/BBuf/how-to-optim-algorithm-in-cuda/blob/master/large-language-model/kernels/从DeepSeek%20V3.2%20DSA算子看TileLang编译器的细节.md)

### LLVM and code generation in 2025

- **Pedro Lobo** (2025-09-08). Examine the proposed byte type through raw memory copies. The examples distinguish the problems of spreading poison bits and losing pointer provenance when copying through integers. [GSoC 2025 - Byte Type: Supporting Raw Data Copies in the LLVM IR](https://blog.llvm.org/posts/2025-08-29-gsoc-byte-type/)

### TVM and MLC in 2025

- **Apache TVM FFI Community** (2025-10-21). Follow a tensor through a packed function call. The value representation, object header and DLPack ownership rules explain what crosses the language boundary. [Building an Open ABI and FFI for ML Systems](https://tvm.apache.org/2025/10/21/tvm-ffi)

### MLIR and IREE in 2025

- **Albresky** (2025-02-23). Use the Chinese pass inventory to locate loop tiling, dependence analysis and copy-to-DMA conversion in an accelerator pipeline. The pass names give concrete starting points for reading the implementation. [MLIR-AIR Passes 分析与总结](https://www.albresky.cn/mlir-air-passes/)
- **Han-Chung Wang, IREE** (2025-08-25). Trace an AMDGPU matmul through tensor encodings, dispatch creation and bufferization. Successive IR dumps show when a virtual operand layout becomes actual index arithmetic. [Data-Tiling Walkthrough](https://iree.dev/blog/2025-08-25-data-tiling-walkthrough/)

### Compiler designs and papers in 2025

- **Albresky** (2025-10-14). Track a tiled program from Python through lowering, the pass pipeline and target code generation. The examples identify where TVM’s IR and CUTLASS enter the implementation. [TileLang 编译流程深入浅出](https://www.albresky.cn/tilelang-insight/)
- **Albresky** (2025-12-28). Use vector addition to locate the compiler stages, then follow one operation, device_print, through the NVIDIA lowering path. The two scales make individual passes easier to place. [Triton 编译流程及 Op lowering](https://www.albresky.cn/triton-insight/)

## 2026

### Talks and course lessons in 2026

- **Tuomas Karna and Rolf Morel** (2026-04-13). Follow a 4K GEMM through workgroup tiling, prefetch choices and Xe instruction constraints. The slides show how filtering invalid combinations shrinks the search that the tuner has to measure. [Auto-tuning MLIR schedules for Intel GPUs](https://llvm.org/devmtg/2026-04/slides/mlir/mlir_karna.pdf) · [Workshop program](https://llvm.swoogo.com/2026eurollvm/session/4050961/auto-tuning-mlir-schedules-for-intel-gpus)
- **孔昊然, Peking University Weiming Supercomputing Team and Linux Club** (2026-08-01). Use the Chinese workshop slides to trace a kernel from TIR to generated code, then derive which thread owns each fragment element. The pipelined-copy examples connect that mapping to memory traffic. [Parallel Programming with TileLang](https://infra.seminars.lcpu.dev/slides/workshop01.pdf) · [Workshop program](https://lcpu.dev/news/2026-infra-workshop-tilelang/)

### BBuf notes in 2026

- **BBuf** (2026-05-07, first archived by the author). Read BBuf’s code commentary alongside the Ant Group and SGLang meetup slides. In the Blackwell GEMM epilogue, follow the ready flag from the producer warp to the warp that issues the multimem reduction. [蚂蚁开源 x SGLang Meetup技术回放解读之基于CUTE DSL的通信计算重叠算子实践](https://github.com/BBuf/how-to-optim-algorithm-in-cuda/blob/master/large-language-model/sglang/蚂蚁开源%20x%20SGLang%20Meetup技术回放解读之基于CUTE%20DSL的通信计算重叠算子实践.md)
- **BBuf** (2026-09-27, first archived by the author). Follow the eager output between two captured graph segments. The Z-Image failure explains why its storage must outlive replay, and the LTX-2 case shows which warmup shapes must match a request. [记录下SGLang Diffusion BCG的实现和调试](https://github.com/BBuf/how-to-optim-algorithm-in-cuda/blob/master/large-language-model/sglang/记录下SGLang%20Diffusion%20BCG的实现和调试.md)

### LLVM and code generation in 2026

- **David Rivera** (2026-11-30). Follow one launch across the prototype’s merge and split passes. The evaluation separates the effect of propagating kernel arguments, launch bounds and host alias information. [GSoC 2026: Merging Host and Device ClangIR for Cross-Boundary CUDA/HIP Optimization](https://blog.llvm.org/posts/2026-gsoc-cir-offload-merge/)

### TVM and MLC in 2026

- **Apache TVM Community** (2026-06-22). Study the GEMM epilogue and locate its execution scopes, storage layouts and tile primitives. The examples show which hardware decisions the kernel author can now express directly. [TIRx: An Open Compiler Stack for Evolving Frontier ML Kernels](https://tvm.apache.org/2026/06/22/tirx)
- **Apache TVM Community** (2026-11-16). Compare the same IR analysis in Python, C++ and Rust. Object layout, reference counting and dispatch explain how a Rust visitor can walk nodes created in C++. [Building a Rust-Native, Cross-Language Foundation for Agentic ML Compilers](https://tvm.apache.org/2026/11/16/rust-native-cross-language-ml-compiler-foundation)

### MLIR and IREE in 2026

- **Ege Beysel, IREE** (2026-07-23). Follow the host compiler and cross-built runtime through to QEMU. The MobileNet example shows where the selected vector register width controls both the tile size and the microkernel. [Running models on RISC-V with IREE](https://iree.dev/blog/2026-07-23-running-models-on-risc-v-with-iree/)
- **Krish Gupta** (2026-10-19). Draw the lifetimes of the allocated buffers before assigning arena offsets. The conditional-deallocation examples explain why reverse alias analysis matters when replacing an allocation with a view. [Static Memory Planner for MLIR: A GSoC 2026 Journey](https://blog.llvm.org/posts/2026-08-24-gsoc-2026-static-memory-planner/)

### Compiler designs and papers in 2026

- **Lei Zhang** (2026-02-28). Compare the Triton and Gluon Python-to-IR paths. The examples show how explicit layouts, software pipelining and warp specialization shift work from compiler passes to kernel code. [Gluon: Explicit Performance](https://www.lei.chat/posts/gluon-explicit-performance/)
- **Renato Golin et al.** (2026-12-02, first preprint). Compare the tiled DSL and PyTorch-to-Linalg paths before they reach the same register-tiled form. The AMX results show where to investigate the cost of earlier tiling and buffer management. [Bridging Tiled Domain-Specific Languages to CPU Matrix Accelerator via MLIR Nano-Kernels](https://arxiv.org/abs/2612.04467)

### Compiler tools in 2026

- **Kamini Banait** (2026-11-23). Trace a missed vectorization remark back to a helper call, change its inlining and compare snapshots. The example connects a compiler diagnostic to a measured loop. [GSoC 2026: llvm-advisor - Optimization Remarks & Visualizations](https://blog.llvm.org/posts/2026-08-23-gsoc-llvm-advisor-remarks/)
