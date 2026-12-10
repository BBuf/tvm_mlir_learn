# Compiler articles and answers on Zhihu

46 readings from 2017–2026, grouped by the part of the compiler they explain. The Relay and Ansor articles use historical TVM APIs. For runnable examples with a recent toolchain, see the [repository experiments](../README.md#choose-an-experiment).

## TVM graph IR, fusion and external code generation

- [自动生成硬件优化内核：陈天奇等人发布深度学习编译器TVM](https://zhuanlan.zhihu.com/p/28599271) — The 2017 release walkthrough follows an MXNet graph into NNVM and TVM, then compares generated convolution schedules on Raspberry Pi and GPU kernels on MobileNet.
- [陈天奇团队发布NNVM编译器，性能优于MXNet，李沐撰文介绍](https://zhuanlan.zhihu.com/p/29914989) — Follow the 2017 frontend-to-runtime path and read the benchmark setup for graph fusion on Raspberry Pi 3 and an NVIDIA GPU.
- [深度学习编译技术的现状和未来](https://zhuanlan.zhihu.com/p/65452090) — Tianqi Chen’s 2019 essay explains what belongs in a schedule search space and how tensorization connects it to accelerator instructions.
- [AI框架中图层IR的分析](https://zhuanlan.zhihu.com/p/263420069) — Compare CFGs, ANF and CPS on control flow and automatic differentiation. The MindSpore examples make the cost of each representation concrete.
- [TVM代码走读（六） 图优化4-- Fuse ops](https://zhuanlan.zhihu.com/p/153098112) — Follow the 2020 Relay implementation from IndexedForwardGraph through the post-dominator tree to CheckPath and CommitFuse.
- [FuseOps for tvm](https://zhuanlan.zhihu.com/p/589619468) — A worked Relay v0.10.0 example shows how input and output shapes change an edge’s fusion pattern and how the resulting groups become functions.
- [现在的编译器能把代码优化到什么程度？](https://www.zhihu.com/question/301372595/answer/2769654517) — This answer inventories historical Relay passes. Compare the IR before and after normal-form conversion, constant folding and inference simplification.
- [如何在TVM上集成Codegen（上）](https://zhuanlan.zhihu.com/p/337033822) — See how a Relay backend declares support for individual operators and registers a multi-operator pattern with optional bias.
- [TVM计算图分割--BYOC框架](https://zhuanlan.zhihu.com/p/1908301037443454278) — Follow a partition past Relay annotation into C or JSON codegen, then identify the runtime component that executes the JSON graph.
- [tvm源码学习笔记2-relax之block builder(Relax IR)](https://zhuanlan.zhihu.com/p/695646428) — Build the two linear layers of a classifier with BlockBuilder and inspect which values can leave a Relax dataflow block.
- [【TVM】【源码分析】TVM Relax Pipeline](https://zhuanlan.zhihu.com/p/707349563) — Trace zero_pipeline through LegalizeOps, constant folding, operator-pattern inference and fusion, using add and convolution as examples.
- [tvm源码学习笔记4-relax之ExprFunctor](https://zhuanlan.zhihu.com/p/699907812) — Trace expression dispatch through ExprFunctor and NodeFunctor, then see how the VM code generator uses an ExecBuilder.
- [tvm源码解读（四）：normalize Pass](https://zhuanlan.zhihu.com/p/2057794475347515194) — Start with a multiply nested inside an add. Follow NormalizeMutator as it introduces explicit bindings and tracks struct information.

## Tensor programs, search and deployment

- [AutoTVM：让AI来编译优化AI系统底层算子](https://zhuanlan.zhihu.com/p/37181530) — The 2018 project account describes measuring candidate schedules on the target and using the results to train a cost model that transfers across workloads.
- [TVM 加速模型，优化推断](https://zhuanlan.zhihu.com/p/518120815) — Use the Relay-era workflow to import a model, measure inference, collect tuning records and rebuild against the tuned baseline.
- [TensorIR: An Abstraction for Automatic Tensorized Program Optimization](https://zhuanlan.zhihu.com/p/673510674) — A Chinese reading of the TensorIR paper connects block semantics and schedule validation to intrinsic matching and tensorized search sketches.
- [Ansor算法原理与源码实践<源码实践篇>](https://zhuanlan.zhihu.com/p/12680194660) — Start from extracted tasks and weights, then trace how SketchPolicy represents a schedule, selects candidates and obtains measurements.
- [【TVM教程】使用自定义调度规则（Sketch Rule）在 CPU 上自动调度稀疏矩阵乘法](https://zhuanlan.zhihu.com/p/31061643064) — The sparse-dense example defines a CustomSketchRule for the older auto_scheduler. Follow its condition and transformation before running the CPU search.
- [TVM MetaSchedule Profiler实现原理](https://zhuanlan.zhihu.com/p/1951700204366566667) — Instrument a database lookup and trace its Python-to-C++ call. The RAII timer explains precisely when an interval starts and when it is accumulated.
- [笔记：MLCEngine 和对比测试](https://zhuanlan.zhihu.com/p/947679080) — Read the MLCEngine report’s latency and throughput plots alongside its concurrency, tensor-parallel and speculative-decoding settings.
- [TileLang 源码分析(1): Tilelang 与 TVM简介，JIT 与 Cache 系统](https://zhuanlan.zhihu.com/p/2094803714024412687) — The v0.1.15 walkthrough starts at @tilelang.jit and compares eager and lazy compilation, kernel caching and the TVM TIRx dependency.
- [感觉很多企业都开始转向使用MLIR自行构建AI编译器了，TVM现在还有人用吗？](https://www.zhihu.com/question/3861009584/answer/2111847318282686485) — A December 2026 answer follows a 4-bit linear layer from unpacking to matmul and links concrete uses of TVM in BitBLAS, MLC and TileLang.

## Building MLIR passes and lowering through IREE

- [MLIR介绍（一）概览](https://zhuanlan.zhihu.com/p/465464378) — A short introduction distinguishes transformation within a dialect, conversion between dialects and translation out of MLIR.
- [从零开始教你写一个MLIR Pass](https://zhuanlan.zhihu.com/p/708819963) — Follow OpBuilder, TableGen-generated pass declarations and CMake files through a working pass project.
- [mlir中通用的mem2reg](https://zhuanlan.zhihu.com/p/693613891) — See which interfaces allow a dialect’s allocation and access operations to participate in promotion to SSA, and how SROA can expose more slots.
- [Ai编译器开发日记-用transform dialect构建pipeline](https://zhuanlan.zhihu.com/p/6092383988) — Define transform handles and a named sequence, then load the transformation library and run it against the payload module.
- [MLIR 入门笔记（二）：从 Tensor 到 MemRef —— 理解 Bufferization 与内存布局](https://zhuanlan.zhihu.com/p/2067910152720741603) — Work through alloc, load, store and layout examples to distinguish a tensor value from a strided view over storage.
- [MLIR 入门笔记（四）：Linalg Dialect —— AI 编译器的算子入口](https://zhuanlan.zhihu.com/p/2067912012995237522) — Inspect matmul and linalg.generic before lowering them to loops. Indexing maps and iterator types identify the reduction dimensions.
- [IREE 系列文章（七-1）：吃透 DispatchCreation 阶段 —— PassPipeline、前后置 Hook、逐 Pass 拆解、参数开关与可复现实验](https://zhuanlan.zhihu.com/p/2036897462082852761) — Follow the DispatchCreation pipeline from tensor operations to dispatch regions. The experiments isolate individual passes and fusion flags.
- [IREE 系列文章（八-2）：Flow逐 Pass 详解](https://zhuanlan.zhihu.com/p/2039290034524779969) — Track dynamic dimensions, outlined dispatches and duplicate executables through Flow. The pass-by-pass examples explain why CSE runs several times.
- [IREE 系列文章（二十二）：GPGPU、HIP、Vulkan、VMVX——同一个 hal.executable.target 如何分叉成多后端执行链](https://zhuanlan.zhihu.com/p/2054263724375028989) — Compile the same matmul for Vulkan, HIP and VMVX. Compare how each backend interprets hal.executable.target and what it serializes.

## LLVM optimizations, loop scheduling and polyhedral compilation

- [深入理解SSAPRE](https://zhuanlan.zhihu.com/p/675358196) — Follow one control-flow graph through phi insertion, renaming, availability analysis and code motion for partial redundancy elimination.
- [SLP Vectorizer in LLVM](https://zhuanlan.zhihu.com/p/655893494) — Trace an example through LLVM’s SLP vectorizer and check which scalar statements are independent enough to pack together.
- [LLVM的Horizontal SLP自动向量化为什么无法向量化256个以上的reduce操作？](https://www.zhihu.com/question/1949833454045889234/answer/1949892210083501013) — The answer builds a reproducer, follows a cancelled bundle in the SLP log and tests the effect of the load/store dependency-analysis distance.
- [llvm中寄存器分配greedy算法与《深入理解LLVM代码生成》代码与讲解的对应](https://zhuanlan.zhihu.com/p/1899457493802944382) — Map a split log to LLVM 12’s greedy allocator. Follow how it estimates the cost of keeping a live range in a register across basic blocks.
- [循环优化（三）：循环分布](https://zhuanlan.zhihu.com/p/568326883) — Use dependence examples to see when separating statements into different loops exposes vectorization or enables a later loop interchange.
- [循环优化（四）：循环交换](https://zhuanlan.zhihu.com/p/603088713) — Compare two-dimensional access orders and use a dependence reversal to identify an illegal interchange.
- [循环优化（九）：循环倾斜](https://zhuanlan.zhihu.com/p/622604808) — The iteration-space diagrams show how skewing followed by interchange exposes parallel wavefronts and why short wavefronts can waste vector lanes.
- [零基础入门isl的调度树-设定篇](https://zhuanlan.zhihu.com/p/641737915) — Follow domain, filter, sequence and band nodes in an ISL schedule tree and distinguish their ordering constraints.

## Triton layouts, lowering and compiler integration

- [谈谈对OpenAI Triton的一些理解](https://zhuanlan.zhihu.com/p/613244988) — A 2023 account follows block-level matmul into the compiler and compares the ways Inductor, XLA and JAX used Triton at that time.
- [OpenAI Triton分享：Triton编译流程](https://zhuanlan.zhihu.com/p/2768070031) — Inspect intermediate files from vector addition, including TTIR and TTGIR, and relate them to the PyTorch Inductor compilation path.
- [OpenAI Triton分享：Triton IR 剖析](https://zhuanlan.zhihu.com/p/14987459468) — Use triton-opt on captured TTIR to inspect individual passes, including tensor-pointer rewriting, broadcast reordering and loop-invariant code motion.
- [Triton Linear Layouts笔记](https://zhuanlan.zhihu.com/p/1915468456821788929) — Work from binary bases to layout composition and generated code. The examples connect abstract maps to the locations of tensor elements.
- [Triton 线性布局与通用线程间洗牌算法](https://zhuanlan.zhihu.com/p/1937683286181777479) — Trace an 8 × 8 layout and the register and lane permutations needed to implement a generic cross-thread shuffle.
- [如何在Triton中实现用CuTe Layout来替代Linear Layout？](https://www.zhihu.com/question/1960059941663531983/answer/1960105491637199665) — This prototype uses CUTLASS 4.2.1 and separates GPU-JIT base-index calculations from CPU-JIT register-index calculations.
- [vLLM IR 特性详细介绍](https://zhuanlan.zhihu.com/p/2033502105311384107) — Trace an RMSNorm example through vLLM’s operator dispatch and fusion before handing work to a platform kernel in the torch.compile stack.
