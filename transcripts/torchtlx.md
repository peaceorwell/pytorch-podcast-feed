# TorchTLX: Architecture-Specific Kernels and Fusion in PyTorch

原文：[TorchTLX - PyTorch](https://pytorch.org/blog/torchtlx/)

## 摘要

TorchTLX 将针对 GPU 架构优化的 TLX 内核及其周边融合能力接入 TorchInductor，同时保留 PT2 的整体编译流程。文章展示的基准测试中，GEMM 和注意力模板的单个形状最大加速为 1.2 倍，更丰富的融合达到 1.5 倍。一个 H100 双 LayerNorm 工作负载通过将中间值保留在片上，把内核时间从 48.6 微秒降至 36.5 微秒。编译器还会比较融合后的候选实现，并检查融合是否会导致仍需使用的中间值丢失。

## 对话

Ava: Suppose a new GPU has a faster way to run GEMM. A model using torch.compile can benefit when TorchInductor selects that kernel. TorchTLX also lets Inductor fuse nearby work. That's why TorchTLX matters.

Ava：假设一款新 GPU 有更快的 GEMM 运行方式。当 TorchInductor 选中相应内核时，使用 torch.compile 的模型就能受益。TorchTLX 还让 Inductor 能融合相邻的计算。这就是 TorchTLX 重要的原因。

Brian: It brings architecture-specific TLX kernels and richer fusion into TorchInductor. In the presented benchmarks, GEMM and attention templates show up to 1.2x speedups, while richer fusion shows up to 1.5x. Each “up to” figure is the maximum observed speedup for a single shape.

Brian：它把针对特定架构的 TLX 内核和更丰富的融合能力带入 TorchInductor。在展示的基准测试中，GEMM 和注意力模板最高带来 1.2x 的加速，更丰富的融合最高带来 1.5x 的加速。每个“最高”数字都是在单个形状上观察到的最大加速比。

Ava: PT2 already optimizes the graph. Why can't the generic Triton path handle every new GPU capability?

Ava：PT2 已经会优化计算图。为什么通用 Triton 路径不能支持新 GPU 的每项能力？

Brian: Some architecture-specific capabilities aren't immediately available through generic Triton. TLX is a low-level extension of Triton that lets kernel authors use them directly. TorchTLX brings those kernels into PT2, while graph capture and most optimizations stay in Inductor.

Brian：有些针对特定架构的能力无法立即通过通用 Triton 使用。TLX 是 Triton 的底层扩展，让内核作者可以直接使用这些能力。TorchTLX 将这些内核引入 PT2，而计算图捕获和大部分优化仍由 Inductor 负责。

Ava: So where's the boundary? If every layer specializes, maintenance grows fast.

Ava：那么边界在哪里？如果每一层都做专门适配，维护工作量会迅速增加。

Brian: Specialization stays around performance-critical kernels, template hooks, and selected fusion or scheduling decisions. The overall compilation pipeline stays the same. Reusable hooks can carry an optimization across workloads.

Brian：专门适配集中在性能关键内核、模板钩子，以及选定的融合或调度决策上。整体编译流程保持不变。可复用的钩子能让一项优化用于不同的工作负载。

Ava: What does Inductor actually choose between?

Ava：Inductor 实际上是在什么候选方案之间做选择？

Brian: In allow mode, eligible TLX templates compete in autotuning with ATen library kernels and stock Triton candidates. Eligibility depends on architecture, dtype, layout, alignment, and shape. The templates cover GEMM and FlexAttention forward and backward on NVIDIA Hopper and Blackwell and AMD MI300X and MI350X.

Brian：在 allow 模式下，符合条件的 TLX 模板会与 ATen 库内核和原版 Triton 候选内核一起参与自动调优。是否符合条件取决于架构、dtype、布局、对齐方式和形状。这些模板覆盖 NVIDIA Hopper、Blackwell 以及 AMD MI300X、MI350X 上的 GEMM 和 FlexAttention 前向与反向计算。

Ava: That sounds like template selection, rather than a new model API. What can a specialized template change inside a kernel?

Ava：听起来这是模板选择，而不是新的模型 API。专门适配的模板能改变内核里的什么？

Brian: On Hopper, a FlexAttention backward template combines dK and dV with dQ in one CTA per batch and head for short queries. That avoids redundant K and V reads.

Brian：在 Hopper 上，针对短查询序列的 FlexAttention 反向模板会让每个批次和注意力头由一个 CTA 同时计算 dK、dV 和 dQ。这样可以避免重复读取 K 和 V。

Ava: And there's an example for a newer AMD GPU too.

Ava：还有一个针对更新款 AMD GPU 的例子。

Brian: On MI450X, a TLX FlashAttention kernel enters Inductor through existing FlexAttention template hooks. It supports FP16 and BF16 forward attention with sparse masks and score modifications.

Brian：在 MI450X 上，TLX FlashAttention 内核通过现有的 FlexAttention 模板钩子进入 Inductor。它支持带稀疏掩码和分数修改的 FP16、BF16 前向注意力计算。

Ava: The larger reported maximum comes from fusion. What's new beyond attaching a pointwise operation to GEMM?

Ava：报告中更高的最大加速比来自融合。除了在 GEMM 后接上一个逐点运算，还有什么新做法？

Brian: A compute_epilogue hook lets Inductor generate fused computation while the TLX template controls SMEM staging, synchronization, and asynchronous stores. On Blackwell, the article illustrates bias addition and ReLU after GEMM. A double-buffered SMEM pipeline lets the MMA pipeline advance without waiting for the full epilogue and output store.

Brian：compute_epilogue 钩子让 Inductor 生成融合计算，同时由 TLX 模板控制 SMEM 数据暂存、同步和异步存储。文章以 Blackwell 为例，展示了 GEMM 后的偏置加法和 ReLU。双缓冲 SMEM 流水线让 MMA 流水线无需等待整个尾声计算和输出存储完成，就能继续推进。

Ava: So the compiler supplies the fused calculation, and the template controls its hardware schedule. Can fusion also move a load earlier?

Ava：所以编译器提供融合后的计算，模板控制它在硬件上的调度。融合也能把一次加载提前吗？

Brian: Yes. An optional hook in an MI350X warp-pipelined GEMM template prefetches an epilogue operand before the accumulator drain. That overlaps global-memory latency with the remaining MFMA drain iterations.

Brian：可以。MI350X 上一个采用 warp 流水线的 GEMM 模板提供了可选钩子，能在累加器结果排空前预取尾声计算所需的一个操作数。这样，全局内存访问延迟就能与剩余的 MFMA 排空迭代重叠。

Ava: The double-LayerNorm case is different. Its intermediate z is used both before and after the second row reduction. Keeping it close means holding it across that reduction.

Ava：双 LayerNorm 的情况不同。其中间结果 z 在第二次按行归约之前和之后都会用到。要让它留在近端，就得在整个归约过程中保存它。

Brian: TorchTLX can retain z in SMEM on NVIDIA or LDS on AMD, with CTA-level synchronization. For the illustrated H100 workload, that removes a 12 MiB global-memory write and a later 12 MiB read. Kernel time falls from 48.6 μs to 36.5 μs, a 1.33x speedup.

Brian：TorchTLX 可以通过 CTA 级同步，把 z 保留在 NVIDIA 的 SMEM 或 AMD 的 LDS 中。对于图示的 H100 工作负载，这省去了一次 12 MiB 的全局内存写入和之后一次 12 MiB 的读取。内核运行时间从 48.6 μs 降至 36.5 μs，加速比为 1.33x。

Ava: That changes the lifetime of the data. How does a useful special case become a reusable compiler mechanism?

Ava：这改变了数据的存活时间。一个有用的特例怎样变成可复用的编译器机制？

Brian: An MI350X addmm plus LayerNorm prototype computed partial normalization statistics in the GEMM epilogue. It reached up to about 1.17x for that pattern. Later work detects GEMM outputs feeding full-row sum or Welford reductions in Inductor Loop IR. Regular GEMM templates can write the output and FP32 partial row statistics, then a generated consumer finishes the normalization.

Brian：一个 MI350X 上的 addmm 加 LayerNorm 原型在 GEMM 尾声计算中算出了部分归一化统计量。针对这一模式，它实现了最高约 1.17x 的加速。后续工作会在 Inductor Loop IR 中识别流向整行求和或 Welford 归约的 GEMM 输出。常规 GEMM 模板可以写出计算结果和 FP32 的部分行统计量，再由生成的消费算子完成归一化。

Ava: A faster isolated GEMM isn't necessarily the best choice once other operations are fused. How does selection account for that?

Ava：单独运行时更快的 GEMM，在融合其他运算后未必是最佳选择。选择机制如何考虑这一点？

Brian: On MI300X, allow mode can compare a fused TLX candidate with an unfused alternative without max_autotune. For a DCN workload at K=256, selecting fused TLX instead of unfused hipBLASLt moves the reported result from 1.00x to 1.33x.

Brian：在 MI300X 上，allow 模式无需启用 max_autotune，就能比较融合的 TLX 候选方案与未融合的替代方案。对于 K=256 的 DCN 工作负载，选择融合的 TLX 而非未融合的 hipBLASLt，使报告中的结果从 1.00x 提升到 1.33x。

Ava: And when there's no fusion, a tiny benchmark lead could come from cache effects.

Ava：而在没有融合时，基准测试里微小的领先可能来自缓存效应。

Brian: For unfused GEMMs, TorchTLX re-benchmarks the leading TLX kernel against the vendor library under warm-cache conditions. It selects TLX only if it's at least 3% faster. That margin applies only to unfused GEMMs, so it doesn't interfere with fusion-aware selection.

Brian：对于未融合的 GEMM，TorchTLX 会在缓存预热的条件下，重新对表现最好的 TLX 内核与厂商库做基准测试。只有 TLX 至少快 3%，才会选用它。这个门槛只适用于未融合的 GEMM，因此不会干扰考虑融合效果的选择。

Ava: There's a correctness edge too. An intermediate tensor may still be needed after the fused group.

Ava：这里还有一个正确性问题。融合后的算子组执行完毕后，某个中间张量可能仍然需要使用。

Brian: On Hopper and Blackwell, TorchTLX rejects fusion into warp-specialized GEMMs if their asynchronous store path would leave that live intermediate unmaterialized.

Brian：在 Hopper 和 Blackwell 上，如果采用 warp 专门化的 GEMM 的异步存储路径会导致仍需使用的中间张量没有被实际写出，TorchTLX 就会拒绝将运算融合进这种 GEMM。

Ava: To try it, do I need to edit the model?

Ava：如果想试用，我需要修改模型吗？

Brian: No. TorchTLX lives in fbtriton and works through existing torch.compile calls. Set TORCHINDUCTOR_TLX_MODE to allow for autotuning, or force to use TLX templates wherever they're eligible. The article gives two setup paths: swap PyTorch's Triton for fbtriton, or keep stock Triton and install triton-utlx.

Brian：不用。TorchTLX 位于 fbtriton 中，通过现有的 torch.compile 调用工作。将 TORCHINDUCTOR_TLX_MODE 设为 allow 可进行自动调优；设为 force 则会在 TLX 模板符合条件的地方使用它们。文章给出了两种安装路径：把 PyTorch 使用的 Triton 换成 fbtriton，或者保留原版 Triton 并安装 triton-utlx。

Ava: The reported speedups came from development builds at different stages. The listed hardware and software settings are representative, rather than exact reconstructions of every benchmark run.

Ava：报告中的加速结果来自不同阶段的开发版本。列出的硬件和软件配置具有代表性，并非对每次基准测试运行的精确复现。

Brian: The useful idea is a narrow path for architecture-specific kernels and fusion, inside the existing compiler flow. Inductor can measure fused candidates and reject unsafe fusion. Thanks for listening.

Brian：有价值的思路是在现有编译流程中，为针对特定架构的内核和融合提供一条范围明确的路径。Inductor 可以测量融合候选方案的性能，并拒绝不安全的融合。感谢收听。

## 术语

| Term | 释义 |
|---|---|
| TorchTLX | 将架构专用 TLX 内核及其融合机制接入 TorchInductor 的项目。 |
| TLX | Triton 的底层扩展，可让内核作者直接使用特定 GPU 架构的能力。 |
| TorchInductor | PT2 中负责内核选择、融合和代码生成等工作的编译器组件。 |
| template | 供 Inductor 按硬件、数据类型、布局、对齐和形状等条件选择的内核模板。 |
| autotuning | 对符合条件的候选内核进行性能比较并选择实现。 |
| FlexAttention | 文中使用 TLX 模板覆盖前向和反向计算的注意力机制。 |
| epilogue | GEMM 输出阶段的计算；文中可在此融合偏置、激活或部分归一化统计。 |
| SMEM | NVIDIA GPU 的片上共享内存；文中用于保存跨归约阶段仍需使用的中间值。 |
| LDS | AMD GPU 的片上共享内存；文中用于跨归约阶段保留中间值。 |
| Welford reduction | 文中由 Inductor Loop IR 识别的一类整行归约，可配合 GEMM 阶段产生的部分统计量。 |
| fusion-aware selection | 比较融合后的候选执行与未融合方案，而非只看单独 GEMM 的速度。 |
| warm-cache conditions | 缓存已预热的测试条件；文中用于重新比较未融合的 TLX GEMM 与厂商库实现。 |

## 口语表达

| Phrase | 释义 |
|---|---|
| That's why TorchTLX matters. | 这就是 TorchTLX 重要的原因。 |
| So where's the boundary? | 那么界限在哪里？ |
| What does Inductor actually choose between? | Inductor 实际在什么候选项之间做选择？ |
| That avoids redundant K and V reads. | 这样可以避免重复读取 K 和 V。 |
| How does selection account for that? | 选择机制如何把这一点考虑进去？ |
| There's a correctness edge too. | 这里还有一个正确性方面的边界情况。 |
| To try it, do I need to edit the model? | 要试用它，我需要修改模型吗？ |

## 中文内容总结

TorchTLX 将面向特定 GPU 架构的 TLX 内核及其周边融合接入 TorchInductor。模型仍通过现有 torch.compile 调用编译；图捕获和大部分优化留在 PT2，性能关键的内核与部分调度决策按架构专门实现。

### 要解决的问题

现代 GPU 的高性能执行越来越依赖架构特性，而通用 Triton 路径未必能及时提供这些能力。TorchTLX 让内核作者通过 TLX 使用新硬件能力，再借助编译器模板把优化应用到模型中的相应计算。作者认为，针对单个负载探索出的优化，只有在性能收益、覆盖范围和维护成本合适时才值得推广为可复用机制。

### 模板接入与使用

TorchTLX 通过 Jinja 模板和 Inductor 扩展点接入 GEMM（mm、addmm、bmm）及 FlexAttention 前向、反向内核，覆盖 NVIDIA Hopper、Blackwell 和 AMD MI300X、MI350X；模板资格受架构、数据类型、布局、对齐和形状限制。MI450X 的 FlashAttention 模板还通过现有 FlexAttention 钩子支持带稀疏掩码和分数修改的 FP16/BF16 前向计算。使用时须将 PyTorch 的 Triton 换为 fbtriton，或保留原版 Triton 并安装 triton-utlx 插件。设置 TORCHINDUCTOR_TLX_MODE=allow 后，合格模板参与与 ATen、原有 Triton 实现的自动调优；force 则在符合条件时强制使用 TLX 模板。

### 融合机制

TorchTLX 不只融合 GEMM 后的逐元素运算。Blackwell 上的 compute_epilogue 钩子让 Inductor 生成偏置加法和 ReLU，同时由 TLX 模板控制共享内存暂存及异步写回；MI350X 的预取钩子可把与累加器无关的数据加载提前，与 MFMA 收尾阶段重叠。双 LayerNorm 场景可把中间值留在 SMEM 或 LDS，跨越归约阶段，减少显存往返。归约感知的 GEMM 尾声还能产生逐行 FP32 局部统计量，供后续归一化使用。

### 选择、安全性与实测结果

编译器比较融合后的执行与未融合方案，因为单独较慢的 GEMM 在融合后仍可能更快。MI300X 的一个 DCN 负载在 K=256 时，选择融合 TLX 内核，相比未融合的 hipBLASLt 加速 1.33 倍。对未融合 GEMM，编译器在热缓存条件下复测领先的 TLX 内核与供应商库 GEMM，只有 TLX 至少快 3% 才选择它。在 Hopper 和 Blackwell 上，如果 warp-specialized GEMM 的异步写回路径会使融合组外仍需使用的中间张量无法物化，编译器会拒绝该融合。文中展示的专用 GEMM 和注意力模板最高加速 1.2 倍，更丰富的融合最高加速 1.5 倍。H100 双 LayerNorm 示例省去中间值各 12 MiB 的显存写入和读取，耗时由 48.6 微秒降至 36.5 微秒。

### 结果适用范围

这些结果来自开发阶段的 PyTorch 与 Triton/TLX 构建；附录列出的 CUDA 13.0、ROCm 7.2 等软硬件配置是截至 2026 年 11 月 30 日的代表性参考条件，并非每次历史测试的精确环境。“最高”加速指单个形状的最大观测值，实际收益随负载、编译配置、软件版本和硬件设置变化。
