# TorchTitan’s 4x Muse Spark Open Pretraining Result

原文：[Meta and NVIDIA Accelerate a Muse Spark Open Pretraining Workload 4× on Vera Rubin NVL72 with TorchTitan - PyTorch](https://pytorch.org/blog/meta-and-nvidia-accelerate-a-muse-spark-open-pretraining-workload-4x-on-vera-rubin-nvl72-with-torchtitan/)

## 摘要

Meta 与 NVIDIA 报告：在单个 Vera Rubin NVL72 机柜上，TorchTitan 运行的 Muse Spark Open 预训练模拟负载，每 GPU 训练吞吐量最高达到初始 GB300 NVL72 基线的 4 倍。测量来自 64 块 GPU、32K 序列长度、每步约 210 万 token 的短时稳态基准；BF16 的提升约为 3 倍。整体提升包括 GB300 上软件优化带来的 2 倍，以及 Vera Rubin 上进一步获得的 2 倍；优化运行的专家路由方式也与初始基线不同。相关 PyTorch 和 TorchTitan 改进已上游合入，两份 816B 模型的基准配方仍在草案 PR 中。

## 对话

Ava: Meta and NVIDIA report up to 4x the per-GPU training throughput for a workload modeled on Muse Spark Open pretraining. That's TorchTitan on one Vera Rubin NVL72 rack against an initial GB300 NVL72 baseline. For an MoE workload, the interesting part is how compute, token movement, and training state fit together.

Ava：Meta 和 NVIDIA 报告称，在以 Muse Spark Open 预训练为原型的工作负载上，单 GPU 训练吞吐量最高达到原来的 4 倍。这个结果比较的是一台 Vera Rubin NVL72 机架上运行的 TorchTitan 与初始 GB300 NVL72 基线。对于 MoE 工作负载，值得关注的是计算、token 传输和训练状态如何协同运作。

Brian: The result comes from short, steady-state runs on 64 GPUs, with a 32K sequence length and about 2.1M tokens per step. Meta measured it on early-access Vera Rubin systems it was standing up.

Brian：这一结果来自在 64 个 GPU 上进行的短时间稳态测试，序列长度为 32K，每步约处理 2.1M 个 token。Meta 在其当时正在部署的早期体验版 Vera Rubin 系统上进行了测量。

Ava: There's a comparison detail I'd keep in view: the initial baseline used learned expert routing, while the optimized runs used force-balanced routing. How did the throughput change before the move to Vera Rubin?

Ava：有个比较细节需要留意：初始基线使用学习式专家路由，而优化后的测试使用强制均衡路由。在改用 Vera Rubin 之前，吞吐量发生了什么变化？

Brian: The starting point was an initial MXFP8 baseline on GB300 NVL72. Co-optimizing TorchTitan for this workload doubled throughput on GB300 alone. Further optimizations on Vera Rubin NVL72 added another 2x, for a combined 4x.

Brian：起点是 GB300 NVL72 上的初始 MXFP8 基线。针对这一工作负载协同优化 TorchTitan，仅在 GB300 上就使吞吐量翻倍。Vera Rubin NVL72 上的进一步优化又带来了 2 倍提升，合计达到 4 倍。

Ava: That split fits the MoE workload. Each token uses selected experts, and those experts can sit on different GPUs. The rack needs fast low-precision compute, but it also has to move tokens quickly between experts.

Ava：这样的提升构成与 MoE 工作负载相符。每个 token 只使用选定的专家，而这些专家可能位于不同的 GPU 上。机架需要快速的低精度计算能力，也必须在专家之间快速传输 token。

Brian: Vera Rubin NVL72 uses NVLink 6 to connect 72 Rubin GPUs and 36 Vera CPUs in one NVLink domain. The article gives 3.6 TB/s per GPU and 260 TB/s per rack. That all-to-all bandwidth helps keep expert dispatch off the critical path.

Brian：Vera Rubin NVL72 使用 NVLink 6，将 72 个 Rubin GPU 和 36 个 Vera CPU 连接在同一个 NVLink 域中。文章给出的带宽是每个 GPU 3.6 TB/s、每个机架 260 TB/s。这种全互连带宽有助于避免专家分发成为关键路径上的瓶颈。

Ava: The training benchmark uses 64 of those GPUs. TorchTitan combines FSDP2 sharding, context parallelism, and expert parallelism in one recipe. Context parallelism splits long sequences across GPUs, while expert parallelism spans all 64 GPUs.

Ava：训练基准测试使用其中 64 个 GPU。TorchTitan 在同一套配置中结合了 FSDP2 分片、上下文并行和专家并行。上下文并行将长序列分布到多个 GPU 上，而专家并行覆盖全部 64 个 GPU。

Brian: Then tokens need efficient dispatch as their routing changes. Dist-MoE handles that with a dropless implementation and fused communication and compute kernels written in CuTe DSL. Dynamically packed activation buffers help process the routed tokens without dropping them.

Brian：接下来，随着路由发生变化，token 需要得到高效分发。Dist-MoE 通过无丢弃实现，以及用 CuTe DSL 编写的通信与计算融合内核来处理这件事。动态打包的激活缓冲区有助于处理路由后的 token，同时不丢弃任何 token。

Ava: Memory is another part of the recipe. MXFP8 handles MoE experts and selected linear layers, with FP32 master weights to preserve accuracy. Optimizer state moves to CPU memory over NVLink-C2C, so the 816B-parameter model fits on a single rack.

Ava：内存管理也是这套配置的一部分。MXFP8 用于 MoE 专家和选定的线性层，同时保留 FP32 主权重以维持精度。优化器状态通过 NVLink-C2C 转移到 CPU 内存，使这个 816B 参数的模型能够装入单个机架。

Brian: NVLink-C2C links each Vera CPU to its GPUs and has higher throughput than on GB300. Activation offloading frees GPU memory and reduces recomputation in the backward pass. That link makes offloading fast enough to improve overall training throughput. The recipe also uses FlashAttention 4, with variable-length sequence support.

Brian：NVLink-C2C 将每个 Vera CPU 与其 GPU 相连，吞吐量高于 GB300。激活值卸载释放了 GPU 内存，并减少反向传播过程中的重新计算。这条链路让卸载速度足够快，从而提升整体训练吞吐量。这套配置还使用支持可变长度序列的 FlashAttention 4。

Ava: Under the single-rack, 64-GPU, 32K-sequence setup, MXFP8 reached up to 4x the per-GPU training throughput of the initial GB300 NVL72 baseline. BF16 reached about 3x. Both figures are for the workload modeled on Muse Spark Open pretraining.

Ava：在单机架、64 个 GPU、32K 序列长度的配置下，MXFP8 的单 GPU 训练吞吐量最高达到初始 GB300 NVL72 基线的 4 倍。BF16 达到约 3 倍。这两个数字都针对以 Muse Spark Open 预训练为原型的工作负载。

Brian: The Dist-MoE microbenchmarks are separate. With expert width 6,144, balanced routing, and 2,048 tokens per GPU, the 64-GPU training benchmark shows a 1.83x Vera Rubin speedup over GB300 for the BF16 kernel. MXFP8 Mega shows 1.81x.

Brian：Dist-MoE 的微基准测试是单独进行的。在专家宽度为 6,144、采用均衡路由、每个 GPU 处理 2,048 个 token 的条件下，64 个 GPU 的训练基准测试显示，Vera Rubin 上的 BF16 内核相较 GB300 加速了 1.83 倍。MXFP8 Mega 的加速比为 1.81 倍。

Ava: And in the 16-GPU inference microbenchmark under those conditions, the BF16 kernel shows a 1.75x Vera Rubin speedup over GB300. Those are kernel results; they don't measure the same thing as the full pretraining throughput.

Ava：在相同条件下的 16 个 GPU 推理微基准测试中，Vera Rubin 上的 BF16 内核相较 GB300 加速了 1.75 倍。这些是内核测试结果，衡量的并非完整预训练吞吐量。

Brian: The model weights and training code are openly available. PyTorch and TorchTitan improvements from this work have landed upstream. The two 816B benchmark recipes, one BF16 and one MXFP8 for 64 Vera Rubin GPUs, are still in a draft TorchTitan pull request.

Brian：模型权重和训练代码已公开提供。这项工作带来的 PyTorch 和 TorchTitan 改进已经合入上游。两套面向 64 个 Vera Rubin GPU 的 816B 基准测试配置，一套使用 BF16，另一套使用 MXFP8，目前仍处于 TorchTitan 拉取请求的草稿阶段。

Ava: Next, the team is extending the stack with async checkpointing, which saves checkpoints in the background without pausing training. They've also implemented a strictly causal MXFP8 attention kernel for long-context training and are finishing the steps before release.

Ava：接下来，团队正在为这套技术栈加入异步检查点功能，让检查点在后台保存，训练无需暂停。他们还实现了一个用于长上下文训练的严格因果 MXFP8 注意力内核，目前正在完成发布前的收尾工作。

Brian: So the up-to-4x figure is per-GPU training throughput from a short, single-rack benchmark against the initial GB300 NVL72 baseline. Software optimization and a routing change are part of that comparison. The software improvements are upstream, and the benchmark recipes are in draft. Thanks for listening.

Brian：因此，最高 4 倍这个数字指的是短时间、单机架基准测试中，相对于初始 GB300 NVL72 基线的单 GPU 训练吞吐量。软件优化和路由方式的变化都包含在这项比较中。软件改进已经合入上游，基准测试配置仍处于草稿阶段。感谢收听。

## 术语

| Term | 释义 |
|---|---|
| per-GPU training throughput | 每块 GPU 的训练吞吐量；本文最高 4 倍的结果以初始 GB300 NVL72 运行作基线，来自单机柜、64 块 GPU、32K 序列长度、每步约 210 万 token 的短时稳态基准。 |
| mixture-of-experts (MoE) | 混合专家模型；每个 token 由选中的专家处理，专家可能分布在不同 GPU 上。 |
| force-balanced routing | 强制均衡的专家路由；优化运行采用此方式，初始基线采用 learned expert routing。 |
| NVLink 6 | Vera Rubin NVL72 的机柜内互连，提供专家分发所需的 GPU 间带宽。 |
| FSDP2 sharding | TorchTitan 配方中的分片并行机制。 |
| context parallelism | 将长序列拆分到多块 GPU 上的并行方式。 |
| expert parallelism | 将专家分布到 GPU 上的并行方式；本文配方覆盖运行中的全部 64 块 GPU。 |
| Dist-MoE | 不丢弃 token 的 MoE 实现，用融合通信与计算的内核处理动态路由。 |
| MXFP8 | 本文用于 MoE 专家及部分线性层的低精度计算格式；配方同时保留 FP32 主权重。 |
| NVLink-C2C | Vera CPU 与 GPU 之间的高带宽连接，支持训练状态和激活值卸载。 |
| activation offloading | 将激活值移出 GPU，以释放显存并减少反向传播时的重计算。 |
| steady-state throughput | 稳定运行阶段的吞吐量；本文在短时基准运行中测量。 |

## 口语表达

| Phrase | 释义 |
|---|---|
| How did the throughput change before the move to Vera Rubin? | 迁移到 Vera Rubin 之前，吞吐量发生了怎样的变化？ |
| Memory is another part of the recipe. | 内存管理也是这套训练配方的一部分。 |
| The Dist-MoE microbenchmarks are separate. | Dist-MoE 的微基准测试是另一组独立结果。 |
| Those are kernel results; they don't measure the same thing as the full pretraining throughput. | 那些是内核测试结果，衡量的不是完整预训练的吞吐量。 |
| The model weights and training code are openly available. | 模型权重和训练代码均已公开。 |
| Thanks for listening. | 感谢收听。 |

## 中文内容总结

Meta 与 NVIDIA 使用 TorchTitan，在早期 Vera Rubin NVL72 系统上运行仿照 Muse Spark Open 的预训练负载。相较最初的 GB300 NVL72 基线，单 GPU 稳态吞吐量在 MXFP8 下最高达到 4 倍，BF16 下约为 3 倍。这是短时基准测试结果，并非完整训练耗时或模型质量的比较。

### 问题与实现

混合专家模型只让每个 token 使用选中的专家，因此训练速度既取决于低精度计算，也取决于 GPU 间的 token 传输。两团队将 FSDP2 参数切分、长序列的上下文并行和跨 64 个 GPU 的专家并行组合进 TorchTitan。Dist-MoE 使用面向 NVIDIA SM100 及更新 GPU 的融合计算与通信内核，处理动态路由的 token 且不丢弃 token；配套优化包括 FlashAttention 4、MXFP8 训练、激活卸载和优化器状态卸载。MXFP8 方案保留 FP32 主权重，状态卸载使 816B 参数模型能放入单个机架。

### 硬件作用

Vera Rubin NVL72 的 NVLink 6 将 72 个 Rubin GPU 和 36 个 Vera CPU 连入同一域，标称带宽为每 GPU 3.6 TB/s、每机架 260 TB/s。更快的 NVLink-C2C 连接有助于把激活和优化器状态移往 CPU 内存，并减少传输占用的训练时间。文章还介绍了跨机架网络方案，但本次吞吐量测试仅在单机架内进行。

### 测量结果与条件

测试使用单个 NVL72 机架中的 64 个 GPU、32K 序列长度和每步约 210 万个 token。作者报告，先在 GB300 NVL72 上优化 TorchTitan，使最初的 MXFP8 吞吐量翻倍；在 Vera Rubin NVL72 上继续优化后再提高约一倍，合计最高 4 倍。Dist-MoE 微基准另测得，Vera Rubin 相对 GB300 的训练内核加速为 BF16 的 1.83 倍和 MXFP8 Mega 的 1.81 倍；16 GPU 推理内核的对应加速为 BF16 的 1.75 倍、MXFP8 Mega 的 1.64 倍和 NVFP4 Mega 的 1.43 倍。

### 结果边界

主测试记录的是短时运行的稳态吞吐量。最初基线使用学习式专家路由，优化后的运行使用强制均衡路由，因此最高 4 倍包含软件、硬件和测试配置变化，不能单独归因于 Vera Rubin。微基准也有独立条件：专家宽度为 6144，采用均衡路由，每 GPU 处理 2048 个 token。文章没有给出完整训练的耗时、精度结果或跨机架实测吞吐量。

### 复现与后续工作

模型权重和训练代码已开放，相关 PyTorch 与 TorchTitan 改进已提交上游。文章使用的两套 816B、64 GPU 基准配方分别对应 BF16 和 MXFP8，目前见于 TorchTitan 草稿 PR，尚待正式合入；复现还依赖文中列出的开发版组件，包括 PyTorch nightly 2.16.0.dev20261119+cu134。团队计划继续开发异步检查点、更快的内核，以及保持严格因果性的 MXFP8 注意力内核，这些不属于本次已报告的吞吐量结果。
