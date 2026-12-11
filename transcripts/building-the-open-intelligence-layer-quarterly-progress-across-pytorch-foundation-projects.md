# PyTorch Foundation: From Training to Model Loading

原文：[Building the Open Intelligence Layer: Quarterly Progress Across PyTorch Foundation Projects - PyTorch](https://pytorch.org/blog/building-the-open-intelligence-layer-quarterly-progress-across-pytorch-foundation-projects/)

## 摘要

这篇 2026 年 12 月发布的文章回顾了 PyTorch Foundation 多个项目的第三季度进展，也提到 10 月推出的 vLLM TorchTPU。PyTorch 2.15 改进了 torch.compile 和分布式执行栈；vLLM 统一使用 Model Runner V2，并扩展了 KV 缓存卸载能力。DeepSpeed 推进训练内存卸载，Ray 加强大规模运行的可靠性并推出实验性沙箱，Helion 扩展跨硬件内核后端。在文中所述的 704 GB 检查点、八块 GPU、vLLM 冷加载测试中，Safetensors 预取加载器将使用 0.8 默认加载器时超过一小时的加载时间缩短至约 15 秒。

## 对话

Ava: Cold loading a 704 GB checkpoint across eight GPUs with vLLM dropped from over an hour with the 0.8 default loader to about 15 seconds with Safetensors' prefetch loader.

Ava：使用 vLLM 在 8 块 GPU 上冷加载一个 704 GB 的检查点时，加载时间从使用 0.8 默认加载器的超过 1 小时，降到了使用 Safetensors 预取加载器的约 15 秒。

Brian: That's one part of a wider PyTorch Foundation update. It covers Q3 engineering work across PyTorch, vLLM, DeepSpeed, Ray, Helion, and Safetensors, plus an October TorchTPU launch.

Brian：这只是 PyTorch Foundation 更大范围更新的一部分。更新涵盖了 PyTorch、vLLM、DeepSpeed、Ray、Helion 和 Safetensors 在 Q3 的工程工作，以及 10 月推出的 TorchTPU。

Ava: The core project shipped three releases in Q3, culminating in PyTorch 2.15. For a training stack, I'm interested in what changed in the compiler and distributed path.

Ava：核心项目在 Q3 发布了 3 个版本，最终推出了 PyTorch 2.15。对于训练技术栈，我想了解编译器和分布式执行方面有哪些变化。

Brian: The article reports performance and stability gains across torch.compile and the distributed execution stack. Contributors also closed more than 3,000 open issues in a single month while reducing a long-standing TorchScript backlog.

Brian：文章称，torch.compile 和分布式执行技术栈的性能与稳定性都有提升。贡献者还在 1 个月内关闭了超过 3,000 个未解决的问题，同时减少了长期积压的 TorchScript 问题。

Ava: Hardware coverage moved too: initial enablement for NVIDIA Rubin architectures, experimental ROCm wheels for AMD platforms, and updates for Intel architectures.

Ava：硬件支持范围也扩大了：初步支持 NVIDIA Rubin 架构，提供适用于 AMD 平台的实验性 ROCm wheel 包，并更新了对 Intel 架构的支持。

Brian: ExecuTorch is also gaining traction in embedded and local deployments, while AOTInductor connects work between cloud servers and edge devices. Serving has its own set of changes, starting with vLLM's engine.

Brian：ExecuTorch 在嵌入式和本地部署中也越来越受欢迎，而 AOTInductor 将云服务器与边缘设备上的工作连接起来。服务部署方面也有一系列变化，先从 vLLM 的引擎说起。

Ava: Model Runner V2 is now vLLM's only execution engine. Removing V1 deleted 37,000 lines, and v0.34 will be the first release without it. Does that also change how long-context requests use the KV cache?

Ava：Model Runner V2 现在是 vLLM 唯一的执行引擎。移除 V1 删除了 37,000 行代码，v0.34 将是首个不包含它的版本。这是否也改变了长上下文请求使用 KV 缓存的方式？

Brian: The KV cache layout is now standardized across attention types. vLLM also added native tiered KV cache offloading to CPU memory and disk, with Mooncake and LMCache integrations. Speculative decoding is a first-class part of Model Runner V2.

Brian：现在，不同注意力类型的 KV 缓存布局已经统一。vLLM 还增加了原生支持，可将 KV 缓存分层卸载到 CPU 内存和磁盘，并集成了 Mooncake 和 LMCache。推测解码是 Model Runner V2 的一项一等功能。

Ava: When a request keeps a long context, that cache has to live somewhere. vLLM also offers a Rust frontend as an opt-in, drop-in replacement for the Python API server, and it's completed the first stage of its migration to the libtorch stable ABI.

Ava：当请求要保留很长的上下文时，缓存总得存放在某个地方。vLLM 还提供了一个可选择启用的 Rust 前端，可以直接替换 Python API 服务器；它也完成了向 libtorch 稳定 ABI 迁移的第一阶段。

Brian: The hardware results have tight boundaries. In the three weeks after DeepSeek V4.1 Flash was released, vLLM improved its AgentX throughput by 5.3x on NVIDIA hardware under a 150 tokens/s per user constraint. On AMD Instinct MI355X, it matched NVIDIA HGX B300 throughput per GPU for Kimi K3 on AgentX.

Brian：这些硬件性能结果有明确的适用条件。DeepSeek V4.1 Flash 发布后的 3 周内，在每位用户 150 tokens/s 的限制下，vLLM 将其在 NVIDIA 硬件上运行 AgentX 的吞吐量提高了 5.3 倍。在 AMD Instinct MI355X 上运行 Kimi K3 的 AgentX 测试时，它达到了 NVIDIA HGX B300 的单 GPU 吞吐量。

Ava: And in October, vLLM TorchTPU launched with Google. It brings native PyTorch serving to TPUs with speculative decoding, prefix caching, KV cache offloading, and disaggregated serving.

Ava：另外，10 月，vLLM 与 Google 联合推出了 vLLM TorchTPU。它让 TPU 能够通过原生 PyTorch 提供推理服务，并支持推测解码、前缀缓存、KV 缓存卸载和分离式服务。

Brian: DeepSpeed tackles a different bottleneck. Its multi-tier offloading work targets optimizer states and activation memory for frontier model training. It also updated its hybrid engine to support transitions between distributed training and token sampling.

Brian：DeepSpeed 解决的是另一种瓶颈。它的多层级卸载工作面向前沿模型训练中的优化器状态和激活值内存。它还更新了混合引擎，以支持在分布式训练和 token 采样之间切换。

Ava: DeepSpeed established Apple Metal continuous integration, revived NPU testing, and onboarded Kunlunxin hardware. Ray's work shifts the focus from a training process to reliability across large clusters.

Ava：DeepSpeed 建立了 Apple Metal 持续集成，恢复了 NPU 测试，并接入了昆仑芯硬件。Ray 的工作则把重点从单个训练进程转向大型集群的可靠性。

Brian: The team hardened Ray on 10,000-node clusters. Ray Serve LLM and Ray Data LLM reached general availability, providing stable APIs for online serving and batch inference.

Brian：团队增强了 Ray 在 10,000 节点集群上的稳定性。Ray Serve LLM 和 Ray Data LLM 达到正式可用状态，为在线服务和批量推理提供了稳定的 API。

Ava: NVIDIA's Nemotron 3 Ultra uses Ray to coordinate reinforcement learning across more than 3,000 GPUs. For agent workloads, I'm also interested in the new sandboxes: model-generated code can run in isolated environments alongside training and inference workers.

Ava：NVIDIA 的 Nemotron 3 Ultra 使用 Ray 协调跨越超过 3,000 块 GPU 的强化学习。对于智能体工作负载，我也对新的沙箱很感兴趣：模型生成的代码可以在隔离环境中运行，并与训练和推理工作进程并行。

Brian: Those native sandboxes are experimental, developed with Google and built on gVisor. Teams can schedule them using the same Ray primitives. The launch demonstrated scaling to 100,000 sandboxes in 20 seconds across thousands of Google Kubernetes Engine nodes.

Brian：这些原生沙箱仍处于实验阶段，由团队与 Google 合作开发，基于 gVisor 构建。团队可以使用相同的 Ray 原语调度它们。发布时的演示展示了在数千个 Google Kubernetes Engine 节点上，于 20 秒内扩展到 100,000 个沙箱。

Ava: At kernel level, Helion added a CuTe DSL backend for NVIDIA Blackwell and a Pallas backend for Google TPUs. Did one kernel source perform competitively on both?

Ava：在内核层面，Helion 增加了面向 NVIDIA Blackwell 的 CuTe DSL 后端，以及面向 Google TPU 的 Pallas 后端。同一份内核源码能在两者上都取得有竞争力的性能吗？

Brian: From a single kernel source, Helion outpaced cuDNN FlashAttention 4 and FlexAttention on Blackwell, and exceeded Tokamax performance on TPU hardware. Its Megakernel compiler also fuses separate operations and overlaps computation with weight loading. The first production Megakernel runs in Spark Open Release through SGLang.

Brian：使用同一份内核源码，Helion 在 Blackwell 上的性能超过了 cuDNN FlashAttention 4 和 FlexAttention，在 TPU 硬件上也超过了 Tokamax。它的 Megakernel 编译器还能融合独立操作，并让计算与权重加载重叠进行。首个投入生产的 Megakernel 通过 SGLang 在 Spark Open Release 中运行。

Ava: Then Safetensors addresses another wait: moving weights from disk to GPU. Its prefetch API reads a checkpoint and copies it to a CUDA device in the background. As tensors arrive, the framework gets zero-copy views.

Ava：接着，Safetensors 解决了另一种等待：将权重从磁盘传到 GPU。它的预取 API 会在后台读取检查点，并将其复制到 CUDA 设备。随着张量到达，框架会获得零拷贝视图。

Brian: The prefetch plan lets each process request only the tensors or rows it needs. Anything left out isn't read or allocated. That's useful for tensor-parallel serving, where each GPU holds only its share of the model.

Brian：预取计划让每个进程只请求自己需要的张量或行。未列入计划的内容既不会被读取，也不会分配内存。这对张量并行服务很有用，因为每块 GPU 只保存模型中属于自己的那一部分。

Ava: The cold-load result we opened with used a 704 GB checkpoint served across eight GPUs with vLLM. Load time went from over an hour with the 0.8 default loader to about 15 seconds. The prefetch loader is available in the 0.9 release candidates for PyTorch on Linux.

Ava：我们开头提到的冷加载结果，使用的是通过 vLLM 在 8 块 GPU 上提供服务的 704 GB 检查点。加载时间从使用 0.8 默认加载器的超过 1 小时缩短到约 15 秒。预取加载器已包含在适用于 Linux 的 PyTorch 0.9 候选发布版本中。

Brian: So the takeaways span compiler and distributed execution, serving engines and cache placement, training memory, cluster reliability, portable kernels, and model loading. Thanks for listening.

Brian：总的来说，这些进展涉及编译器与分布式执行、服务引擎与缓存存放位置、训练内存、集群可靠性、可移植内核，以及模型加载。感谢收听。

## 术语

| Term | 释义 |
|---|---|
| torch.compile | PyTorch 的编译功能；文章报告其性能和稳定性有所改进。 |
| Model Runner V2 | vLLM 当前唯一的执行引擎。 |
| KV cache | 推理时保存注意力计算所需键和值的缓存。 |
| tiered KV cache offloading | 将 KV 缓存分层卸载到 CPU 内存和磁盘。 |
| speculative decoding | 推测解码；文章称其是 Model Runner V2 的重要组成部分，也是 TorchTPU 支持的功能。 |
| libtorch stable ABI | libtorch 的稳定二进制接口；vLLM 已完成向其迁移的第一阶段。 |
| optimizer states | 优化器在训练中维护的状态数据。 |
| activation memory | 训练过程中用于保存激活值的内存。 |
| native sandboxes | Ray 推出的实验性隔离运行环境，可与训练和推理工作进程一同调度。 |
| Megakernel | Helion 将多个独立操作融合，并让计算与权重加载重叠的内核方案。 |
| prefetch plan | 指定各进程需要哪些张量或张量行的预取计划。 |
| zero-copy views | 张量到达设备后交给框架使用、无需再复制一份数据的视图。 |
| cold load time | 文章中用于比较检查点加载器的冷加载耗时。 |

## 口语表达

| Phrase | 释义 |
|---|---|
| That's one part of a wider PyTorch Foundation update. | 这是 PyTorch Foundation 更广泛进展中的一部分。 |
| Does that also change how long-context requests use the KV cache? | 这是否也改变了长上下文请求使用 KV 缓存的方式？ |
| The hardware results have tight boundaries. | 这些硬件测试结果有明确的适用条件。 |
| That's useful for tensor-parallel serving, where each GPU holds only its share of the model. | 这对张量并行服务很有用，因为每块 GPU 只保存模型中分配给自己的部分。 |
| Then Safetensors addresses another wait: moving weights from disk to GPU. | 接下来，Safetensors 处理另一种等待：将权重从磁盘传到 GPU。 |

## 中文内容总结

PyTorch 基金会汇总了 PyTorch、vLLM、DeepSpeed、Ray、Helion 和 Safetensors 的近期进展，重点是降低模型训练、推理服务、跨硬件运行和权重加载的成本与复杂度。文中既有已发布功能和特定环境下的测试结果，也有仍在开发的计划。

### PyTorch 与硬件支持

PyTorch 第三季度发布了三个版本，最新为 2.15，改进了 torch.compile 和分布式执行的性能与稳定性。社区在一个月内关闭了超过 3000 个问题，包括积压的 TorchScript 问题。硬件方面，项目初步支持 NVIDIA Rubin，推出实验性 AMD ROCm 安装包，并更新了 Intel 平台支持。ExecuTorch 面向移动和边缘设备，AOTInductor 则推进云端与边缘设备之间的部署衔接。

### vLLM 推理引擎

vLLM 将 Model Runner V2 作为唯一执行引擎，移除 V1 代码；v0.34 将是首个不含 V1 的版本。可选的 Rust 前端、统一的 KV 缓存布局，以及向 libtorch 稳定 ABI 迁移，旨在简化服务架构。针对长上下文和智能体负载，vLLM 支持将 KV 缓存分层卸载至 CPU 内存和磁盘，并扩展了推测解码、模型首发支持及 AMD、Google TPU 适配。

### vLLM 性能结果及条件

文章报告，DeepSeek V4.1 Flash 发布后三周内，在每用户每秒 150 token 的约束下，vLLM 的 AgentX 吞吐量提高 5.3 倍。在配备 P/D 分离和 Wide-EP 的整机 GB300 NVL72 上，报告值为每 GPU 每秒 954K token，解码吞吐量与 DeepInfer 相差不超过 6%。在 Vera Rubin NVL72 上，每用户每秒 387 token 时，吞吐量达到 GB300 NVL72 的 58 倍。这些数字对应不同硬件和负载条件，不能直接视为通用加速幅度。

### DeepSpeed 与 Ray

DeepSpeed 正开发优化器状态和激活值的多层内存卸载，同时恢复混合引擎工作，推进模型蒸馏、Ray 原生流水线并行和自动专家并行；Apple Metal 持续集成、NPU 测试及昆仑芯接入扩大了硬件覆盖。Ray 强化了万节点集群的可靠性，Ray Serve LLM 和 Ray Data LLM 已提供正式可用的在线服务与批量推理接口。前沿模型方面，NVIDIA Nemotron 3 Ultra 用 Ray 协调超过 3000 个 GPU 上的强化学习。科学 AI 方面，Lila Sciences 与 SkyRL 展示了单序列百万 token 的 GLM 训练，Periodic Labs 用 Ray 支持训练分析实验的模型。Ray 基于 gVisor 的原生沙箱仍属实验功能；团队演示了在数千个 Google Kubernetes Engine 节点上于 20 秒内启动 10 万个沙箱。

### Helion 与 Safetensors

Helion 增加面向 NVIDIA Blackwell 的 CuTe DSL 后端和面向 Google TPU 的 Pallas 后端，并推出可融合操作、重叠计算与权重加载的 Megakernel 编译器。文章称，同一内核源码在 Blackwell 上超过 cuDNN FlashAttention 4 和 FlexAttention，在 TPU 上超过 Tokamax，但未提供统一的跨设备性能数字。Safetensors 的预取 API 可按进程所需张量或行读取权重并后台复制到 CUDA。在八 GPU 的 vLLM 场景下，704 GB 检查点的冷加载时间从使用 0.8 默认加载器时的超过一小时降至约 15 秒。预取加载器已在面向 Linux 上 PyTorch 的 0.9 候选版中提供。
