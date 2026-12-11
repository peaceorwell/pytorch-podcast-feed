# PyTorch 基金会项目季度进展

依据：原文

来源：https://pytorch.org/blog/building-the-open-intelligence-layer-quarterly-progress-across-pytorch-foundation-projects/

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
