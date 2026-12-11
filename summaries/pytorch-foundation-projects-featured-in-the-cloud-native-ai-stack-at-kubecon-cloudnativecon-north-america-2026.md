# PyTorch 项目与 Kubernetes 协作进展

依据：原文

来源：https://pytorch.org/blog/pytorch-foundation-projects-featured-in-the-cloud-native-ai-stack-at-kubecon-cloudnativecon-north-america-2026/

在盐湖城举行的 KubeCon + CloudNativeCon North America 2026 上，PyTorch 基金会回顾了旗下项目与云原生社区在训练、强化学习和推理中的协作。大会主题演讲称，过去八个月行业推理流量增长了 4 倍，智能体已占推理流量的 70% 以上；文章未提供这些数字的统计方法。

### 分布式训练

Kubeflow 宣布从 CNCF 毕业，达到该基金会的最高项目成熟度级别。自 2017 年启动以来，它累计下载超过 5 亿次，贡献者接近 9000 人。其子项目覆盖数据处理、分布式训练与强化学习、超参数优化、交互式开发、工作流和模型目录。PyTorch 与 Kubeflow 的协作将 TorchElastic 引入 Kubernetes，其弹性训练能力后来进入 torchrun。另一个案例结合 Kubeflow Trainer 与 KAI Scheduler，按拓扑为 PyTorchJobs 进行组调度，让主节点和工作节点在同一机架上一起启动。

### 强化学习工作负载

KubeRay 宣布加入 CNCF，成为沙箱项目。文章将 Kubernetes 定位为集群管理层，将 Ray 定位为集群内的工作负载运行时，负责进程调度、协调、数据移动和故障处理。单个强化学习任务可能同时包含训练、推理、沙箱和执行智能体，各部分需要频繁同步权重和传输数据，也有不同的硬件与故障处理要求。这解释了两个项目需要共享信息、协同演进的原因。

### 生产推理与测试结果

CoreWeave 分享了从生产推理和强化学习负载中发现问题，并向 vLLM 回馈稳定性及 API 正确性修复的经验。以 vLLM 为主要推理引擎的 llm-d 在此前 PyTorch Conference 的演示中，用固定数量的 GPU 运行 1000 个 Hermes 智能体并提高吞吐量；文章未给出吞吐量数值或 GPU 配置。另一项 KServe 方案针对 vLLM Pod 冷启动时重复编译 GPU 内核的问题：首次启动后将编译结果保存为签名 OCI 制品，供新 Pod 加载。在突发流量测试中，Pod 就绪时间缩短 30% 至 70%，幅度取决于模型大小和 GPU 类型。

### 适用范围与意义

这些演示和测试展示了开源 AI 项目与 Kubernetes 基础设施的具体集成方式，不能直接推断所有部署都能获得相同收益。文章主张跨基金会协作与向上游回馈，以减少重复开发，并让训练和推理工具更容易互通。
