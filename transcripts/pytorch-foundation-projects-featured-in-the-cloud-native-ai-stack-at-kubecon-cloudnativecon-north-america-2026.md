# PyTorch Projects in the Cloud Native AI Stack

原文：[PyTorch Foundation Projects Featured in the Cloud Native AI Stack at KubeCon + CloudNativeCon North America 2026 - PyTorch](https://pytorch.org/blog/pytorch-foundation-projects-featured-in-the-cloud-native-ai-stack-at-kubecon-cloudnativecon-north-america-2026/)

## 摘要

在盐湖城举行的 KubeCon + CloudNativeCon North America 2026 上，开场主题演讲称，行业推理流量在此前八个月增至原来的 4 倍，智能体占全部推理流量的 70% 以上。Kubeflow 正式从 CNCF 毕业，主题演讲介绍了 TorchElastic 和 PyTorchJobs 的跨项目协作；KubeRay 则宣布作为沙箱项目加入 CNCF。以 vLLM 为主要推理引擎的 llm-d 在固定 GPU 资源上运行 1,000 个 Hermes 智能体的演示中提高了吞吐量。另一项针对突发流量的测试显示，KServe 内核缓存使 vLLM Pod 就绪时间缩短了 30% 到 70%，具体幅度取决于模型大小和 GPU 类型。

## 对话

Ava: At KubeCon + CloudNativeCon North America 2026 in Salt Lake City, the opening keynote said inference traffic across the industry had grown 4x in the previous eight months, and agents made up more than 70% of all inference traffic. That makes the infrastructure behind these workloads worth a closer look.

Ava：在盐湖城举行的 KubeCon + CloudNativeCon North America 2026 上，开幕主题演讲提到，过去8个月里，全行业的推理流量增长了4倍，智能体产生的流量占全部推理流量的70%以上。这让支撑这些工作负载的基础设施值得进一步了解。

Brian: PyTorch Foundation projects were central to that discussion: PyTorch and DeepSpeed in Kubeflow's story, Ray through KubeRay, and vLLM alongside llm-d. The common setting was Kubernetes.

Brian：PyTorch Foundation 的项目是这场讨论的核心：Kubeflow 涉及 PyTorch 和 DeepSpeed，KubeRay 涉及 Ray，还有与 llm-d 配合的 vLLM。它们共同的运行环境是 Kubernetes。

Ava: Kubeflow has officially graduated from the CNCF, its highest maturity level. Since its 2017 launch, it's passed 500 million downloads and grown to nearly 9,000 contributors. Its Trainer covers distributed training and RL on Kubernetes, while Pipelines handles end-to-end workflows.

Ava：Kubeflow 已正式从 CNCF 毕业，达到其最高成熟度级别。自2017年推出以来，Kubeflow 的下载量已超过5亿次，贡献者人数增至近9000人。它的 Trainer 支持在 Kubernetes 上进行分布式训练和强化学习（RL），Pipelines 则负责端到端工作流。

Brian: The keynote gave two concrete links to PyTorch. The communities brought TorchElastic to Kubernetes, helping make elastic distributed training a first-class support in PyTorch. That capability later became part of torchrun. NVIDIA's Run:ai team also built on Kubeflow Trainer alongside KAI Scheduler to gang-schedule PyTorchJobs and other distributed workloads with topology awareness, so leaders and workers start together on the same rack.

Brian：主题演讲举出了两个与 PyTorch 的具体联系。相关社区将 TorchElastic 引入 Kubernetes，帮助弹性分布式训练成为 PyTorch 的一等支持能力。这项能力后来成为 torchrun 的一部分。NVIDIA 的 Run:ai 团队还基于 Kubeflow Trainer，结合 KAI Scheduler，以感知拓扑的方式对 PyTorchJobs 和其他分布式工作负载进行成组调度，让主节点和工作节点在同一机架上一起启动。

Ava: A single RL workload can involve training, inference, sandboxes, and rollout agents, tied together by fast weight sync and constant data movement. Each component can have its own failure handling, hardware requirements, and topology needs. If Kubernetes manages the cluster, what handles the workload inside it?

Ava：单个强化学习工作负载可能涉及训练、推理、沙箱和执行 rollout 的智能体，它们通过快速同步权重和持续的数据传输连接在一起。每个组件都可能有自己的故障处理方式、硬件要求和拓扑需求。如果 Kubernetes 管理的是集群，那么集群内部的工作负载由谁来管理？

Brian: Ray is the workload runtime. It schedules and coordinates processes, moves data, and handles failures, while Kubernetes manages the cluster. Robert Nishihara also announced that KubeRay is joining the CNCF as a sandbox project.

Brian：Ray 是工作负载运行时。Kubernetes 管理集群，而 Ray 负责调度和协调进程、传输数据以及处理故障。Robert Nishihara 还宣布，KubeRay 将作为沙箱项目加入 CNCF。

Ava: On the serving side, llm-d is a Kubernetes-native distributed inference framework. vLLM is its primary inference engine, and llm-d coordinates a fleet of vLLM instances across a cluster. The conference demo put that setup under a fixed GPU footprint.

Ava：在推理服务方面，llm-d 是一个 Kubernetes 原生的分布式推理框架。vLLM 是它的主要推理引擎，llm-d 则负责协调集群中的一组 vLLM 实例。大会演示在固定的 GPU 资源规模下运行了这套方案。

Brian: The demo ran 1,000 Hermes agents on a fixed set of GPUs and increased throughput without growing the footprint. It ran live at PyTorch Conference in October, and a clip was played during the KubeCon keynote.

Brian：演示在一组固定的 GPU 上运行了1000个 Hermes 智能体，并在不增加 GPU 资源的情况下提高了吞吐量。这个演示于10月在 PyTorch Conference 现场运行，KubeCon 的主题演讲中播放了演示片段。

Ava: There's also a bottleneck before a new vLLM pod is ready to serve. GPU kernel compilation can take a large share of the cold start. It repeats on every new pod and restart, even when the model weights are cached.

Ava：新的 vLLM Pod 准备好提供服务之前，还有一个瓶颈。GPU 内核编译可能占用冷启动时间的很大一部分。即使模型权重已经缓存，每次创建新 Pod 或重启时仍会重复编译。

Brian: The KServe-based approach captures compiled kernels during the first cold start, stores them as signed OCI artifacts, and caches them alongside the LLMInferenceService. New pods load those kernels instead of recompiling them during scale-out. In tests under burst traffic, vLLM pod readiness time fell by 30% to 70%, depending on model size and GPU type.

Brian：基于 KServe 的方案在首次冷启动时收集已编译的内核，将其存储为经过签名的 OCI 制品，并与 LLMInferenceService 一同缓存。扩容时，新 Pod 会加载这些内核，而不用重新编译。在突发流量下的测试中，vLLM Pod 达到就绪状态所需的时间缩短了30%至70%，具体幅度取决于模型大小和 GPU 类型。

Ava: Production experience feeds back into vLLM, too. Rita Zhang said CoreWeave contributes production hardening and API correctness fixes, drawing on its inference and RL workloads.

Ava：生产环境中的经验也会反过来改进 vLLM。Rita Zhang 表示，CoreWeave 根据其推理和强化学习工作负载的经验，为 vLLM 贡献了生产环境稳定性方面的改进和 API 正确性修复。

Brian: So Kubeflow helps deploy and schedule distributed PyTorch work, Ray coordinates complex RL workloads inside the cluster, and llm-d coordinates vLLM instances for inference. Across them, the article's theme is open projects sharing improvements upstream. Thanks for listening.

Brian：所以，Kubeflow 帮助部署和调度分布式 PyTorch 工作，Ray 在集群内部协调复杂的强化学习工作负载，llm-d 则协调用于推理的 vLLM 实例。贯穿这些项目的文章主题是：开放项目共同将改进贡献回上游。感谢收听。

## 术语

| Term | 释义 |
|---|---|
| CNCF graduation | CNCF 的最高项目成熟度级别 |
| Kubeflow Trainer | Kubeflow 中支持分布式训练和强化学习的子项目 |
| TorchElastic | 与弹性分布式 PyTorch 训练相关的能力，后来成为 torchrun 的一部分 |
| gang scheduling | 让分布式工作负载的相关进程一起启动的调度方式 |
| topology awareness | 调度时考虑节点的拓扑位置 |
| KubeRay | 连接 Ray 与 Kubernetes、宣布加入 CNCF 沙箱的项目 |
| Ray | 负责进程调度、协调、数据移动和故障处理的工作负载运行时 |
| llm-d | 以 vLLM 为主要推理引擎的 Kubernetes 原生分布式推理框架 |
| vLLM | 文中用于大语言模型服务的推理引擎 |
| cold start | 新 Pod 启动并达到就绪状态的过程 |
| OCI artifacts | 文中用于保存已编译内核的签名制品 |
| pod readiness time | Pod 达到就绪状态所需的时间 |

## 口语表达

| Phrase | 释义 |
|---|---|
| worth a closer look | 值得进一步看看 |
| The common setting was Kubernetes. | 共同的运行环境是 Kubernetes |
| a large share of the cold start | 冷启动耗时中的很大一部分 |
| even when the model weights are cached | 即使模型权重已缓存 |
| without growing the footprint | 不增加资源占用 |
| depending on model size and GPU type | 具体取决于模型大小和 GPU 类型 |
| Thanks for listening. | 感谢收听。 |

## 中文内容总结

在盐湖城举行的 KubeCon + CloudNativeCon North America 2026 上，PyTorch 基金会回顾了旗下项目与云原生社区在训练、强化学习和推理中的协作。大会主题演讲称，过去八个月行业推理流量增长了 4 倍，智能体已占推理流量的 70% 以上；文章未提供这些数字的统计方法。

### 分布式训练

Kubeflow 宣布从 CNCF 毕业，达到该基金会的最高项目成熟度级别。自 2017 年启动以来，它累计下载超过 5 亿次，贡献者接近 9000 人。其子项目覆盖数据处理、分布式训练与强化学习、超参数优化、交互式开发、工作流和模型目录。PyTorch 与 Kubeflow 的协作将 TorchElastic 引入 Kubernetes，其弹性训练能力后来进入 torchrun。另一个案例结合 Kubeflow Trainer 与 KAI Scheduler，按拓扑为 PyTorchJobs 进行组调度，让主节点和工作节点在同一机架上一起启动。

### 强化学习工作负载

KubeRay 宣布加入 CNCF，成为沙箱项目。文章将 Kubernetes 定位为集群管理层，将 Ray 定位为集群内的工作负载运行时，负责进程调度、协调、数据移动和故障处理。单个强化学习任务可能同时包含训练、推理、沙箱和执行智能体，各部分需要频繁同步权重和传输数据，也有不同的硬件与故障处理要求。这解释了两个项目需要共享信息、协同演进的原因。

### 生产推理与测试结果

CoreWeave 分享了从生产推理和强化学习负载中发现问题，并向 vLLM 回馈稳定性及 API 正确性修复的经验。以 vLLM 为主要推理引擎的 llm-d 在此前 PyTorch Conference 的演示中，用固定数量的 GPU 运行 1000 个 Hermes 智能体并提高吞吐量；文章未给出吞吐量数值或 GPU 配置。另一项 KServe 方案针对 vLLM Pod 冷启动时重复编译 GPU 内核的问题：首次启动后将编译结果保存为签名 OCI 制品，供新 Pod 加载。在突发流量测试中，Pod 就绪时间缩短 30% 至 70%，幅度取决于模型大小和 GPU 类型。

### 适用范围与意义

这些演示和测试展示了开源 AI 项目与 Kubernetes 基础设施的具体集成方式，不能直接推断所有部署都能获得相同收益。文章主张跨基金会协作与向上游回馈，以减少重复开发，并让训练和推理工具更容易互通。
