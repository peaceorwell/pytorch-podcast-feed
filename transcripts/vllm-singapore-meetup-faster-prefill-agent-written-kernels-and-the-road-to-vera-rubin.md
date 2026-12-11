# Inside the vLLM Singapore Meetup

原文：[vLLM Singapore Meetup: Faster Prefill, Agent-Written Kernels and the Road to Vera Rubin - PyTorch](https://pytorch.org/blog/vllm-singapore-meetup-faster-prefill-agent-written-kernels-and-the-road-to-vera-rubin/)

## 摘要

新加坡 vLLM 聚会展示了预填充、视频推理、强化学习训练和新硬件适配方面的进展。在 2 张 GB300 上运行 MiniMax-M3.1-Flash 时，PP2 的最大预填充吞吐量最高达到 TEP2 + SP 的 1.37 倍，但不同 TTFT 目标下的优势会变化。vLLM-Omni 在 4 张 H200 上实时服务一个 LingBot-World 2.0 交互会话；精确匹配的内核则帮助异步强化学习缩短每次更新的时间。演讲还讨论了 SM12x 的内核选择、Vera Rubin 的内存局部性，以及企业代理执行环境的隔离与审计。

## 对话

Ava: At the Singapore vLLM meetup, PP2 gave up to 1.37× the max prefill throughput of TEP2 + SP on MiniMax-M3.1-Flash with 2 GB300 GPUs. What made a pipeline layout win?

Ava：在新加坡的vLLM聚会上，使用2块GB300 GPU运行MiniMax-M3.1-Flash时，PP2的最高预填充吞吐量可达TEP2 + SP的1.37倍。为什么流水线布局能胜出？

Brian: The workload matters. In the agentic traffic discussed at the meetup, one turn has roughly 100K input tokens, about 95% cached. With a 3 s time-to-first-token target for 5K new tokens, the per-token budget is about 33× tighter than decode's.

Brian：工作负载很关键。聚会上讨论的智能体流量中，单轮约有100K个输入token，其中约95%已缓存。如果要在3 s的首token响应时间目标内处理5K个新token，那么每个token的时间预算比解码阶段紧约33倍。

Ava: The meetup took place on November 13, 2026, at SGInnovate in Singapore, hosted by Inferact and NVIDIA. Speakers also covered workstation GPUs, video world models, RL training, and Vera Rubin.

Ava：这场聚会于2026年11月13日在新加坡的SGInnovate举行，由Inferact和NVIDIA主办。演讲者还讨论了工作站GPU、视频世界模型、强化学习训练以及Vera Rubin。

Brian: vLLM began at UC Berkeley and now sits under the PyTorch Foundation. Two themes ran through the day: reducing communication costs and using AI agents to write and tune kernels.

Brian：vLLM始于UC Berkeley，如今隶属于PyTorch Foundation。当天贯穿始终的两个主题是降低通信成本，以及用AI智能体编写和调优内核。

Ava: Let's stay with prefill. What does PP2 remove from the critical path?

Ava：我们继续谈预填充。PP2从关键路径上移除了什么？

Brian: It removes most of the collectives that compete with compute. But the stages need balancing by measured time, rather than layer count. Capping step size reduces pipeline fill and drain, while copy engines handle activation transfers.

Brian：它移除了大部分与计算争抢资源的集合通信操作。不过，各阶段需要按实测耗时来平衡，而不能只按层数。限制步长可以减少流水线填充和排空的开销，激活值的传输则交给拷贝引擎处理。

Ava: Moving those transfers to copy engines cut p50 TTFT by 13–20% near saturation, and it's now on by default on NVLink. So is PP2 always the best choice?

Ava：把这些传输交给拷贝引擎后，接近饱和时的p50 TTFT降低了13–20%；在NVLink上，这项功能现在也默认开启了。那么PP2总是最佳选择吗？

Brian: No. With fixed step sizes, TEP2 + SP still wins at a tight 0.75 s TTFT target, while PP2 wins at looser targets. A new PP-aware scheduler sizes each micro-batch from the queue. It matches the best hand-tuned step size without tuning and puts PP2 ahead from about 0.5 s upward.

Brian：不是。使用固定步长时，在严格的0.75 s TTFT目标下，TEP2 + SP仍然胜出；目标放宽后，PP2才胜出。新的PP感知调度器根据队列确定每个微批次的大小，无需调参就能达到手工调优的最佳步长所取得的性能，并让PP2从约0.5 s及以上的目标开始领先。

Ava: SM12x has a different communication constraint. RTX PRO and DGX Spark cards have PCIe Gen5 but no NVLink, so the parallel layout matters there too.

Ava：SM12x面临另一种通信限制。RTX PRO和DGX Spark显卡有PCIe Gen5，却没有NVLink，因此并行布局在那里同样重要。

Brian: Jie Fang showed how kernel coverage grew. FlashInfer feature categories with dedicated SM12x kernels went from 0 of 17 in January to 14 of 17 in October, with AI coding agents helping development.

Brian：Jie Fang展示了内核覆盖范围的扩大：在17类FlashInfer功能中，拥有专用SM12x内核的类别从1月的0类增加到10月的14类，AI编程智能体也协助了开发。

Ava: And a kernel has to be selected to help. A one-line dispatch fix gave 17.7% more throughput, while preferring W4A4 for NVFP4 linears gave 23.8% more.

Ava：内核还得被选中才能发挥作用。一行代码的分派修复使吞吐量提高了17.7%，而对NVFP4线性层优先采用W4A4则使吞吐量提高了23.8%。

Brian: With TP2 × PP2 instead of TP4, prefill throughput was 1.37× as high. Separately, on 8 RTX PRO 5000 GPUs, a 32K-token prefill took 939 ms.

Brian：采用TP2 × PP2而非TP4时，预填充吞吐量达到原来的1.37倍。另外，在8块RTX PRO 5000 GPU上，预填充32K个token耗时939 ms。

Ava: World models shift the timing problem again. vLLM-Omni served LingBot-World 2.0 in real time for one interactive session on 4 H200 GPUs. How does it keep a session's state?

Ava：世界模型又改变了时序上的难题。vLLM-Omni在4块H200 GPU上，为一个交互会话实时运行LingBot-World 2.0。它如何维持会话状态？

Brian: Its new AR-Diffusion engine reuses vLLM's paged KV cache manager and generates video chunk by chunk. The rule of thumb is KV lifetime: DiffusionEngine handles KV that lives for one request, while the new engine handles KV that lives for a whole interactive session.

Brian：它的新AR-Diffusion引擎复用vLLM的分页KV缓存管理器，逐块生成视频。判断该用哪个引擎，可以看KV的生命周期：DiffusionEngine处理仅在单次请求期间存在的KV，新引擎则处理贯穿整个交互会话的KV。

Ava: Ulysses sequence parallelism cut one block on H200 from 2,397 ms to 725 ms. But a faster block alone doesn't tell us whether the video can keep up.

Ava：Ulysses序列并行将H200上单个视频块的处理时间从2,397 ms缩短到725 ms。但单个块处理得更快，并不能说明视频能否持续跟上实时进度。

Brian: For each 12-frame chunk, the latest main branch was 1.9× faster than September with no quality loss. With every opt-in option, it was 2.75× faster at 22.5 fps, above the 12 fps real-time bar.

Brian：对于每个 12 帧分块，最新主分支的速度是 9 月版本的 1.9 倍，画质没有下降。启用所有可选选项后，速度达到原来的 2.75 倍，即 22.5 fps，超过了 12 fps 的实时门槛。

Ava: That leaves room to overlap chunks. What did the Noisy PP preview change?

Ava：这样就有余地让各分块的处理过程重叠了。Noisy PP 预览版带来了什么变化？

Brian: It lets later chunks start using earlier chunks' in-progress KV. On CausVid-Wan 1.3B, it raised steady-state throughput 2.85×. The team also announced OpenDirector, an open-source video agent built on vLLM-Omni.

Brian：它让后续分块可以在前面分块的 KV 仍在生成时就开始使用这些 KV。在 CausVid-Wan 1.3B 上，它使稳态吞吐量达到原来的 2.85 倍。团队还发布了 OpenDirector，这是一款基于 vLLM-Omni 构建的开源视频智能体。

Ava: The RL talk raises a correctness issue. Why must the trainer's kernels match the rollout's kernels exactly?

Ava：这场关于 RL 的演讲提出了一个正确性问题：为什么训练器的内核必须与 rollout 的内核完全一致？

Brian: Floating-point addition isn't associative. If rollout and trainer kernels split the same sum differently, their outputs can drift. On DeepSeek V4, standard kernels showed rising KL mismatch and the run collapsed within about 100 RL steps. Exact kernels kept KL at 0.

Brian：浮点数加法不满足结合律。如果 rollout 和训练器的内核以不同方式拆分同一个求和运算，输出就可能逐渐偏离。在 DeepSeek V4 上，使用标准内核时，KL 不匹配程度不断上升，训练在大约 100 个 RL 步骤内崩溃；使用完全一致的内核则使 KL 保持在 0。

Ava: The agent loop first checks each layer bit for bit, then swaps in faster kernels and checks again for zero difference. That's a strict target for an AI coding agent.

Ava：智能体循环首先逐位检查每一层，然后换上速度更快的内核，再次检查，确保差异为零。对 AI 编码智能体来说，这是一个严格的目标。

Brian: That exact match also changes async RL. REINFORCE Zero reweights every token without clipping, gates, or dropped samples. It reached 48.80% accuracy versus 48.91% for sync RL, while time per update fell from 49.4 s to 20.6 s, a 2.40× speedup.

Brian：这种精确匹配也改变了异步RL。REINFORCE Zero会重新调整每个token的权重，不进行裁剪，不设置门控，也不丢弃样本。它的准确率达到48.80%，同步RL为48.91%；每次更新的耗时则从49.4 s降至20.6 s，速度提升2.40×。

Ava: Vera Rubin brings a hardware question. vLLM ran on it from day 0 because Blackwell kernels ran unchanged, but peak performance needs Rubin-specific kernels. What's different about locality?

Ava：Vera Rubin 带来了一个硬件问题。vLLM 从第 0 天起就能在它上面运行，因为 Blackwell 内核无需修改即可运行，但要达到峰值性能，还需要专为 Rubin 编写的内核。局部性方面有什么不同？

Brian: Rubin has two dies, each a locality domain with its own SMs, L2, and HBM4 stacks. By default, about half a kernel's memory traffic crosses the L2 fabric. The team says to put memory and compute in the same domain and query the domain count instead of assuming it.

Brian：Rubin 有 2 个芯片裸片，每个都是一个局部性域，拥有自己的 SM、L2 和 HBM4 堆栈。默认情况下，一个内核大约一半的内存流量会经过 L2 互连网络。团队建议把内存和计算放在同一个域中，并查询域的数量，而不是预先假定它有多少个域。

Ava: In vLLM, localizing MoE experts in decode brought the most benefit. Memory-bound decode kernels gained 8–29%, and TMA load rose from 13.4 to 18.7 TB/s against a 19.2 TB/s HBM peak.

Ava：在 vLLM 中，收益最大的是将解码阶段的 MoE 专家局部化。受内存带宽限制的解码内核性能提升了 8–29%，TMA 加载吞吐量从 13.4 TB/s 升至 18.7 TB/s，而 HBM 的峰值为 19.2 TB/s。

Brian: On InferenceX, MiniMax M3.1-Flash on Vera Rubin NVL72 reached about 4.3–6.5× the tokens per dollar of GB300 at matched interactivity.

Brian：在 InferenceX 上，Vera Rubin NVL72 运行 MiniMax M3.1-Flash 时，在交互性相当的条件下，每美元生成的 token 数约为 GB300 的 4.3–6.5×。

Ava: The enterprise session covered another kind of boundary. Agents can run concurrently, change system state, and hold credentials. Sean Zhan argued that every execution is a security-boundary event.

Ava：企业专场讨论了另一种边界。智能体可以并发运行、改变系统状态，还能持有凭据。Sean Zhan 认为，每次执行都会触及安全边界。

Brian: He described MicroVMs for isolation, least-privilege policies for network egress and credentials, and audit trails that make actions replayable. He also pointed to snapshotting and hibernation for making million-scale concurrency economically viable.

Brian：他介绍了用于隔离的 MicroVM、针对网络出站流量和凭据的最小权限策略，以及能让操作被重放的审计记录。他还提到，快照和休眠可以让百万级并发在经济上可行。

Ava: So the useful threads are communication-aware layouts, exact kernels for RL, and memory locality on new hardware. The video and enterprise talks show how much more the serving stack now has to handle.

Ava：所以，值得关注的几条主线是考虑通信开销的布局、用于 RL 的精确内核，以及新硬件上的内存局部性。视频专场和企业专场的演讲也说明，如今服务栈需要处理的事情多了很多。

Brian: And AI agents are helping write and tune kernels along the way. That's our Singapore meetup recap. Thanks for listening.

Brian：在这个过程中，AI 智能体也在帮助编写和调优内核。这就是我们对新加坡聚会的回顾。感谢收听。

## 术语

| Term | 释义 |
|---|---|
| prefill | 模型处理输入 token、建立后续生成所需状态的阶段。 |
| pipeline parallelism (PP) | 把模型执行分成多个流水线阶段的并行方式。 |
| TTFT | time-to-first-token，生成首个 token 前的耗时。 |
| collectives | 多个设备共同参与的通信操作。 |
| micro-batch | 流水线调度中一次处理的一小批请求或数据。 |
| SM12x | 文中讨论的 RTX PRO 和 DGX Spark 等 GPU 所属的架构系列。 |
| paged KV cache | 按页管理注意力机制中 K、V 状态的缓存。 |
| AR-Diffusion engine | vLLM-Omni 中用于逐块生成视频、保留交互会话状态的新引擎。 |
| Noisy PP | 允许后续视频块使用前面尚在生成中的 KV 状态的方案。 |
| exact kernels | 让 rollout 与训练端计算结果逐位一致的内核。 |
| locality domain | Vera Rubin 中拥有自身计算单元、L2 和 HBM4 的局部域。 |
| tokens per dollar | 单位成本对应的 token 数；文中的 Vera Rubin 与 GB300 比较是在交互性匹配的条件下进行的。 |
| MicroVMs | 演讲中用于隔离代理执行环境的轻量虚拟机。 |

## 口语表达

| Phrase | 释义 |
|---|---|
| What made a pipeline layout win? | 是什么让流水线布局取得优势？ |
| Let's stay with prefill. | 我们先继续谈预填充。 |
| So is PP2 always the best choice? | 那么 PP2 总是最佳选择吗？ |
| How does it keep a session's state? | 它如何保存一个会话的状态？ |
| That leaves room to overlap chunks. | 这样还留出了让多个数据块重叠执行的空间。 |
| What's different about locality? | 局部性方面有什么不同？ |
| Thanks for listening. | 感谢收听。 |

## 中文内容总结

2026 年 11 月 13 日，Inferact 和 NVIDIA 在新加坡举办 vLLM 技术交流会。Inferact、NVIDIA、阿里云及 vLLM-Omni 贡献者介绍了预填充吞吐、实时视频生成、强化学习训练和新硬件适配的进展。以下性能数字均来自会上展示的特定配置。

### 流水线并行与预填充

代理任务的一轮输入约有 10 万 token，其中约 95% 已缓存；若新增 5000 token 的首 token 延迟目标为 3 秒，预填充的单 token 时间预算约比解码紧 33 倍。在 2 张 GB300 上运行 MiniMax-M3.1-Flash 时，PP2 的最高吞吐量达到 TEP2 + SP 的 1.37 倍。团队按实测耗时平衡流水线阶段、限制每步大小，并用复制引擎传输激活值；后一项在接近饱和时将 p50 首 token 延迟降低 13% 至 20%。固定步长下，0.75 秒等严格延迟目标仍有利于 TEP2 + SP；新的队列感知调度器使 PP2 从约 0.5 秒起占优。

### SM12x 设备适配

RTX PRO 和 DGX Spark 使用的 SM12x 设备只有 PCIe Gen5，没有 NVLink，并行方式因此影响通信成本。FlashInfer 为 SM12x 提供专用内核的功能类别从 1 月的 0/17 增至 10 月的 14/17。一次内核分派修正带来 17.7% 吞吐提升，NVFP4 线性层优先使用 W4A4 带来 23.8% 提升；TP2 × PP2 的预填充吞吐是 TP4 的 1.37 倍。通信感知权重卸载还使 DeepSeek-V4-Pro 能在 8 张 RTX PRO 6000 上启动。会上另报告：8 张 RTX PRO 5000 完成 32K token 预填充需 939 毫秒；一段 5.17 秒视频的生成时间从 213.4 秒降至 4.92 秒。这些数字对应各自的测试配置。

### 交互式视频模型

vLLM-Omni 的新 AR-Diffusion 引擎复用分页 KV 缓存管理器，逐块生成视频，并保留整个交互会话所需的 KV。在 4 张 H200 上，LingBot-World 2.0 实现单会话实时运行。Ulysses 序列并行将一个计算块的耗时从 2397 毫秒降至 725 毫秒；全部可选优化开启后，每个 12 帧视频块的处理速度较 9 月版本提高 2.75 倍，达到 22.5 帧每秒，高于所设的 12 帧实时门槛。团队另预览了 Noisy PP，并发布视频代理 OpenDirector。

### 强化学习中的数值一致性

报告指出，rollout 与训练内核若以不同顺序执行浮点加法，即使处理同一求和也可能产生偏差。在 DeepSeek V4 测试中，常规内核的 KL 偏差持续上升，训练约 100 步内崩溃；逐位一致的内核使 KL 偏差保持为零。团队用代理逐层核对结果，再替换为更快的内核。有了逐位一致的内核，异步强化学习无需裁剪、门控或丢弃样本；REINFORCE Zero 只需对每个 token 重新加权。该算法报告 48.80% 准确率，接近同步训练的 48.91%；每次更新耗时由 49.4 秒降至 20.6 秒。

### Vera Rubin 的内存局部性

Vera Rubin 从首日即可运行现有 Blackwell 内核，但高性能仍需专用内核。其两个芯片分别构成局部性域，拥有各自的 SM、L2 和 HBM4；计算与数据分离会增加跨域流量。vLLM 将解码时的 MoE 专家局部化后，受内存带宽限制的解码内核提升 8% 至 29%。在匹配交互性的 InferenceX 测试中，Vera Rubin NVL72 运行 MiniMax M3.1-Flash 的单位成本 token 数约为 GB300 的 4.3 至 6.5 倍。

### 企业代理执行环境

阿里云的报告将代理并发执行、修改系统状态和持有真实凭证视为执行层的风险与成本问题，提出用 MicroVM 隔离任务，以最小权限限制网络和凭证，保留可回放的审计记录，并通过快照与休眠降低大规模并发成本。这一部分介绍的是架构主张，原文没有给出对应的性能测量。
