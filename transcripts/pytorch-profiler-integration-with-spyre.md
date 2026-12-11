# Profiling Spyre with PyTorch

原文：[PyTorch Profiler Integration with Spyre - PyTorch](https://pytorch.org/blog/pytorch-profiler-integration-with-spyre/)

## 摘要

PyTorch 新增 REGISTER_PRIVATEUSE1_PROFILER，让树外加速器后端把设备事件接入 Kineto，并将硬件专用分析代码留在后端仓库。Spyre 是首个使用这一机制的数据流加速器，可以用与 CUDA 相同的 torch.profiler.profile() 调用进行分析。torch-spyre 通过 AIUPTI 采集设备活动，再用关联 ID 将其连接到发起活动的 CPU 算子，并按设备流展示时间线。文章报告约 1,480 行 IBM 专用代码从 PyTorch 的依赖树移入 torch-spyre；这个数字指代码迁移量。

## 对话

Ava: When inference runs on a new accelerator, knowing where the time goes means seeing CPU work and device work together. Spyre can now do that in PyTorch Profiler.

Ava：在新加速器上运行推理时，要弄清时间花在了哪里，就得同时看到 CPU 和设备上的工作。现在，Spyre 可以在 PyTorch Profiler 中做到这一点。

Brian: Yes. An out-of-tree backend can register a Kineto profiler with REGISTER_PRIVATEUSE1_PROFILER. Spyre is the first data-flow accelerator to use it, so it can use the same torch.profiler.profile() call as CUDA.

Brian：是的。树外后端可以通过 REGISTER_PRIVATEUSE1_PROFILER 注册 Kineto 分析器。Spyre 是首个使用这一机制的数据流加速器，因此它可以像 CUDA 一样使用 torch.profiler.profile() 调用。

Ava: If a model call is slow, a CPU-only view can't show the device kernels. Is that the gap?

Ava：如果一次模型调用很慢，只看 CPU 就看不到设备内核。要补的就是这个缺口吗？

Brian: That's part of it. torch.profiler captures operator activity, with timing, call counts, and input shapes. With accelerator events, it can line up with CPU work and reveal gaps between host work and device execution.

Brian：这是其中一部分。torch.profiler 会捕获算子活动，包括耗时、调用次数和输入形状。加上加速器事件后，它就能将设备活动与 CPU 工作对齐，显示主机工作与设备执行之间的空档。

Ava: The table and timeline serve different jobs. The table ranks expensive ops, while the exported Chrome trace lets me inspect when they ran.

Ava：表格和时间线各有用途。表格按开销对算子排序，导出的 Chrome 跟踪记录则让我查看它们是什么时候运行的。

Brian: There's also a TensorBoard dashboard. Under the hood, torch.profiler is the control plane, and Kineto is the interface to device tracing. libkineto sits between PyTorch and a backend tracing library.

Brian：还有一个 TensorBoard 仪表板。底层是由 torch.profiler 负责控制，Kineto 提供设备跟踪接口。libkineto 位于 PyTorch 和后端跟踪库之间。

Ava: So the device plugin supplies activity records. For NVIDIA, that's CUPTI; for Spyre, it's AIUPTI.

Ava：所以设备插件负责提供活动记录。对 NVIDIA 来说是 CUPTI；对 Spyre 来说是 AIUPTI。

Brian: Previously, a new accelerator needed backend-specific profiling code inside Kineto, or a separate profiler. An in-tree plugin could also mean building a custom Kineto. That tied backend changes to Kineto releases.

Brian：以前，新加速器要么需要在 Kineto 内加入后端专用的分析代码，要么得使用单独的分析器。采用树内插件也可能意味着要构建定制版 Kineto。这使后端变更受制于 Kineto 的发布节奏。

Ava: PrivateUse1 already gave external backends a route into PyTorch. But device registration alone didn't put their events on the profiler timeline. That was the missing piece.

Ava：PrivateUse1 已经为外部后端提供了接入 PyTorch 的途径。但仅注册设备，并不能让设备事件出现在分析器的时间线上。缺的就是这一环。

Brian: The macro provides a supported hook for that. The backend implements Kineto's IActivityProfiler and registers its class with REGISTER_PRIVATEUSE1_PROFILER. The article says the registration can take as little as 7 lines of code.

Brian：这个宏为此提供了受支持的接入点。后端实现 Kineto 的 IActivityProfiler，再用 REGISTER_PRIVATEUSE1_PROFILER 注册其类。文章说，注册代码最少只需 7 行。

Ava: 7 lines sounds tiny. That isn't the whole tracing implementation, right?

Ava：7 行听起来很少。这不是完整的跟踪实现，对吧？

Brian: Right. The backend still has to supply activity types and a profiling session. The macro registers a factory in the PrivateUse1ProfilerRegistry at library load time. If Kineto isn't ready yet, the registry forwards that factory when Kineto initializes; otherwise, it forwards it immediately.

Brian：对。后端仍须提供活动类型和分析会话。这个宏会在库加载时向 PrivateUse1ProfilerRegistry 注册一个工厂。如果 Kineto 尚未就绪，注册表会在 Kineto 初始化时将这个工厂转交给它；否则就立即转交。

Ava: That load-order handling matters for a plugin. How did torch-spyre use the hook?

Ava：这种对加载顺序的处理对插件很重要。torch-spyre 是怎么使用这个接入点的？

Brian: Its AIUActivityProfiler implements IActivityProfiler on libaiupti, Spyre's tracing library. The profiler used to live in a separate kineto-spyre plugin; now it's built into torch-spyre.

Brian：它的 AIUActivityProfiler 基于 Spyre 的跟踪库 libaiupti 实现了 IActivityProfiler。这个分析器以前放在单独的 kineto-spyre 插件中；现在它内置于 torch-spyre。

Ava: Spyre is a PCIe-attached card for inference, and torch-spyre registers it as a PyTorch device and compiler backend. So how do CPU launches show up next to its device work?

Ava：Spyre 是一块通过 PCIe 连接的推理卡，torch-spyre 将它注册为 PyTorch 设备和编译器后端。那么，CPU 上发起的内核启动是怎样与设备上的工作并排显示的？

Brian: torch-spyre adds RECORD_FUNCTION markers on every kernel launch path. When the profiling window opens, AIUPTI traces requested activities, including compute kernels, copies between host and device, synchronization, memory and memset events, and runtime and thread activity.

Brian：torch-spyre 在每条内核启动路径上添加 RECORD_FUNCTION 标记。分析时间窗口打开后，AIUPTI 会跟踪所请求的活动，包括计算内核、主机与设备之间的拷贝、同步、内存和 memset 事件，以及运行时和线程活动。

Ava: So the profiler has launch markers and device records. How does it connect one to the other?

Ava：这样，分析器就有了启动标记和设备记录。它怎么把两者关联起来？

Brian: When the window closes, it flushes the buffers and processes the records in two passes. First, correlation IDs link each device activity to the CPU-side PyTorch op that launched it. Then the profiler converts the records into Kineto trace events.

Brian：时间窗口关闭后，它会刷新缓冲区，再分两轮处理记录。第一轮用关联 ID 将每项设备活动关联到启动它的 CPU 端 PyTorch 算子。然后，分析器将这些记录转换成 Kineto 跟踪事件。

Ava: And it reports the Spyre device and its streams to Kineto, so each stream gets a lane beside the CPU threads. That makes the timing relationship visible in a real run.

Ava：它还会向 Kineto 报告 Spyre 设备及其流，让每条流都在 CPU 线程旁边占据一条轨道。这样，在实际运行中就能看清它们的时间关系。

Brian: Exactly. In the example, the profile includes ProfilerActivity.CPU and ProfilerActivity.PrivateUse1. You can print a sorted operator table and export a Chrome trace to inspect in Perfetto.

Brian：没错。在示例中，分析范围包括 ProfilerActivity.CPU 和 ProfilerActivity.PrivateUse1。你可以打印排序后的算子表，并导出 Chrome 跟踪记录，在 Perfetto 中查看。

Ava: The code movement is concrete too: about 1,480 lines of IBM-specific code moved out of PyTorch's dependency tree into torch-spyre. That's a measure of code moved.

Ava：代码迁移的规模也很具体：约 1,480 行 IBM 专用代码从 PyTorch 的依赖树移到了 torch-spyre。这衡量的是迁移的代码量。

Brian: And Spyre exposes device memcpy, memset, and runtime activities through this integration. An out-of-tree accelerator can now join the PyTorch Profiler timeline while keeping its profiling code in its own backend.

Brian：通过这项集成，Spyre 还提供了设备 memcpy、memset 和运行时活动。现在，树外加速器可以加入 PyTorch Profiler 的时间线，同时将分析代码保留在自己的后端中。

Ava: So for Spyre, one profiling call brings CPU and device activity together, with links from launches to device events and a lane for each stream.

Ava：所以对 Spyre 来说，一次分析调用就能把 CPU 和设备活动放在一起，既能将启动操作关联到设备事件，也能为每条流显示一条轨道。

Brian: That's it. Thanks for listening.

Brian：就是这样。感谢收听。

## 术语

| Term | 释义 |
|---|---|
| PyTorch Profiler | PyTorch 内置的性能分析工具，可查看算子和设备活动 |
| Kineto | PyTorch Profiler 用来接入设备活动的底层组件 |
| out-of-tree backend | 在 PyTorch 主代码库之外维护的设备后端 |
| PrivateUse1 | 供外部设备后端接入 PyTorch 的预留分发键 |
| REGISTER_PRIVATEUSE1_PROFILER | 注册 PrivateUse1 后端的 Kineto 分析器的宏 |
| IActivityProfiler | 后端活动分析器需要实现的 Kineto 接口 |
| AIUPTI | Spyre 的底层跟踪接口 |
| RECORD_FUNCTION | 用于标记主机侧内核启动路径的记录机制 |
| correlation IDs | 将设备活动关联到发起它的 CPU 算子的标识符 |
| ProfilerActivity.PrivateUse1 | 示例中用于采集 PrivateUse1 设备活动的分析选项 |
| memcpy | 内存复制活动 |
| memset | 内存填充活动 |

## 口语表达

| Phrase | 释义 |
|---|---|
| where the time goes | 时间花在了哪里 |
| line up with | 与……在时间线上对应 |
| Under the hood | 在底层实现中 |
| That was the missing piece | 那正是缺失的一环 |
| at library load time | 在库加载时 |
| How does it connect one to the other? | 它如何把两者关联起来？ |
| in a real run | 在实际运行中 |

## 中文内容总结

这篇文章介绍 PyTorch 如何让树外加速器接入内置性能分析器，以及 IBM Spyre 如何使用新接口生成与 CPU 操作对应的设备时间线。文中报告的是集成方式和代码迁移，没有提供模型性能提升数据。

### 原有问题

torch.profiler 可记录 PyTorch 操作、设备内核、调用次数和耗时，并通过汇总表或时间线帮助开发者定位瓶颈。过去，新加速器若要把设备事件接入底层的 Kineto，通常需要把专用插件加入 Kineto 并构建定制版本，或自行提供分析器。前一种方式让硬件代码进入 PyTorch 的依赖链，后一种方式难以把设备事件与 PyTorch 的 CPU 时间线对齐。PrivateUse1 已允许树外后端注册设备及框架功能，但此前缺少相应的性能分析接入点。

### 注册机制

PR #172154 引入 REGISTER_PRIVATEUSE1_PROFILER 宏。后端实现 libkineto::IActivityProfiler 后，可在自己的代码库中注册分析器。库加载时，宏将工厂登记到 PrivateUse1ProfilerRegistry；若 Kineto 尚未初始化，注册信息会暂存至 onKinetoInit()，否则立即转交。这样，加速器专用代码可随后端发布，无须与 Kineto 的发布节奏绑定。

### Spyre 的实现

IBM Spyre 是面向企业推理的 PCIe 加速卡，由 torch-spyre 提供 PyTorch 设备和编译器后端。它将原先独立 kineto-spyre 插件中的分析器移入 torch-spyre。AIUActivityProfiler 通过 libaiupti 读取硬件计数器和运行时控制块时间戳；内核启动路径上的 RECORD_FUNCTION 标记则记录主机端开销。分析窗口打开时，AIUPTI 按请求采集计算内核、主机与设备间拷贝、同步、内存、运行时及线程活动。窗口关闭后，分析器先用关联 ID 将设备活动对应到发起它的 CPU 操作，再将记录转为 Kineto 事件，并为 Spyre 各条流生成独立时间线。

### 结果与适用范围

文章称 Spyre 是首个使用该树外接口的数据流加速器，约 1480 行 IBM 专用代码已从 Kineto 迁至 torch-spyre。开发者可在 torch.profiler.profile() 中同时选择 ProfilerActivity.CPU 和 ProfilerActivity.PrivateUse1，查看耗时汇总并导出供 Perfetto 打开的时间线。文章还称 Spyre 能展示设备拷贝、memset 和运行时活动。文中没有给出性能开销或优化收益的测量值；其他后端仍需自行实现设备事件采集和关联。
