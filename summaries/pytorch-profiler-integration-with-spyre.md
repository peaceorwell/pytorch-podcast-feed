# PyTorch Profiler 接入 IBM Spyre

依据：原文

来源：https://pytorch.org/blog/pytorch-profiler-integration-with-spyre/

这篇文章介绍 PyTorch 如何让树外加速器接入内置性能分析器，以及 IBM Spyre 如何使用新接口生成与 CPU 操作对应的设备时间线。文中报告的是集成方式和代码迁移，没有提供模型性能提升数据。

### 原有问题

torch.profiler 可记录 PyTorch 操作、设备内核、调用次数和耗时，并通过汇总表或时间线帮助开发者定位瓶颈。过去，新加速器若要把设备事件接入底层的 Kineto，通常需要把专用插件加入 Kineto 并构建定制版本，或自行提供分析器。前一种方式让硬件代码进入 PyTorch 的依赖链，后一种方式难以把设备事件与 PyTorch 的 CPU 时间线对齐。PrivateUse1 已允许树外后端注册设备及框架功能，但此前缺少相应的性能分析接入点。

### 注册机制

PR #172154 引入 REGISTER_PRIVATEUSE1_PROFILER 宏。后端实现 libkineto::IActivityProfiler 后，可在自己的代码库中注册分析器。库加载时，宏将工厂登记到 PrivateUse1ProfilerRegistry；若 Kineto 尚未初始化，注册信息会暂存至 onKinetoInit()，否则立即转交。这样，加速器专用代码可随后端发布，无须与 Kineto 的发布节奏绑定。

### Spyre 的实现

IBM Spyre 是面向企业推理的 PCIe 加速卡，由 torch-spyre 提供 PyTorch 设备和编译器后端。它将原先独立 kineto-spyre 插件中的分析器移入 torch-spyre。AIUActivityProfiler 通过 libaiupti 读取硬件计数器和运行时控制块时间戳；内核启动路径上的 RECORD_FUNCTION 标记则记录主机端开销。分析窗口打开时，AIUPTI 按请求采集计算内核、主机与设备间拷贝、同步、内存、运行时及线程活动。窗口关闭后，分析器先用关联 ID 将设备活动对应到发起它的 CPU 操作，再将记录转为 Kineto 事件，并为 Spyre 各条流生成独立时间线。

### 结果与适用范围

文章称 Spyre 是首个使用该树外接口的数据流加速器，约 1480 行 IBM 专用代码已从 Kineto 迁至 torch-spyre。开发者可在 torch.profiler.profile() 中同时选择 ProfilerActivity.CPU 和 ProfilerActivity.PrivateUse1，查看耗时汇总并导出供 Perfetto 打开的时间线。文章还称 Spyre 能展示设备拷贝、memset 和运行时活动。文中没有给出性能开销或优化收益的测量值；其他后端仍需自行实现设备事件采集和关联。
