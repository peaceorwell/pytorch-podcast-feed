# TorchTLX：将架构专用内核接入 TorchInductor

依据：原文

来源：https://pytorch.org/blog/torchtlx/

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
