# TorchTitan 加速 Muse Spark Open 预训练

依据：原文

来源：https://pytorch.org/blog/meta-and-nvidia-accelerate-a-muse-spark-open-pretraining-workload-4x-on-vera-rubin-nvl72-with-torchtitan/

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
