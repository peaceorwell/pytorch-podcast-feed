# TorchCodec 1.0：PyTorch 的媒体处理层

依据：原文

来源：https://pytorch.org/blog/torchcodec-1-0-the-media-layer-of-pytorch/

TorchCodec 1.0 将稳定使用已久的接口正式定版。它为多模态模型的训练和推理提供统一的媒体处理能力，把视频、音频和图像解码为 PyTorch 张量，也能将模型生成的张量编码为媒体文件。项目最初只处理视频，现已承担 PyTorch 的媒体编解码工作。

### 用途与现有能力

作者称，TorchCodec 已在生产环境使用超过两年。Hugging Face 的 datasets、transformers 和 LeRobot 用它解码音视频，vLLM 用它处理多模态输入中的视频、音频和图像，SGLang 将它作为首选音视频解码器。VideoDecoder 可从文件、字节或类文件对象读取视频，按帧索引或时间戳取帧，并支持片段采样、HDR 高位深输出及 NVIDIA GPU 上的 NVDEC 硬件解码。AudioDecoder 支持 FFmpeg 可处理的音频格式，并可在解码时重采样或调整声道数；WavDecoder 专门加速 WAV 解码。

### 图像、编码与兼容性

decode_image 可识别并解码 JPEG、PNG、WebP、GIF、AVIF 和 HEIC；JPEG 还可用 nvJPEG 在 GPU 上解码，A100、H100 等数据中心 GPU 可使用专用硬件解码器。get_image_metadata 无需完整解码即可读取格式和尺寸等信息。Encoder 可逐步接收视频帧和音频样本，将两者写入 MP4 等容器；JPEG、PNG 也有专用编码器，视频和 JPEG 编码支持 GPU。TorchCodec 支持 Linux、macOS 和 Windows，使用系统中的 FFmpeg 4 至 9，并承诺同一 TorchCodec 版本可兼容未来的 PyTorch 版本。

### 底层接口的工作方式

1.0 的主要新增能力是可分别控制解复用、解码和转换三个阶段。Demuxer 从容器读取压缩数据包，VideoPacketDecoder 或 AudioPacketDecoder 将其解码为原始帧或样本，ColorConverter 或 AudioConverter 再生成模型可用的数据。高级解码器默认在调用线程中依次完成这些步骤；底层接口则允许各阶段在独立线程或进程中运行。各阶段会释放 Python 全局解释器锁，因此线程可以真正并行。

### 可控制的数据与场景

底层接口可直接取得未经复制或颜色转换的 YUV 数据，包括以 uint16 保留有效位的 10 位 HDR 帧，供自定义颜色转换、与缩放融合或直接用于模型训练。它也能访问转换前的原始音频样本。单个 Demuxer 可一次读取音视频等多个流，也可处理管道和直播流；数据包解码器还可处理预先存储、经网络接收或由自定义容器读取的数据包。扫描关键帧位置有助于只抽取少量训练帧。

### 性能结果与使用边界

文章报告，在其视频解码实验中，编程智能体从零编写底层流水线并逐步调节吞吐量，最终比简单基线快 1.4 至 1.9 倍，比经过同样调优的 VideoDecoder 最多快 1.36 倍。这是特定实验中的测量结果，所给正文未列出硬件和工作负载细节，不能据此推定其他环境的收益。实际选择线程安排、解码设备和转换方式时，需要按自身工作负载测量；多数场景仍可先使用高级解码器。
