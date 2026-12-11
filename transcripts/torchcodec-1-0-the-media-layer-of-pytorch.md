# TorchCodec 1.0: From Media Files to Model Tensors

原文：[TorchCodec 1.0: The Media Layer of PyTorch - PyTorch](https://pytorch.org/blog/torchcodec-1-0-the-media-layer-of-pytorch/)

## 摘要

TorchCodec 1.0 正式确立了此前已稳定的 API，为 PyTorch 提供视频、音频和图像的解码与编码能力。高层接口负责将媒体转为张量，也支持逐步加入模型生成的帧和音频样本进行编码。新的低层 API 将解复用、解码和转换分开，使开发者能够并行处理各阶段或直接使用原始 YUV 数据。文章中的编码代理从头构建视频解码管线并逐步优化吞吐量；使用低层 API 后，其吞吐量为简单基线的 1.4–1.9 倍，最多达到同样调优的 VideoDecoder 的 1.36 倍，最佳配置因环境而异。

## 对话

Ava: For a multimodal model, getting video, audio, and images into tensors is part of the input pipeline. TorchCodec 1.0 makes PyTorch's media layer official, and it can encode tensor outputs back into media too.

Ava：对多模态模型来说，将视频、音频和图像转换成张量是输入流程的一部分。TorchCodec 1.0 让 PyTorch 的媒体处理层成为官方组件，也能把输出张量编码回媒体文件。

Brian: Its APIs had already been stable, and TorchCodec has been used in production for over two years. Hugging Face libraries use it for audio and video; vLLM uses it for video, audio, and images sent to multimodal models.

Brian：它的 API 此前已经稳定，TorchCodec 也已在生产环境中使用了两年多。Hugging Face 的库用它处理音频和视频；vLLM 用它处理发送给多模态模型的视频、音频和图像。

Ava: Think of training videos in cloud storage. VideoDecoder accepts a file-like object, so the pipeline can fetch only the parts it needs. It can retrieve frames by index or timestamp, and samplers can select random or regular clips.

Ava：以存储在云端的训练视频为例。VideoDecoder 接受类文件对象，因此处理流程只需获取所需的部分。它可以按帧索引或时间戳提取画面，采样器则可以选择随机片段或按固定间隔选取片段。

Brian: When VideoDecoder decodes on an NVIDIA GPU, it uses NVDEC. That's dedicated hardware separate from the CUDA cores, so decoding can run alongside the model's GPU work.

Brian：VideoDecoder 在 NVIDIA GPU 上解码时会使用 NVDEC。它是独立于 CUDA 核心的专用硬件，因此解码可以与模型的 GPU 计算同时进行。

Ava: That covers the video path. What if an audio track needs resampling before it reaches the model?

Ava：视频这条路径说清楚了。如果音轨在送入模型前需要重采样呢？

Brian: AudioDecoder handles formats supported by FFmpeg, including audio tracks in video files. It can resample and change the channel count during decoding. There's also a dedicated, faster WavDecoder for WAV files.

Brian：AudioDecoder 能处理 FFmpeg 支持的格式，包括视频文件中的音轨。它可以在解码时重采样并更改声道数。此外，针对 WAV 文件还有专用且速度更快的 WavDecoder。

Ava: For images, get_image_metadata returns the format and dimensions without a full decode. A loader can use that information to filter or route images first.

Ava：对于图像，get_image_metadata 无需完整解码就能返回格式和尺寸。加载器可以先利用这些信息筛选图像或决定图像的处理路径。

Brian: JPEG decoding can run on GPU with nvJPEG. On data-center GPUs such as A100 and H100, it can use dedicated JPEG decoding hardware. For output, Encoder can add video frames and audio samples incrementally to encoded media, while JpegEncoder and PngEncoder handle images.

Brian：JPEG 解码可以通过 nvJPEG 在 GPU 上运行。在 A100 和 H100 等数据中心 GPU 上，它可以使用专用的 JPEG 解码硬件。输出方面，Encoder 可以逐步添加视频帧和音频采样来生成编码后的媒体文件，而 JpegEncoder 和 PngEncoder 负责处理图像。

Ava: For deployment, pip install torchcodec works on Linux on x86 and aarch64, macOS, and Windows. The Linux wheels include CUDA support, and TorchCodec supports system FFmpeg major versions 4 through 9. What changes when I need more control than VideoDecoder gives me?

Ava：部署时，在 x86 和 aarch64 架构的 Linux、macOS 以及 Windows 上都可以通过 pip install torchcodec 安装。Linux 的 wheel 包包含 CUDA 支持，TorchCodec 支持系统安装的 FFmpeg 主版本 4 到 9。如果我需要比 VideoDecoder 提供的更精细的控制，该怎么办？

Brian: The low-level APIs expose three stages. Demuxer reads compressed packets from a container. VideoPacketDecoder decompresses them into raw frames, often in YUV. ColorConverter turns those frames into RGB tensors. The high-level VideoDecoder runs those stages in sequence on the calling thread.

Brian：底层 API 暴露了三个阶段。Demuxer 从容器中读取压缩数据包；VideoPacketDecoder 将它们解压成原始帧，通常是 YUV 格式；ColorConverter 将这些帧转换为 RGB 张量。高层的 VideoDecoder 会在调用线程中依次执行这些阶段。

Ava: With separate objects, I can put those stages on separate threads. Each stage releases the GIL, so the threads can actually run in parallel.

Ava：使用独立的对象，我就能把这些阶段放到不同的线程上。每个阶段都会释放 GIL，因此这些线程确实可以并行运行。

Brian: On CPU, overlapping decoding with color conversion is often noticeably faster than running them in sequence. On CUDA, separating demuxing may help more, since color conversion is comparatively cheap.

Brian：在 CPU 上，让解码与颜色转换重叠执行，通常比依次执行快得明显。在 CUDA 上，由于颜色转换相对开销较小，单独处理解复用可能更有帮助。

Ava: I could also stop before RGB and access raw YUV planes without conversion or copying. For 10-bit HDR, they come out as uint16 with every bit intact. That leaves room to fuse color conversion with resizing.

Ava：我也可以在转换成 RGB 之前停下，直接访问原始 YUV 平面，无需转换或复制。对于 10 位 HDR，它们会以 uint16 形式输出，所有位都完整保留。这样还能把颜色转换与调整尺寸融合起来。

Brian: One Demuxer can follow video and audio streams in a single pass. VideoPacketDecoder can also decode without a Demuxer if you supply codec parameters and packets yourself. Demuxer can read live streams too.

Brian：一个 Demuxer 就能在一次遍历中处理视频流和音频流。如果自行提供编解码器参数和数据包，VideoPacketDecoder 也可以不经过 Demuxer 直接解码。Demuxer 还能读取直播流。

Ava: Those choices depend on the workload. The authors had a coding agent build a video decoding pipeline from scratch and hill-climb its throughput.

Ava：这些选择取决于工作负载。作者让一个编程智能体从零构建视频解码流程，并通过爬山式调优提高其吞吐量。

Brian: With the low-level APIs, that pipeline's throughput was 1.4-1.9x that of a simple baseline and up to 1.36x that of an equally tuned VideoDecoder. The authors say the best knobs differ by setup.

Brian：使用底层 API 后，该流程的吞吐量达到了简单基线的 1.4–1.9 倍，最高达到经过同等调优的 VideoDecoder 的 1.36 倍。作者表示，最佳调优参数因环境配置而异。

Ava: So the high-level decoders give us a direct path to tensors. The low-level stages offer control over parallel work and raw data when a workload needs it.

Ava：这么说，高层解码器提供了一条直接获得张量的路径。而在工作负载需要时，底层阶段让我们能够控制并行执行并访问原始数据。

Brian: And TorchCodec covers encoding as well as decoding. Thanks for listening.

Brian：而且 TorchCodec 除了解码，也支持编码。感谢收听。

## 术语

| Term | 释义 |
|---|---|
| TorchCodec | PyTorch 的媒体解码与编码库 |
| VideoDecoder | 按帧索引或时间戳读取视频的高层解码接口 |
| Demuxer | 从媒体容器中读取压缩数据包的组件 |
| VideoPacketDecoder | 将视频数据包解码为原始帧的低层组件 |
| ColorConverter | 将原始视频帧转换为 RGB 张量的组件 |
| YUV | 视频解码后常见的颜色表示 |
| NVDEC | NVIDIA GPU 上独立于 CUDA 核心的视频解码硬件 |
| GIL | Python 全局解释器锁；文中各低层阶段会释放它 |
| hill-climb | 逐步调整配置以提高吞吐量 |

## 口语表达

| Phrase | 释义 |
|---|---|
| run alongside the model's GPU work | 与模型的 GPU 工作同时运行 |
| without a full decode | 无需完整解码 |
| in a single pass | 只遍历一次 |
| Those choices depend on the workload. | 这些选择取决于具体工作负载。 |
| the best knobs differ by setup | 最佳调优选项因运行环境而异 |

## 中文内容总结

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
