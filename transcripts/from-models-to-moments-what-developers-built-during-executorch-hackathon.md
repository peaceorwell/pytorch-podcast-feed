# On-Device AI at the ExecuTorch Hackathon

原文：[From Models to Moments: What Developers Built During ExecuTorch Hackathon - PyTorch](https://pytorch.org/blog/from-models-to-moments-what-developers-built-during-executorch-hackathon/)

## 摘要

10月17–18日的 ExecuTorch Hackathon 设有 Compute、Mobile + XR 和 IoT 三个赛道，共有 199 份报名。Compute 赛道冠军 MotionVitals AI 在设备端处理姿态和动作阶段，生成重复次数、计时和动作质量标记；视频不存储也不传输。Mobile + XR 赛道冠军 Second-Ear 每秒为实时通话生成一次诈骗风险分数；团队报告的 AUROC 为 0.995、误报率为 1.8%，决策延迟约为 215–423 ms。IoT 赛道冠军 Venturo Home Mobility 用语音和手势离线控制家居；现场还有一只带领参与者做伸展和俯卧撑的机器人狗。

## 对话

Ava: A scam warning during a live call, with the conversation kept on the phone, is a real test of on-device AI. That was one of the winning ideas at the ExecuTorch Hackathon.

Ava：在实时通话中发出诈骗警告，同时让通话内容始终留在手机本地，是对端侧 AI 的一次真正考验。这是 ExecuTorch Hackathon 的获奖创意之一。

Brian: The 48-hour event took place October 17–18 at Founder’s Inc. in San Francisco. Teams built across Compute, Mobile + XR, and IoT, aiming for AI that runs efficiently, privately, and locally on real devices.

Brian：这场为期 48 小时的活动于 10 月 17–18 日在旧金山的 Founder’s Inc. 举行。团队围绕 Compute、Mobile + XR 和 IoT 三个方向开发作品，目标是让 AI 在真实设备上高效、私密地本地运行。

Ava: June’s hackathon featured real-time AI apps on Snapdragon-powered mobile devices. This time, the challenge expanded to more form factors.

Ava：6 月的黑客松展示了在搭载 Snapdragon 的移动设备上运行的实时 AI 应用。这一次，挑战扩展到了更多设备形态。

Brian: There were 199 registrations: 86 for Compute, 38 for Mobile + XR, and 75 for IoT. Meta’s ExecuTorch team, Qualcomm, and the PyTorch Foundation supported the event. ExecuTorch lets developers optimize and deploy PyTorch models across compute platforms, phones, XR headsets, and embedded systems. With Qualcomm’s QNN backend, teams could deploy models across Snapdragon platforms and use acceleration such as the Qualcomm Hexagon NPU.

Brian：共有 199 人报名：Compute 方向 86 人，Mobile + XR 方向 38 人，IoT 方向 75 人。Meta 的 ExecuTorch 团队、Qualcomm 和 PyTorch Foundation 为活动提供了支持。ExecuTorch 让开发者能够优化 PyTorch 模型，并将其部署到计算平台、手机、XR 头显和嵌入式系统上。借助 Qualcomm 的 QNN 后端，各团队可以将模型部署到多种 Snapdragon 平台，并利用 Qualcomm Hexagon NPU 等硬件进行加速。

Ava: The Compute winner, MotionVitals AI, is an on-device clinical mobility measurement tool. Using a camera and Snapdragon device, it runs pose and movement-phase models through ExecuTorch on the Qualcomm Hexagon NPU.

Ava：Compute 方向的获奖作品 MotionVitals AI 是一款在设备本地运行的临床活动能力测量工具。它使用摄像头和 Snapdragon 设备，通过 ExecuTorch 在 Qualcomm Hexagon NPU 上运行姿态模型和运动阶段模型。

Brian: A rules engine converts the model results into repetitions, timings, and movement-quality flags. The tool initially focuses on detecting muscle loss associated with GLP-1 medications. All processing stays on-device; no video is stored or transmitted.

Brian：规则引擎将模型结果转换为动作重复次数、用时和动作质量标记。这款工具最初聚焦于检测与 GLP-1 类药物相关的肌肉流失。所有处理都在设备本地完成；视频既不会被存储，也不会被传输。

Ava: The Mobile + XR winner, Second-Ear, handles another sensitive input: live calls. On a Samsung Galaxy S25 with Snapdragon 8 Elite, it analyzes call audio and transcripts using ExecuTorch and the Qualcomm Hexagon NPU.

Ava：Mobile + XR 方向的获奖作品 Second-Ear 处理的是另一类敏感输入：实时通话。它在搭载 Snapdragon 8 Elite 的 Samsung Galaxy S25 上，利用 ExecuTorch 和 Qualcomm Hexagon NPU 分析通话音频及文字转录内容。

Brian: It produces a scam-risk score every second, without cloud processing or text generation. It can warn users, end high-risk calls, or require authorization before sensitive actions. The team reported a 0.995 AUROC, a 1.8% false-positive rate, and approximately 215–423 ms of decision latency.

Brian：它每秒生成一次诈骗风险评分，无需云端处理，也不生成文本。它可以提醒用户、结束高风险通话，或要求用户在执行敏感操作前进行授权。团队报告的 AUROC 为 0.995，误报率为 1.8%，决策延迟约为 215–423 ms。

Ava: The IoT winner, Venturo Home Mobility, brings local AI into home controls. People can use voice commands and hand gestures for lighting, temperature, and television. That makes everyday controls more accessible to people who struggle with switches or remotes.

Ava：IoT 方向的获奖作品 Venturo Home Mobility 将本地 AI 引入家庭控制。人们可以通过语音指令和手势控制照明、温度和电视。这让难以使用开关或遥控器的人更容易操作日常家居设备。

Brian: It runs on the Arduino VENTUNO Q. ExecuTorch powers hand tracking and gesture recognition on the Qualcomm Hexagon NPU, while on-device Whisper speech recognition handles “Hey Ardy” commands. A browser dashboard shows the home’s live status, but the AI needs no cloud connection or internet access.

Brian：它运行在 Arduino VENTUNO Q 上。ExecuTorch 借助 Qualcomm Hexagon NPU 实现手部追踪和手势识别，设备本地运行的 Whisper 语音识别则处理“Hey Ardy”指令。浏览器仪表板会显示家中的实时状态，但 AI 无需连接云端，也无需接入互联网。

Ava: There was also a robot dog running ExecuTorch on the Arduino VENTUNO Q, built with the Qualcomm QCS8275 platform. At its public debut, it led participants through stretches and pushups.

Ava：现场还有一只在 Arduino VENTUNO Q 上运行 ExecuTorch 的机器狗，采用 Qualcomm QCS8275 平台打造。在公开首秀中，它带领参与者做伸展运动和俯卧撑。

Brian: The three winners used local processing for mobility measurement, live scam detection, and home control. Together, they show the PyTorch and ExecuTorch workflow across different device categories. Thanks for listening.

Brian：这三个获奖作品分别利用本地处理实现活动能力测量、实时诈骗检测和家居控制。它们共同展示了 PyTorch 和 ExecuTorch 的工作流程如何应用于不同类别的设备。感谢收听。

## 术语

| Term | 释义 |
|---|---|
| ExecuTorch | 用于优化并在不同设备上部署 PyTorch 模型的框架 |
| QNN backend | 帮助团队将模型部署到 Snapdragon 平台的 Qualcomm 后端 |
| Qualcomm Hexagon NPU | 文中多个项目使用的专用加速硬件 |
| on-device AI | 在设备本地运行的人工智能 |
| pose model | MotionVitals AI 使用的姿态模型 |
| movement-phase model | MotionVitals AI 使用的动作阶段模型 |
| rules engine | 在 MotionVitals AI 中将模型结果转为重复次数、计时和动作质量标记的规则引擎 |
| scam-risk score | Second-Ear 每秒为实时通话生成一次的诈骗风险分数 |
| AUROC | 分类性能指标；Second-Ear 团队报告的数值为 0.995 |
| false-positive rate | 误报率；Second-Ear 团队报告为 1.8% |
| decision latency | 决策延迟；Second-Ear 团队报告约为 215–423 ms |
| Whisper | Venturo Home Mobility 用于设备端语音识别的模型 |

## 口语表达

| Phrase | 释义 |
|---|---|
| All processing stays on-device; | 所有处理都留在设备端； |
| without cloud processing or text generation | 无需云端处理或文本生成 |
| The team reported | 该团队报告称 |
| Thanks for listening. | 感谢收听。 |

## 中文内容总结

10月17日至18日，开发者在旧金山 Founder’s Inc. 举行的48小时 ExecuTorch 黑客松中，围绕本地运行的 AI 制作了临床活动能力测量工具、电话诈骗检测器和离线智能家居控制器。活动延续了6月的移动端黑客松，并扩展到 Compute、Mobile + XR 和 IoT 三个赛道，共有199人报名。

### 技术路径

ExecuTorch 用于将 PyTorch 模型部署到不同设备。参赛团队通过 Qualcomm QNN 后端，在 Snapdragon 计算设备、手机及嵌入式设备上使用 Qualcomm Hexagon NPU 加速推理。主办方希望借此探索响应更快、敏感数据留在设备上、在网络受限时仍可使用的应用。

### 获奖项目

Compute 赛道的 MotionVitals AI 使用摄像头和 Snapdragon 设备，在 Hexagon NPU 上运行姿态与动作阶段模型，再由规则引擎计算重复次数、动作耗时和动作质量标记。项目初步聚焦于与 GLP-1 用药相关的肌肉流失识别；视频不存储，也不传输。Mobile + XR 赛道的 Second-Ear 在搭载 Snapdragon 8 Elite 的 Samsung Galaxy S25 上分析实时通话音频和转写文本，每秒给出一次诈骗风险评分，无需云端处理或文本生成。它可警告用户、结束高风险通话，或要求用户在敏感操作前授权。IoT 赛道的 Venturo Home Mobility 在 Arduino VENTUNO Q 上结合 NPU 手势识别与设备端 Whisper 语音识别，让使用开关或遥控器有困难的人通过手势和“Hey Ardy”语音指令控制灯光、温度与电视；浏览器面板显示家居状态，AI 功能无需联网。

### 报告结果与边界

Second-Ear 团队报告 AUROC 为0.995、误报率为1.8%，决策延迟约215至423毫秒。文章未说明这些数字对应的测试数据、样本规模或真实使用条件，因此不能据此判断部署后的检测表现。其他获奖项目也未提供量化效果或临床验证结果。

### 活动展示与意义

活动还展示了一只在基于 Qualcomm QCS8275 平台的 Arduino VENTUNO Q 上运行 ExecuTorch 的机器狗，它带领参与者做伸展和俯卧撑。获奖作品展示了端侧推理在通话安全、活动能力测量和无网络家居控制中的用法；文章所述主要是黑客松项目及团队报告的结果。
