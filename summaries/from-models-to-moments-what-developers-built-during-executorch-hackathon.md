# ExecuTorch 黑客松上的端侧 AI 应用

依据：原文

来源：https://pytorch.org/blog/from-models-to-moments-what-developers-built-during-executorch-hackathon/

10月17日至18日，开发者在旧金山 Founder’s Inc. 举行的48小时 ExecuTorch 黑客松中，围绕本地运行的 AI 制作了临床活动能力测量工具、电话诈骗检测器和离线智能家居控制器。活动延续了6月的移动端黑客松，并扩展到 Compute、Mobile + XR 和 IoT 三个赛道，共有199人报名。

### 技术路径

ExecuTorch 用于将 PyTorch 模型部署到不同设备。参赛团队通过 Qualcomm QNN 后端，在 Snapdragon 计算设备、手机及嵌入式设备上使用 Qualcomm Hexagon NPU 加速推理。主办方希望借此探索响应更快、敏感数据留在设备上、在网络受限时仍可使用的应用。

### 获奖项目

Compute 赛道的 MotionVitals AI 使用摄像头和 Snapdragon 设备，在 Hexagon NPU 上运行姿态与动作阶段模型，再由规则引擎计算重复次数、动作耗时和动作质量标记。项目初步聚焦于与 GLP-1 用药相关的肌肉流失识别；视频不存储，也不传输。Mobile + XR 赛道的 Second-Ear 在搭载 Snapdragon 8 Elite 的 Samsung Galaxy S25 上分析实时通话音频和转写文本，每秒给出一次诈骗风险评分，无需云端处理或文本生成。它可警告用户、结束高风险通话，或要求用户在敏感操作前授权。IoT 赛道的 Venturo Home Mobility 在 Arduino VENTUNO Q 上结合 NPU 手势识别与设备端 Whisper 语音识别，让使用开关或遥控器有困难的人通过手势和“Hey Ardy”语音指令控制灯光、温度与电视；浏览器面板显示家居状态，AI 功能无需联网。

### 报告结果与边界

Second-Ear 团队报告 AUROC 为0.995、误报率为1.8%，决策延迟约215至423毫秒。文章未说明这些数字对应的测试数据、样本规模或真实使用条件，因此不能据此判断部署后的检测表现。其他获奖项目也未提供量化效果或临床验证结果。

### 活动展示与意义

活动还展示了一只在基于 Qualcomm QCS8275 平台的 Arduino VENTUNO Q 上运行 ExecuTorch 的机器狗，它带领参与者做伸展和俯卧撑。获奖作品展示了端侧推理在通话安全、活动能力测量和无网络家居控制中的用法；文章所述主要是黑客松项目及团队报告的结果。
