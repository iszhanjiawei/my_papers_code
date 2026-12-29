# VoxDub + SpeakerVid GRPO

本实验从 VoxDub 150k EMA 开始。每步取 8 个跨说话人配对，每对用 4 个独立噪声生成候选。原数据和 SpeakerVid 各取 2 条短参考和 2 条常规参考。用固定种子 666 生成 1,000 步，保留原对照实验每步第 1、2、5、6 个配对。四项奖励权重均为 1，使用原有批次标准化和带正负号的 AWM 目标，关闭额外 CTC 奖励。ASR 采用原有 Whisper 评测口径。

## 数据和边界

共同清单在 `/zjw524/datasets/speakervid_grpo_v1/manifests`。两组使用相同顺序的 4,000 个 SpeakerVid 配对。配对和输入摘要见 `pairs.verified.json`。每个项目另将实际使用的 8,000 个配对按训练顺序保存为 `mixed_train.jsonl`。重新启动会校验清单和源码摘要。

- 目标取自保留了原始音视频的 SpeakerVid-5M 候选。仅使用单人脸验收通过、口型帧数与音频采样点完全对应的 5–9 秒片段，原音频已有 ASR 检查的 WER 上限为 20%。使用小写文本。视频条件仅取无声口型特征，GT 音频用于奖励。
- 参考使用原片中的完整录音或 CTC 词间低能量区间切出的连续 PCM。裁后用 Whisper large-v3、beam 5 复核，核对原片采样点。短参考 1.60–2.00 秒，占比至多 25%。常规参考 2.01–3.00 秒，占比至多 30%。总时长至多 12 秒，在采样点、25 Hz 和 40 Hz 三个尺度校验。没有人工补帧、补静音。首尾均达到 100 ms 是参考选择偏好，训练集并非全部满足该阈值。
- 排除三套正式 v4 的目标和参考视频。对同一条保留集录音的 CAM++ 和 WavLM 余弦都达到 0.50 时，整条来源视频排除。声纹筛查不能证明所有说话人身份互斥。每对要求不同视频、不同频道，两项余弦都不超过 0.15。
- 最终使用 484 个目标视频、102 个目标频道，1,155 条不同参考。每个目标使用 8 或 9 次，每次换一个参考视频。旧 CrossDub-Bench v2 有 299 个视频与新增训练素材重叠。该旧版不适合用于这轮的独立评测。

## 复现

已有经过校验的冻结清单和本实验的原数据缓存时，直接从本项目目录运行 `bash scripts/sv_session.sh`。训练、TensorBoard 和等待评测的脚本各自使用独立 session。默认物理 GPU 0、1，TensorBoard 端口 6036。训练日志为 `logs/sv_train.log`，评测总日志为 `logs/sv_after.log`。本轮输出在 `runs/grpo_awm/voxdub_150k_cross_dual_v4_equal/`，其中 `events/` 为 TensorBoard logdir，`checkpoints/` 存放权重。

每 250 步验证一次，共 168 条原域验证配对。按短参考和常规参考的验证收益选出一个 EMA。没有同时提升时保留基线，额外候选只作探索性报告。完成第 1,000 步和验证选择后，脚本自动执行 CrossDub-Bench v4 自然留白扩展版和 VoxDub v4 的 Setting 2 评测。测试分数不参与训练和选权重。

### 重建新增数据

以下是从本机现有原始媒体、词级对齐、质检记录和本地模型重新生成时的依赖顺序。已经冻结的实验请直接使用原清单。不同版本需隔离数据目录。先在本项目中加载 `source scripts/dual_v4_env.sh`，使用环境的 `python -Bu` 运行。

1. `scripts/sv_splits.py` 生成源视频排除表。
2. `scripts/sv_targets.py` 校验目标并提取视觉特征，`scripts/sv_holdout.py` 仅计算对照筛重向量。
3. `scripts/sv_references.py verify --rank 0` 和 `scripts/sv_references.py verify --rank 1` 分片核验候选。
4. 两个分片完成后，分别运行 `scripts/sv_references.py extract --kind svae`、`--kind camp` 和 `--kind wavlm`。然后运行 `scripts/sv_references.py publish`。
5. `scripts/sv_pairs.py` 生成清单，若新清单和已冻结版本有差异则停止。各阶段完整记录保存在 `/zjw524/datasets/speakervid_grpo_v1/logs/`。
