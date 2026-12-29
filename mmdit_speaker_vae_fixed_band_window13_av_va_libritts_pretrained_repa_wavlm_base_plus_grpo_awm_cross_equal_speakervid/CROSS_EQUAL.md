# CelebV-Dub 150k EMA 跨说话人 GRPO-AWM

本目录是 CelebV-Dub 原 GRPO 项目的独立副本。新实验请用 `scripts/run_cross_equal.sh`。历史的 `run_formal_awm.sh cross` 仍使用原同视频跨句方案和 2 倍文本奖励，便于对照。新运行位于 `runs/grpo_awm/celebvdub_150k_cross_equal`。模型为 12 层多模态、6 层单音频的 MMDiT，初始化取自本项目原 CelebV-Dub 150k EMA。权重摘要以 `39a15525e4b4` 开头。

## 数据和目标

只使用 CelebV-Dub 原训练清单中的完整句子。按视频 ID 做训练、验证划分，排除两个正式评测集的目标及参考视频。测试清单在配对时只用于排除来源。训练和验证的目标及参考共覆盖 6,433 和 304 个视频，两组交集为零。两个说话人的 CAM++ 和 WavLM 余弦相似度都必须 ≤0.15，并要求视频不同。声纹阈值用于筛选，身份未逐人核实。

| 参数 | 短参考 | 常规参考 |
|---|---:|---:|
| 训练配对 | 4,000 | 4,000 |
| 验证配对 | 128 | 128 |
| 每次更新配对 | 4 | 4 |
| 参考时长范围 | 1.60～2.00 秒 | 2.01～3.00 秒 |
| 最大参考时长占比 | 25% | 30% |
| 训练目标分档，5～6、6～7、7～8、8～9 秒 | 2000、1100、600、300 | 1500、850、850、800 |

8,000 个训练目标和 8,000 个参考录音各自只用一次。音频、25 Hz 视频、40 Hz 潜变量和按视频时长计算的推理序列均检查 12 秒总上限。原片不足 100 ms 留白时不人为补静音或复制帧。按每 10 ms 的能量低于第 75 百分位 18 dB 估计留白，同等来源多样性下优先两端留白较多的录音。13,865 条候选训练目标中只有 8 条首尾均达 100 ms，均纳入本轮。参考时长配比对齐了上一轮实验，边界分布与 CrossDub v4 仍有差异。

每组同条件 4 个噪声，每步共 32 个候选，参数更新 1 次。1−WER、AVSync、SPKSIM、EMOSIM 四个系数均为 1。按批次标准差缩放，融合后组内标准化，不使用 CTC 同分奖励。学习率 1e−6，速度正则系数 0.1，EMA 0.95，MC 2，NFE 32，训练种子 666。每 25 步保留滚动恢复点，每 250 步保存和验证一次，另在第 1 步保存。第 250 步同时验证冻结的原始 EMA 作为对照。

开发集按两种参考分别计算四项相对基线的有向变化，使用基线逐句标准差缩放。WER 按词数汇总，标准差基于逐句对语料错误率的影响。优先考虑两组综合分均有改善的候选，再看是否有指标退化、较弱组提升、平均提升和步数。无双组改善时仍推荐基线，同时报告最佳探索性 RL 权重。正式测试使用同一个验证选出的 RL 权重，测试指标不回传到训练或选模。

## 运行和恢复

现有缓存已经准备并检查完毕。仅在全新副本需要重建数据时运行以下命令。需要原始数据、预训练资源和工作区中的评测集。

```bash
source scripts/cross_equal_env.sh
CUDA_VISIBLE_DEVICES=2 python -Bu scripts/celeb_vectors.py 0
CUDA_VISIBLE_DEVICES=3 python -Bu scripts/celeb_vectors.py 1
python -Bu scripts/prepare_cross_equal.py
python -Bu scripts/audit_cross_equal.py
```

先检查 GPU 2、3 和端口 6035 空闲，并确认没有相同的训练、评测或 TensorBoard 进程。命令可用于中断后从 latest.json 恢复，原日志采用追加模式。

```bash
source scripts/cross_equal_env.sh
out="$PWD/runs/grpo_awm/celebvdub_150k_cross_equal"
mkdir -p "$out/events"
setsid "$envroot/bin/python" -Bu -m tensorboard.main --logdir "$out/events" --host 127.0.0.1 --port 6035 --reload_interval 10 >>logs/cross_equal_tensorboard.log 2>&1 </dev/null &
echo $! >logs/cross_equal_tensorboard.pid
setsid env CUDA_VISIBLE_DEVICES=2,3 bash scripts/run_cross_equal.sh >>logs/cross_equal_train.log 2>&1 </dev/null &
trainer=$!
echo "$trainer" >logs/cross_equal_train.pid
setsid bash scripts/after_cross_equal.sh "$trainer" >>logs/cross_equal_after.log 2>&1 </dev/null &
echo $! >logs/cross_equal_after.pid
```

正式评测只使用 Setting 2。CrossDub-Bench v4 自然留白扩展版共 1,000 对，独立评测基线与 RL。CelebV-Dub v4 使用全部 213 对，包括 3 条原目标超过 12 秒的样本，复核已存档的相同基线。统一采用真实目标时长、EMA、seed 0、Euler/EPSS 32 NFE、sway −1、CFG 文本 5 / 视频 2，WER 使用原 faster-whisper-large-v3 英语 beam 5。验证决定保存在 `dev_selection.json`，两套结果为 `crossdub_v4_results.json` 和 `celebvdub_v4_results.json`。若仅需恢复评测，确认训练与选模已成功结束并执行 `bash scripts/after_cross_equal.sh`。
