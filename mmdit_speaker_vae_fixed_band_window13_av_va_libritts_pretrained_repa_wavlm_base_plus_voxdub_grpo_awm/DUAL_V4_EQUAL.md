# VoxDub 150k EMA 的双时长跨说话人强化学习

本次运行名为 `voxdub_150k_cross_dual_v4_equal`。初始模型是 VoxDub 80h 训练的 MMDiT 12+6 150k EMA。策略和固定速度场都从该权重加载，保留原 A、B 运行目录。以下内容均相对于当前项目。

## 配对和训练

VoxDub 训练集与验证集的完整录音最短 2.01 秒。短参考来自其中的 2～3 秒录音，保持原顺序、采样率与整句台词，仅去掉首尾多余的低能量段。按连续 10 ms 窗能量低于第 75 百分位 18 dB 测量。裁剪前后各留至少 100 ms，并检查每条裁剪后的 PCM 与原采样区间完全相同。低能量判断仍可能受呼吸或轻声影响。短参考使用新键和独立的 Semantic-VAE、CAM++、WavLM 特征。两种时长的训练目标均取自首尾各有至少 100 ms 低能量段的原始目标。

| 训练条件 | 短参考 | 常规参考 |
|---|---:|---:|
| 每步配对 | 4 | 4 |
| 训练配对 | 4,000 | 4,000 |
| 独立参考录音 | 1,894 | 4,000 |
| 单条参考最大使用次数 | 3 | 1 |
| 目标分档 5～6、6～7、7～8、8～9 秒 | 2000、1100、600、300 | 1500、850、850、800 |
| 平均目标长度 | 6.345 秒 | 6.727 秒 |
| 参考时长 | 1.60～2.00 秒 | 2.01～2.98 秒 |
| 平均参考占比 | 22.93% | 26.77% |
| 占比上限 | 25% | 30% |
| 验证配对 | 64 | 104 |

同一配对的两段录音来自不同视频，CAM++、WavLM 余弦相似度均不超过 0.15。按 16 kHz 采样点、40 Hz 潜变量、25 Hz 视频三种时钟检查占比和 12 秒上限。视频与声纹筛查不能保证身份完全独立。训练使用 8,000 个不同目标，覆盖 1,426 个源视频。使用已有 WavLM 向量库，不读取旧 B 组的错误分数或困难样本标签。两套正式测试的目标与参考均未用于训练或验证，按视频 ID 独立核对交集为零。

每个配对用四个不同噪声生成候选。32 个候选按原有整批标准差缩放和组内标准化处理，每步更新一次，共 1,000 步。四项奖励按顺序为 1−WER、AVSync、SPKSIM、EMOSIM，每项系数为 1，关闭 CTC 平局附加分。组内波动不同，各项对梯度的贡献仍有差异。学习率 1e−6，参考速度正则系数 0.1，EMA 衰减 0.95，MC 2，32 NFE，种子 666。此实验同时改变采样、奖励和同分处理，无法将效果单独归因于 WER 降权。

## 选择与测试

每 250 步保存并验证 EMA。第 250 步时先用冻结的 150k EMA 获得第 0 步对照。两个验证组使用 VoxDub val 的 104 个独立目标，短参考组复用了其中 64 个目标，只有 7 个源视频。两组模拟参考长度差异，不能充分代表 CrossDub 的场景分布。

`scripts/select_dual_v4.py` 在最终验证后生成 `dev_selection.json`。按相对基线的四项有向改变量，用基线逐句标准差缩放，WER 用词数加权的语料错误率影响量。每组内四项取等权均值。仅在两组综合得分均提高时推荐 RL 权重。优先保留两组四项均无退化的检查点，再比较较弱组的提升、两组平均提升和较早步数。若无双组改善则保留 150k 推荐，将验证排名最高的 RL 权重标作探索性候选。

验证完成后，`scripts/after_dual_v4.sh` 将同一个选定的 RL 权重分别用于 CrossDub-Bench v4 自然留白扩展版 1,000 对和 VoxDub 80h v4 200 对。沿用 EMA、seed 0、Euler/EPSS、32 NFE、CFG 5/2、sway −1 和真实时长。WER 使用 faster-whisper-large-v3 英语 beam 5，词编辑总数除以语料总词数。每套测试只做一次选定权重与原基线的对比，检查 WAV、指标编号和 AV 特征。结果写入运行目录中的 `crossdub_v4_results.json` 和 `voxdub_v4_results.json`。测试结果不参与选模。

## 运行与恢复

依赖原有的 `runs/grpo_awm/cache/voxdub_cross_speaker_short_v1`、`runs/grpo_awm/cache_hard/all_wavlm.npz`、VoxDub 特征和工作区的两套评测脚本。准备好的输入在 `runs/grpo_awm/cache_dual_v4`。只有重建输入时才需要运行以下命令。

```bash
source scripts/dual_v4_env.sh
python -Bu scripts/prepare_dual_audio.py
for kind in svae camp wavlm; do
    CUDA_VISIBLE_DEVICES=0 python -Bu scripts/extract_dual_v4.py "$kind" || break
done
python -Bu -m aligndit.rl.dual_v4
```

启动前确认当前运行和 TensorBoard 均已停止，6034 端口空闲。训练从最近一次成功保存的检查点恢复。原日志使用追加模式。若训练和验证已经完成，可单独运行 `bash scripts/after_dual_v4.sh`，保留已验证的 WAV 与指标文件。

```bash
source scripts/dual_v4_env.sh
out="$PWD/runs/grpo_awm/voxdub_150k_cross_dual_v4_equal"
mkdir -p "$out/events"
setsid "$envroot/bin/python" -Bu -m tensorboard.main --logdir "$out/events" --host 127.0.0.1 --port 6034 --reload_interval 10 >>logs/dual_v4_tensorboard.log 2>&1 </dev/null &
echo $! >logs/dual_v4_tensorboard.pid
setsid env CUDA_VISIBLE_DEVICES=0,1 bash scripts/run_dual_v4.sh >>logs/dual_v4_train.log 2>&1 </dev/null &
trainer=$!
echo "$trainer" >logs/dual_v4_train.pid
setsid bash scripts/after_dual_v4.sh "$trainer" >>logs/dual_v4_after.log 2>&1 </dev/null &
echo $! >logs/dual_v4_after.pid
```
