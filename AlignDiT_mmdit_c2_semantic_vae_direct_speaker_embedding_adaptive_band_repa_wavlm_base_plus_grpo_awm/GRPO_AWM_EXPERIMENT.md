# 150k EMA 配音后训练

这个副本以 adaptive-band + WavLM-Base+ REPA 的 150k EMA 为起点。每个训练批含 8 个跨句条件，每个条件以独立初噪做 4 次 ODE 采样。内容、音画同步、音色和情感奖励先按整个批次各自的标准差缩放，再加权求和、计算同条件内的有符号优势。每个生成终点另采 2 组时间和噪声，在目标有效帧上计算 AWM 梯度。整批做一次优化器更新。采样固定 Euler/EPSS、32 NFE、sway −1、文本/视频 CFG 5/2。前向匹配采用完整条件单分支，固定 150k 参考模型、解码器和四个奖励器。[方案](GRPO_AWM_POSTTRAINING_PLAN.md) · [训练入口](src/aligndit/rl/train_awm.py) · [端点和匹配实现](src/aligndit/rl/awm_model.py)

## 数据与验证

- 数据根目录默认为共享的 `/zjw524/projects/data`，支持 `ROOT_PREFIX`。32,183 对训练配对按源视频哈希划分成 30,656 对 RL 训练和 1,527 对 RL 开发，并检查正式 test 视频 ID。参考片段提供 SVAE posterior、CAM++ 和转录，目标片段提供 video-only 特征与目标台词。目标音频仅供奖励器评分。[清单与分组](src/aligndit/rl/experiment_data.py)
- 评分使用 faster-whisper-large-v3 的英文 1−WER、AV-HuBERT 联合特征帧余弦、WavLM-Large + ECAPA 对跨句参考的声纹余弦、emotion2vec+ 对目标 GT 的分类分数余弦。为训练原视频按需生成 25 fps 的 96×96 嘴部裁剪。不同运行可共用奖励缓存。[评分模型](src/aligndit/rl/reward_worker.py) · [嘴部裁剪](src/aligndit/rl/mouths.py)
- 两步端到端验证使用真实配对和 32 NFE，每轮两个条件、每个条件两个候选。梯度范数为 0.27470 和 0.78121。原评测器严格载入 `model_150002.pt` 的全部 714 项 EMA 状态。在 8 个开发视频上将真实 GT 音频提前或滞后 80 ms，AVSync 均值由 1.00000 分别降到 0.27605、0.27207。正式配音质量由固定协议的单次生成评测。[独立时移诊断入口](src/aligndit/rl/check_sync.py)

## 1,000 步正式后训练

两组均从原始 150k EMA 初始化，seed 为 666。每步从同一随机排列取 8 个目标，每个目标以 4 个初噪独立生成候选，32 条候选累计一次梯度更新。1,000 步覆盖 8,000 个互异目标。主实验每批使用 6 个跨句参考和 2 个同句参考，对照每批全部使用跨句参考。两组共用台词顺序、每候选的噪声种子、32 NFE、学习率、奖励权重、冻结参考模型和 EMA 配置。Setting 1 训练共用历史同句推理的输入构造与解码，Setting 2 使用跨句参考和由视频确定的目标时长。

在实验目录运行以下命令。四张卡分成两对，每对分别用于策略和奖励。用相同命令可以从已保存的训练状态接续。

```bash
dir=runs/grpo_awm/formal_1k_20261204
mkdir -p "$dir"
setsid bash scripts/run_formal_awm.sh "$dir" mixed 0 1 < /dev/null >> "$dir/mixed.log" 2>&1 &
echo $! > "$dir/mixed.pid"
setsid bash scripts/run_formal_awm.sh "$dir" cross 2 3 < /dev/null >> "$dir/cross.log" 2>&1 &
echo $! > "$dir/cross.pid"
```

开发集固定 256 个目标，每个目标评同句、跨句两种协议，覆盖 203 个源视频和 47 个短于两秒的目标。每 250 步评估 EMA，各协议独立汇总 WER 及三项余弦指标。第一次周期评测同时用冻结参考补算第 0 步。期末从四个里程碑筛出两名，连同基线按 666、667、668 三个种子复评。优先选择两套开发 WER 均不升且同句 SPKSIM 不降的权重，再按较差一套 WER 的变化、两套平均 WER 变化、同句 SPKSIM 和较早步数排序。所有权重均未达标时，输出标记为探索性。各组独立执行原有的 213 条 Setting 1 和 115 条 Setting 2 正式评测。对照组结束后另行回评此前的 0/50/100/150/200 步权重。训练损失可在总运行目录的 TensorBoard 查看。[正式训练入口](scripts/run_formal_awm.sh)

## 本机运行

在副本根目录执行。下例使用四张可见 CUDA 卡，每个训练轮次使用一张策略卡和一张奖励卡，完整计算一个采样批的奖励尺度。先导与主训练分配到不同卡对，均从同一 150k EMA 开始。外部设置 `CUDA_VISIBLE_DEVICES` 会重映射逻辑卡号。正式评测入口接收物理卡号。

```bash
mkdir -p runs/grpo_awm
setsid env AWM_MOUTH_DEVICE=cuda:1 bash scripts/run_grpo_awm.sh \
  --output runs/grpo_awm/pilot_150k --cache-root runs/grpo_awm/cache \
  --policy-device cuda:0 --reward-device cuda:1 --steps 0 \
  --pilot-conditions 128 --pilot-group 8 \
  </dev/null >runs/grpo_awm/pilot_150k.log 2>&1 &

setsid bash scripts/train_and_evaluate_grpo_awm.sh \
  runs/grpo_awm/train_150k runs/grpo_awm/cache 2 3 \
  </dev/null >runs/grpo_awm/train_150k.log 2>&1 &
```

先导按时长分层抽样，保存每条候选的 WAV、四项奖励和 seed。`pilot/summary.json` 对照固定首条、按融合奖励选出的同一条最佳候选，以及各指标分别选优的结果。训练默认学习率 1e−6、参考速度约束 0.1、梯度裁剪 1、EMA decay 0.95，运行 200 轮。初始及每 50 轮使用相同 16 条开发条件及固定种子评测 **EMA**。开发集 corpus WER 用词编辑总数除以参考词总数。

训练输出含 `run_config.json`、`source_hashes.json`、`train/step_*.json`、`dev/step_*.json`、`latest.json` 和可供原评测器严格加载的 `checkpoints/model_150xxx.pt`。相同配置、代码和目录下重跑会从最新完整 checkpoint 恢复在线参数、EMA 与 Adam 状态，未保存的轮次按确定性 seed 重新采样。先导复用已完成的候选组。验证权重与正式权重分别放在 `verification` 和 `train_150k`。

TensorBoard 指向 `runs/grpo_awm`。各训练的 `events` 记录策略项、未加权 FM、参考速度偏离、总损失、梯度和四项奖励。先导的 `pilot_events` 记录各组的奖励均值和标准差。

```bash
source env.sh
setsid "$ROOT_PREFIX/zjw524/ENTER/envs/aligndit/bin/python" -u -m tensorboard.main \
  --logdir runs/grpo_awm --host 127.0.0.1 --port 6027 --load_fast=false \
  </dev/null >runs/grpo_awm/tensorboard.log 2>&1 &
```

## 选模和正式四指标

完成 200 轮后，启动脚本在开发集选权重并执行两套正式评测。预设规则要求开发集 corpus WER、AVSync 和 EMOSIM 均达到或超过各自基线表现，在合格权重中选择 SPKSIM 最高者。若所有权重都未同时满足三个条件，选择最后一个已评测 checkpoint 做探索性对照，并在 `selection.json` 明确标记。开发集只对本轮 RL 留出。Setting 1 使用 213 个同句参考目标，Setting 2 使用 115 个真实台词目标和 83 条跨句参考。结果按设置、权重和实际覆盖率分别记录。[选择规则](scripts/evaluate_selected_awm.py) · [正式评分入口](scripts/eval_grpo_awm.py)

比较奖励尺度可用 `--normalization batch|raw|group`，比较有符号 AWM 与组内最佳候选 FM 可用 `--objective signed|best`。运行对照时直接用 `bash scripts/run_grpo_awm.sh`，为每个实验指定新的 `--output`，复用配对、seed、候选数和奖励缓存。每组有多个并列最高分时平分最佳候选权重。[同句基线](../实验结果/实验结果总汇.md#L1795) · [跨句基线](../../Video-to-Speech-benchmark/reports/setting2_gttext_dubbing.md)
