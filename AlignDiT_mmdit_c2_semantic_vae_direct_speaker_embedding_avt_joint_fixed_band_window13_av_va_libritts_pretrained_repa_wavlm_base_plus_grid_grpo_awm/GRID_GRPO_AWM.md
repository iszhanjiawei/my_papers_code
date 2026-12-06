# GRID 100k 的 GRPO/AWM 后训练

本副本基于同目录下的 GRID fixed-window13 AVT + LibriTTS + WavLM-Base+ REPA 项目。起点是 2026-12-06 独立训练到 update 100000 的 EMA，位于原训练目录 `*_40hz_char_100k/model_100000.pt`，SHA256 为 `3d4b947651940fb92ac1a73951e45359029e8ce6b97b97900fac3fb101c1e76a`。运行时核验该文件、词表和 latent 归一化信息，使用 GRID 的 fixed-band 架构和对应 Semantic-VAE 解码器。

## 训练和评测条件

原 GRID 训练集的 29,531 条录音在每个说话人内划分为 28,053 条 RL 训练录音与 1,478 条 RL 开发录音。两个集合各自在同一说话人内选择不同文本录音作为跨句参考。原先训练 100k 时参与过有监督训练的开发录音，此时只用于选择 RL 权重。GRID 官方留出的 3,274 条录音用于最终比较。

每条策略每次更新抽取 8 个目标。混合策略（`formal`）中，2 个采用 Setting 1 的同句音频提示和重复目标文本，6 个采用 Setting 2 的同人异句提示。全跨句对照（`cross`）的 8 个条件均使用 Setting 2。两条策略从同一 100k EMA 独立训练，共用目标顺序和初始噪声种子。Setting 2 使用参考录音的 latent 和 CAM++ 音色向量，只向模型传入目标台词。前 1,000 次更新对 8,000 个不同目标各生成 4 个候选，共 32,000 个训练候选。生成沿用 Euler/EPSS、32 NFE、sway −1、文本/视频 CFG 5/2。

四个奖励依次为 1−WER、AVSync、SPKSIM 和 EMOSIM。WER 沿用 GRID 的字母和数字归一化。AVSync 使用目标嘴部帧分别搭配生成、真实录音提取联合特征。音色与提示录音比较，情绪与目标录音比较。对每个奖励按当批 32 个候选的总体标准差缩放，再等权求和，在同一条件的 4 个候选内做中心化和标准化，得到带符号的相对优势。损失为优势加权的端点 flow matching 加上对冻结 100k 参考速度场的均方差，后者系数 0.1。每个候选采 2 个时间/噪声点，匹配损失仅覆盖目标帧。学习率为 1e-6，EMA 衰减为 0.95。

## 运行与续训

在本目录、两张可见 GPU 上运行。下面的命令让 GPU 0 运行策略、GPU 1 运行奖励模型。

```bash
mkdir -p logs
setsid bash scripts/run_grid_awm.sh smoke runs/grpo_awm/smoke_100k_20261206 0 1 \
    > logs/awm_smoke.log 2>&1 < /dev/null &
```

确认独立 smoke 运行产生了非零梯度和 `model_100001.pt` 后，正式运行从原始 100k EMA 开始。正式命令使用同一输出目录可从最近的完整检查点恢复。

```bash
setsid bash scripts/run_grid_awm.sh formal runs/grpo_awm/formal_100k_1k_20261206 0 1 \
    >> logs/awm_formal.log 2>&1 < /dev/null &
```

运行全跨句对照时，让 GPU 1 更新其策略，GPU 0 为其打分。两条策略分别写入各自的训练和评测目录。

```bash
setsid bash scripts/run_grid_awm.sh cross runs/grpo_awm/formal_100k_1k_20261206_cross 1 0 \
    >> logs/awm_cross.log 2>&1 < /dev/null &
```

每 25 步保存滚动恢复点，每 250 步保存里程碑并在相同的 256 个开发目标上分别运行 S1 和 S2。首次里程碑同时评测冻结 100k 基线。训练结束后以两个 Setting 的语料 WER 及 S1 SPKSIM 筛选两个候选，与基线在 3 个种子上复评。选中后训练权重时自动在原生 GRID S1 和 S2 target-only 协议上与同一 100k EMA 比较。若基线入选，结果记录在 `selection.json`（位于该 run 的 formal_selection 目录，以脚本的 --output 为准）。独立正式评测入口为 `scripts/eval_grpo_awm.py --checkpoint PATH --output DIR --gpu 0 --setting both`。

日志、`run_config.json`、逐步候选奖励、TensorBoard events、checkpoint 和评测产物都在本副本的运行目录。TensorBoard 服务信息记录在 `logs/tensorboard_grid.json`。
