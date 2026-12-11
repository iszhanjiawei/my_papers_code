# GRID AuK 100k 强化学习后训练（每步八个目标）

本实验以原 GRID AuK 的 `model_100000.pt` 中的 EMA 初始化策略。训练入口读取原 GRID AuK 项目的检查点和配套训练合同，并核对原 S1、S2 评测记录中的 SHA-256 `c39c66a7484c15974597df7ed038b499018bf4a9c74aa3f2848f8d0f3c6b3937`。源码、AuK 配对清单、RL 优化器、适配器和日志位于本副本。外部 GRID 特征、奖励权重和 Semantic-VAE 解码器沿用本机已有资源。

## 训练

在本副本根目录运行。启动器建立四个同步策略进程和四个评分进程。在当前服务器的 GPU 0、1、2、3 上，每张卡运行一个策略进程和一个评分进程。策略进程生成候选并计算 LoRA 梯度，评分进程计算三项奖励。每个策略进程负责两个目标，每个目标的 16 条候选都留在同一组内。

```bash
bash src/aligndit/run/train/rl_dubber_grid.sh --reward-cache /tmp/align_dubber_grid_100k_reward_cache
```

默认 run 为 `runs/grid_auk_100k_rl_dubber_8targets`。在同一目录从 `last.pt` 续训可用以下命令。本次后台训练把完整续训检查点写入共享盘。三个实验共用本机临时盘的奖励特征缓存，训练日志和检查点写入各自项目。

```bash
bash src/aligndit/run/train/rl_dubber_grid.sh --resume --reward-cache /tmp/align_dubber_grid_100k_reward_cache
```

`src/aligndit/config/rl_dubber.yaml` 保存配方。训练使用 AdamW，学习率 1e-5，共 1,024 次更新。18 个 DiT block 的所有线性投影使用 rank-64 LoRA。将 29,531 条 GRID 训练配对按种子 666 打乱，每次更新依次取八个不同目标。每个目标用 16 份独立高斯噪声生成 16 条候选，每条候选执行 16 步均匀 Euler 积分，每个采样步只做一次完整条件前向。每次更新共生成 128 条候选，1,024 步共覆盖 8,192 个不同目标、生成 131,072 条候选。目标 B 的文本和视频、不同句参考 A 的归一化潜变量和 CAM++ 向量作为条件。解码只覆盖 B 的有效帧，按原始音频采样数裁剪。四个策略进程交换候选分数，按全部 128 个候选归一化，并按全批风险样本数归约条件 KL。四个策略进程的 LoRA 梯度相加后各自执行相同的优化器更新。

| 奖励 | 信号及其比较对象 |
| --- | --- |
| 文本 | Whisper-large-v3 按 GRID 评测规则转写和归一化。每条候选奖励为 `1 − min(WER, 1)` |
| AVSync | 同一目标唇帧，分别与真实 B 音频及候选音频输入 AV-HuBERT，再取对应帧余弦的平均值 |
| SPKSIM | 冻结的 WavLM 说话人模型在 CPU 上以 FP32 比较参考 A 和候选音频。独立缓存 CPU 参考声纹，为同卡 Whisper 的束搜索腾出显存 |

每个奖励先在同一条件的候选间标准化，再加权求和，并在八个完整组的全部候选上作第二次标准化。优势裁剪后映射到 [0, 1]。每轮重新加噪，时间从噪声 0 走向端点 1，目标速度是生成端点减去新噪声。RL-Dubber 公式 11–12 的正、负速度场共用 rollout 时的冻结策略。条件 KL 采用对固定 SFT 参考的速度均方差，只对超阈值的样本求均值。文献依据为 [RL-Dubber 第 3.2–3.4 节](../../papers/RL-Dubber/auto/RL-Dubber.md)。

论文明确给出 LoRA rank、候选数、Euler 步数、学习率和更新数。此实现将其余未披露的选择集中在配置中，包括三项等权、优势缩放 5、NFT β=1、条件 KL α=0.1，以及触发条件 `原始 WER > 0.5 或 AVSync < 0.5`。每次完整更新后复制当前适配器作为下一轮旧策略，也可设置 EMA 衰减。GRID 后训练和 S1/S2 评测均使用 WER、AVSync、SPKSIM。

## 运行产物与评测

- `events/` 记录总损失、NFT、条件 KL、三项奖励和组内标准差、风险比例与梯度范数。
- `rollouts/00001.json` 等文件记录每个训练条件、原始候选奖励、优势、最终权重和风险标志。
- `last.pt` 在启动或续训后的第一次更新、每 16 次更新和最后一次更新原子写入，含当前与旧策略适配器、优化器和步数。推理时将其中的当前适配器加载在同一个 100k EMA 上。
- `step_00256.pt` 和 `step_00512.pt` 分别在第 256、512 步独立保存，均包含适配器与优化器状态，可直接作为评测命令的 `--rl-adapter`。第 256 步覆盖 2,048 个目标、生成 32,768 条候选，与双目标实验第 1,024 步及四目标实验第 512 步的候选数相同。第 512 步覆盖 4,096 个目标、生成 65,536 条候选，与四目标实验第 1,024 步的候选数相同。
- `bash scripts/start_grid_tensorboard.sh` 用于启动或复用本副本的 TensorBoard 服务。

以下命令使用原项目的 GRID Setting 2 评测，修改 `--gpus` 可指定可用显卡，Setting 1 可替换入口为 `eval_grid_s1.sh`。示例使用第 512 步保留的检查点。评测不同阶段时，分别指定对应的适配器和输出目录。

```bash
BASE=../AlignDiT_mmdit_c2_semantic_vae_direct_speaker_embedding_avt_joint_fixed_band_window13_av_va_libritts_pretrained_repa_wavlm_base_plus_grid_auk/runs/checkpoints/AlignDiT_MMDiT_c2_svae_speaker_avt_joint_fixed_band_window13_av_va_libritts_pretrained_repa_wavlm_base_plus_GRID_ctc003_warmup10k30k_auk/model_100000.pt
bash src/aligndit/run/eval/eval_grid_s2.sh --checkpoint "$BASE" --step 100000 \
  --rl-adapter runs/grid_auk_100k_rl_dubber_8targets/step_00512.pt --output-dir runs/eval_rl_dubber_8targets_step_00512_s2 --gpus 1
```
