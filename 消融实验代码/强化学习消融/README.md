# G16 × 8 强化学习奖励消融

五个目录是独立源码副本，使用同一份 [G16 对照项目](../../mmdit_speaker_vae_fixed_band_window13_av_va_libritts_pretrained_repa_wavlm_base_plus_voxdub_grpo_awm_dual_v4_equal_speakervid_g16_b8_4gpu/G16_TRAINING.md) 的训练排程。每步从 VoxDub 和 SpeakerVid 各取 4 个条件，每个条件生成 16 个候选，合计 128 个。均从 VoxDub 150k EMA 开始训练 1,000 步，关闭额外 CTC 奖励。

| 实验及说明 | 1−WER | AVSync | SPKSIM | EMOSIM | 合并前各项除以批次标准差 |
|---|---:|---:|---:|---:|---|
| G16 原始对照 | 1 | 1 | 1 | 1 | 是 |
| [01 去掉 WER](g16_b8_4gpu_01_no_wer/G16_TRAINING.md) | 0 | 1 | 1 | 1 | 是 |
| [02 去掉 AVSync](g16_b8_4gpu_02_no_avsync/G16_TRAINING.md) | 1 | 0 | 1 | 1 | 是 |
| [03 去掉 SPKSIM](g16_b8_4gpu_03_no_spksim/G16_TRAINING.md) | 1 | 1 | 0 | 1 | 是 |
| [04 去掉 EMOSIM](g16_b8_4gpu_04_no_emosim/G16_TRAINING.md) | 1 | 1 | 1 | 0 | 是 |
| [05 四项直接相加](g16_b8_4gpu_05_raw_sum/G16_TRAINING.md) | 1 | 1 | 1 | 1 | 否 |

前四组仍计算并记录四项指标。权重为 0 的项不参与训练优势。第五组令 `R = (1 − WER) + AVSync + SPKSIM + EMOSIM`。每组都保留相同的组内优势计算，针对同一条件的 16 条候选计算 `A = (R − mean(R)) / std(R)`。当组内总体标准差不超过 1e−6 时，优势全为零。

## 运行单组

在目标副本中使用 `bash scripts/run_dual_v4.sh` 启动训练和验证。每组占用 GPU 0–3，同一台四卡机器上应逐组运行。后台命令、检查点、断点恢复和 TensorBoard 端口见表中对应链接。每个副本有独立的运行目录，复用原始只读特征和初始权重。奖励设置位于各自的 `src/aligndit/rl/reward_ablation.py`，入口会拒绝与本组定义不符的奖励参数。

建议论文主表统一比较第 1,000 步的 151k EMA，避免通过验证集选模间接引入消融掉的指标。训练完成后可在对应副本内执行 `bash scripts/after_dual_v4.sh --final-ema`，分别评测 CrossDub-Bench v4 和 VoxDub v4 的 Setting 2。不带该选项时按原先的四指标验证规则选择 EMA。
