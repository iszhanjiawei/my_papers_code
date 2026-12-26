# CelebV-Dub 6+12 训练说明

## 架构与初始化

[主配置](src/aligndit/config/finetune_celebvdub_repa.yaml)沿用 CelebV-Dub 训练数据、词表、Semantic-VAE 归一化、40 Hz 特征和固定高斯窗口（双向 AV/VA，偏移 0，标准差 0.150 秒）。模型共有 18 层，监督位置对齐 VoxDub 的 6+12 实验。下表从第 1 层开始计数。

| 模块 | 对应层 | 配置中的索引 |
| --- | --- | --- |
| 音频、视频、文本联合注意力 | 第 1 至 6 层 | 0 至 5 |
| 纯音频与 CAM++ 条件 | 第 7 至 18 层 | 6 至 17 |
| 两个 CTC 头 | 第 4、7 层 | 3、6 |
| REPA 学生表示 | 第 5 层 | 4 |

教师仍使用 WavLM-Base+ 第 12 层的离线特征。训练对每条样本的有效教师序列做线性插值，只在生成区域计算 REPA。总损失为扩散损失、加权 CTC 和 0.1 倍 REPA 之和。前 10,000 步 CTC 权重为 0，之后线性增长到第 30,000 步的 0.03。

[初始化代码](src/aligndit/model/libritts_pretrained_migration.py)从 12+6 的 LibriTTS 第 50,000 步 EMA 迁移 610 个张量，其中 5 个按词表重排。保留所有 18 层音频路径，只移除第 7 至 12 层的 192 个文本与视频分支张量。6 个 REPA 投影头张量单独初始化。在线模型与 EMA 的初值相同，EMA 计数继承 50,000，优化器和 CelebV-Dub 更新计数从零开始。

## 检查和启动

在本目录执行。以下检查不会保存训练权重。四卡预检会检查本地代码来源、可用显存、训练清单、预训练文件、真实样本和四个进程每轮的批次数。

```bash
source env.sh
export PYTHONPATH="$PWD/src"
python_bin="${ROOT_PREFIX}/zjw524/ENTER/envs/aligndit/bin/python"
mkdir -p logs
"$python_bin" -u scripts/check_celeb_repa_saves.py
CUDA_VISIBLE_DEVICES="" "$python_bin" -u scripts/test_celeb_repa_transfer.py --real-parent
CUDA_VISIBLE_DEVICES=0 "$python_bin" -u scripts/check_celeb_repa_gpu.py --selection attention --output logs/celeb_repa_gpu_attention.json
CUDA_VISIBLE_DEVICES=1 "$python_bin" -u scripts/check_celeb_repa_gpu.py --selection padded_frames --output logs/celeb_repa_gpu_padded_frames.json
bash src/aligndit/run/train/finetune_celebvdub_repa.sh --preflight-only
```

四卡 BF16，每卡每批最多 3,600 帧、32 条样本，种子 666。学习率峰值 5e-5，预热 20,000 步，保留原 200 轮学习率计划。在四张 GPU 空闲且没有同名任务运行时，执行以下命令启动一次新训练。

```bash
mkdir -p logs
setsid env PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0,1,2,3 \
    bash src/aligndit/run/train/finetune_celebvdub_repa.sh \
    >> logs/train_celeb_repa_150k.log 2>&1 < /dev/null &
echo "$!" > logs/train_celeb_repa_150k.pid
```

## 输出与监控

- 训练器在第 150,000 步保存唯一权重 `model_150000.pt`，随后停止。不会保存 50k、100k 或 `model_last.pt`。若在 150k 前中断，重新启动会从 LibriTTS 初始化重新训练。
- 权重目录为 `${ROOT_PREFIX}/zjw524/projects/data/ckpts/CelebVDub_mm6_audio12_avt_joint_fixed_band_window13_av_va_libritts_repa_wavlm_base_plus_40hz`。保留同目录的 `speaker_training_contract.json` 和 `parent_migration.json`，推理会检查配置和训练记录是否一致。
- 启动器会启动或复用本项目的 TensorBoard。PID、端口和日志根目录记录在 `logs/tensorboard_celeb_repa.json`。只有主进程写入 `runs/CelebVDub_mm6_audio12_avt_joint_fixed_band_window13_av_va_libritts_repa_wavlm_base_plus_semantic_vae_40hz_CelebVDub_char`。
- 可查看 `loss`、`diff_loss`、`repa_loss`、`repa_weighted_loss`、`ctc_lambda`、`ctc_weighted_loss` 和梯度范数。CTC 启用后还会记录 `ctc_loss`。
