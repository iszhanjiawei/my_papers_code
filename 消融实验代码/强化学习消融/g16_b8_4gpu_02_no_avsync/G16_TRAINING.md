# VoxDub + SpeakerVid · GRPO 16 × 8 · 去掉 AVSync 奖励

本组实验为 `no_avsync`。按 1−WER、AVSync、SPKSIM、EMOSIM 的顺序，权重为 `(1, 0, 1, 1)`，归一化模式为 `batch`。训练持续记录四项分数，AVSync 的权重为零，不参与优势计算。

按 128 个候选的各项总体标准差分别缩放，跳过标准差不大于 10⁻⁶ 的项，再按权重求和。每个条件下，综合分减去组内均值后再除以组内总体标准差，得到 16 个相对优势。组内标准差不大于 10⁻⁶ 时优势均为零。

## 数据与优化

- 从 VoxDub 150000 EMA 开始，使用原始训练排程。每步 8 个不同目标，VoxDub 和 SpeakerVid 各 4 个，每个来源的短参考、常规参考各 2 个。默认完整排程为 1,000 步，本次运行使用前 500 步。
- 每个条件使用 16 份独立初始噪声。条件内批量做一次 32 NFE 采样，CFG 为 5 和 2。每个候选保留原 `seed_for(666, "train", step, target_key, index)` 的种子。批量核可能产生小幅浮点差异。
- 物理 GPU 0 和 1 分别处理条件序号 0、2、4、6 与 1、3、5、7。GPU 2 和 3 各提供两个打分进程，每个进程独立持有四项奖励模型。Whisper large-v3 英文 beam 5，CTC 关闭。
- 两张策略卡先交换全部 128 个奖励，按本组方案计算相对优势，再用各自 64 条候选反向传播。每个损失除以 128。使用 Gloo 在 CPU 分桶求和，统一裁剪，两个同步副本各执行相同的 AdamW 更新，等效于全局更新一次。每步比较梯度范数并抽查所有可训练张量。MC 2，学习率 1e-6，参考约束 0.1，EMA 衰减 0.95。
- 启动脚本直接读取 G4 原项目的 `cache_dual_v4`。同时依赖其同级 `cache`、共享模型、原始素材和 SpeakerVid 清单。原项目缓存只读，未命中时在内存计算。新实验的运行环境缓存单独放在本目录的 `runs/grpo_awm/cache_dual_v4/runtime`。

## 本次运行 · 500 步

从原 G16 排程取前 4,000 个条件，VoxDub、SpeakerVid 各 2,000 个。清单摘要与对照组前 500 步逐字节匹配。每个条件使用 16 个候选，共 64,000 条候选。关闭开发集验证、选模和自动评测。与对照组比较时使用同一步的 150500 EMA。

在第二组的副本根目录运行以下命令。恢复训练使用同一命令。已在训练时无需重复启动。TensorBoard 启动前确认 6052 端口可用。

```bash
source scripts/dual_v4_env.sh
export HOME="$runtime/home"
run="$project/runs/grpo_awm/voxdub_150k_cross_dual_v4_g16_no_avsync_500"
mkdir -p "$HOME" "$run/events"
setsid env CUDA_VISIBLE_DEVICES='' "$envroot/bin/python" -Bu -m tensorboard.main \
    --logdir "$run/events" --host 0.0.0.0 --port 6052 --reload_interval 5 --load_fast=false \
    >>logs/tensorboard_500.log 2>&1 </dev/null &
echo "$!" >logs/tensorboard_500.pid
setsid env PYTHONUNBUFFERED=1 bash scripts/run_dual_v4.sh --steps 500 \
    >>logs/g16_train_500.log 2>&1 </dev/null &
```

总控 PID 见 `logs/g16_train_500.pid`。第 1 步和之后每 25 步仅覆盖一个临时恢复文件 `$run/checkpoints/model_last.pt`。第 500 步将其原子重命名为 `$run/checkpoints/model_150500.pt`，启动脚本随后检查最终步和权重。断点恢复时也可识别已完成的权重。核对已保存的第 500 步可运行以下命令。

```bash
CUDA_VISIBLE_DEVICES="" "$envroot/bin/python" -Bu scripts/check_g16_step.py 500 --steps 500 --checkpoint
```

## 原始 1,000 步模式的运行和恢复

在副本根目录使用 bash，训练在独立会话运行。已启动时无需再次执行。下列命令也适用于实例重建后挂载同一份持久目录并分配四张设备的情形。

```bash
mkdir -p logs
setsid -f bash scripts/run_dual_v4.sh >>logs/g16_train.log 2>&1 </dev/null
tail -f logs/g16_train.log
```

总控 PID 在 `logs/g16_train.pid`。训练启动时获取排他锁并校验数据、配置和源码哈希。首步及之后每 25 步写入可恢复的 `checkpoints/model_last.pt`。重启时从最近的完整检查点恢复，未落盘的步会按固定排程重新计算。每 250 步保留单独快照并运行 EMA 验证。训练结束后仅进行验证集选择，不自动启动正式测试集推理。

所有输出相对于 `runs/grpo_awm/voxdub_150k_cross_dual_v4_g16_no_avsync/`。训练明细在 `train/step_*.json`，验证记录在 `dev/`，验证选择在 `dev_selection.json`，最终权重在 `checkpoints/model_151000.pt`。使用以下命令核对某一步的样本、噪声种子、奖励与优势，以及当前最近一次恢复点。

```bash
source scripts/dual_v4_env.sh
CUDA_VISIBLE_DEVICES="" python -B scripts/check_g16_step.py 1 --checkpoint
```

## 原始 1,000 步模式的 TensorBoard

在副本根目录进入新终端。确认 6052 端口空闲后，可用以下命令恢复曲线服务。训练进程仅在主卡写入总损失和各分项损失。

```bash
source scripts/dual_v4_env.sh
events="$project/runs/grpo_awm/voxdub_150k_cross_dual_v4_g16_no_avsync/events"
setsid -f env CUDA_VISIBLE_DEVICES='' "$envroot/bin/python" -Bu -m tensorboard.main \
    --logdir_spec "VoxDub_SpeakerVid_G16_B8_no_avsync:$events" --host 0.0.0.0 --port 6052 \
    --reload_interval 5 --load_fast=false >>logs/tensorboard_6052.log 2>&1 </dev/null
```
