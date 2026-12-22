# AlignDiT VoxDub 80h 单人配音

本目录是独立的 VoxDub 实验副本。训练使用本地 `src` 中的模型、加载器和独立的 [VoxDub 配置](src/aligndit/config/finetune_voxdub_repa.yaml)。下方上游说明以及目录里早期的 CelebV-Dub 训练和评测记录仅用于追溯。

## VoxDub 150k 的 Cross Speaker Short 强化学习

新的训练和验证入口只生成 Setting 2。策略和冻结参考都从 VoxDub 150k EMA 初始化。之前的 Mixed、同视频 Cross、原配对和评测报告保留在独立目录，旧协议可在提交 `10521ed` 复现。

### 训练数据与验证

训练只用 train 内部配对，验证只用 val 内部配对。将 5～9 秒目标与 2～3 秒的另一视频参考配对，保留完整片段及匹配文本。在 16 kHz 采样点、40 Hz 潜变量帧和 25 Hz 视频帧三个尺度上分别要求总长不超过 12 秒，参考占比不超过 30%。排除高度重叠的台词，要求目标与参考的 CAM++ 和 WavLM 说话人余弦都不超过 0.15。训练和验证清单缺少频道标签，声纹筛查也不能保证人工确认的身份互斥。

- train 从 5～6、6～7、7～8、8～9 秒四档各选 2,000 个目标，档内优先分散视频来源。8,000 个参考片段分别只用一次。每步 8 个条件，每条件 4 个候选，1,000 步正好一遍。
- val 固定使用 104 个目标，来自 7 个视频，64 个参考片段各用 1～2 次。每 250 步保存并验证 EMA，首次验证同时记录 150k 基线。训练时不使用 v4 测试目标和参考。
- 缓存位于 `runs/grpo_awm/cache/voxdub_cross_speaker_short_v1/`。保留清单、摘要和声纹文件。下面的准备命令在清单存在时只校验和报告，首次构建时需要 GPU。

```bash
source env.sh
PYTHON="${ROOT_PREFIX}/zjw524/ENTER/envs/aligndit/bin/python"
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
mkdir -p logs
setsid env CUDA_VISIBLE_DEVICES=0 "$PYTHON" -u -B -m aligndit.rl.cross_speaker > logs/prepare_cross_short.log 2>&1 < /dev/null &
```

### WER 并列时的文本信号

保留原四项奖励和权重。文本项用 Whisper 的 1−WER，音画项用同一嘴部视频和真实或生成音频的 AV-HuBERT 联合特征相似度，音色对参考，情感对目标。四项权重依次为 2、1、1、1。先按批次标准差缩放，再计算组内相对优势。

只有整组候选的编辑数和目标词数相同时，才对生成的目标段使用冻结的英文 Wav2Vec2 CTC 模型。模型对固定目标文本给出每字符平均对数概率 s。CTC 分数越高，模型认为音频越支持这段文本。它不直接衡量自然度，也不参与正式 WER 计算。

- 令 d 为 s 减去组均值。额外优势为 `weight * d / max(scale, max(abs(d)))`，加在标准化完成后的原优势上，之后不再归一化。默认 `--ctc-weight 0.15 --ctc-scale 0.1` 是初始实验值。每个候选最多调整 ±0.15，组内调整之和为零。
- 当分数极差小于 0.01，或出现静音、不能可靠编码的数字和符号、CTC 时间步不足时，整组保留原优势。不同 WER 的组也保留原优势。关闭辅助项可用 `--ctc-weight 0`，对照实验需另选输出目录。
- 使用本机 `${ROOT_PREFIX}/zjw524/cache/ctc_alignment/facebook_wav2vec2_base_960h` 的冻结模型，加载时校验权重、词表和配置。训练日志保留原始 WER、CTC 分数、调整量及最终优势。TensorBoard 的 `rollout/text_tied_fraction` 仍统计原始 WER 并列率，`rollout/ctc/` 下记录实际调整组数、跳过原因、调整均方根与排序反转比例。
- 使用验证集检查反馈时，每档固定选择 8 个目标，从 150k EMA 生成 4 条候选，再运行四项评分和 CTC。相同波形及中间静音 0.6 秒的对照仅用于诊断。结果在 `runs/grpo_awm/probe_cross_speaker_short/reward_probe.json`。全程不更新参数。

```bash
# 在上述 Python 环境中依次运行两条命令，第二条也可在 conditions.json 写出后用 --wait 300 等待 WAV。
setsid env CUDA_VISIBLE_DEVICES=0 "$PYTHON" -u -B scripts/probe_ctc_ties.py > logs/val_probe_150k.log 2>&1 < /dev/null &
# 上一步完成后运行评分
setsid env CUDA_VISIBLE_DEVICES=1 "$PYTHON" -u -B scripts/probe_ctc_ties.py --score > logs/val_probe_150k_rewards.log 2>&1 < /dev/null &
```

### 正式训练与 v4 测试

配对准备完成后，可使用下面的命令启动或恢复。种子 666，Euler/EPSS 32 NFE，文本和视频 CFG 分别为 5 和 2。每候选重加噪两次，参考速度约束系数 0.1，AdamW 学习率 1e-6，梯度范数上限 1，EMA 衰减 0.95。

```bash
mkdir -p logs
setsid env CUDA_VISIBLE_DEVICES=0,1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  bash scripts/run_grpo_awm.sh >> logs/grpo_awm_voxdub_150k_cross_speaker_short.log 2>&1 < /dev/null &
echo "$!" > logs/grpo_awm_voxdub_150k_cross_speaker_short.pid
```

运行目录为 `runs/grpo_awm/voxdub_150k_cross_speaker_short/`。保留 `checkpoints/model_151000.pt` 和 `speaker_training_contract.json`。日志位于 `events/`、`train/` 和 `dev/`。训练脚本启动 TensorBoard，服务状态见 `logs/tensorboard_voxdub_awm.json`。可在训练进程就绪后运行 `scripts/monitor_grpo_awm.py` 记录两卡显存。

训练结束后运行 `bash scripts/run_eval_voxdub_v4.sh cross_speaker_short 0`，四项完整后运行 `bash scripts/run_eval_voxdub_v4.sh summary`。新报告位于工作区的 `voxdub_eval/results_v4/cross_speaker_short_report.md`。v4 仅用于正式评测。

CPU 测试命令为 `PYTHONPATH=src "$PYTHON" -m unittest -v scripts.test_grpo_awm scripts.test_voxdub_pairs scripts.test_cross_speaker scripts.test_ctc_ties`。

## 四卡监督训练

在本目录运行以下命令做预检。它会校验代码来源、训练清单、缓存、词表、预训练权重，以及四个进程每轮的批次数。

```bash
bash src/aligndit/run/train/finetune_voxdub_repa_4x4090.sh --preflight-only
```

在四张空闲的 RTX 4090 上启动一轮新训练时使用下面的命令。启动器同时开启本项目的 TensorBoard。训练中的服务器请避免重复启动。

```bash
mkdir -p logs
setsid env CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 bash src/aligndit/run/train/finetune_voxdub_repa_4x4090.sh >> logs/train_voxdub_150k_last5k.log 2>&1 < /dev/null &
echo "$!" > logs/train_voxdub_150k_last5k.pid
```

- 训练只读取 `/zjw524/datasets/voxdub_80h/features/aligndit_v1/manifests/train.jsonl` 的 51,994 条记录。验证集 345 条和测试集 672 条单独保留。使用同条分离人声的 CAM++ 声纹和 WavLM-Base+ 第 12 层特征。
- 从 LibriTTS 第 50,000 步 EMA 初始化，保留原有 159 字符映射及其预训练权重迁移方式。VoxDub 的更新计数从 0 开始。四卡 BF16，每卡 3,600 帧，最多 32 条，种子 666。
- 峰值学习率 5e-5，预热 20,000 步，原有 200 轮学习率计划，每轮 841 次更新。REPA 系数 0.1，前 10,000 步 CTC 系数为 0，之后线性升至 30,000 步时的 0.03。
- 每 5,000 步更新 `ckpts.save_dir/model_last.pt`，先写完同目录临时文件再替换。到 150,000 步额外保存唯一的编号权重 `model_150000.pt` 并停止。中断后重新执行同一启动命令，会从最近一次成功保存的模型、EMA、优化器、学习率调度器和步数继续。使用 `PYTHONPATH=src /zjw524/ENTER/envs/aligndit/bin/python scripts/check_voxdub_saves.py` 可在 CPU 上测试保存和恢复。
- 训练日志位于 `logs/train_voxdub_150k_last5k.log`。TensorBoard 的 PID、端口和日志根目录记录在 `logs/tensorboard_voxdub_repa.json`，本次实验名包含 `voxdub_last5k`，损失事件位于本目录的 `runs/`。

---

# AlignDiT

Official PyTorch implementation for the following paper:
> **AlignDiT: Multimodal Aligned Diffusion Transformer for Synchronized Speech Generation**<br>
> [Jeongsoo Choi](https://choijeongsoo.github.io), [Ji-Hoon Kim](https://sites.google.com/view/jhoonkim), [Kim Sung-Bin](https://sites.google.com/view/kimsungbin), [Tae-Hyun Oh](https://ami.kaist.ac.kr/members/tae-hyun-oh), [Joon Son Chung](https://mm.kaist.ac.kr/joon)<br>
> ACM MM 2025<br>
> \[[Paper](https://arxiv.org/abs/2504.20629)\] \[[Project](https://mm.kaist.ac.kr/projects/AlignDiT)\]

<div align="center"><img width="80%" src="https://mm.kaist.ac.kr/projects/AlignDiT/imgs/fig1.png?raw=true"/></div>

## Datasets
To help verify your setup and ensure reproducibility, we provide the following debug data.

  Path | Dataset | Debug data
  :---:|:---:|:---:
  data/LibriSpeech_debug | [LibriSpeech](https://www.openslr.org/12) | [download](https://drive.google.com/file/d/1tO8qcddtfhL7yh_svDr9Jaif-mNHdflL/view)
  data/LRS3_debug | [LRS3](https://mmai.io/datasets/lip_reading) | [download](https://drive.google.com/file/d/1u-AbgT_O4Xl14XKnui-IVCMoA0mZEJRU/view)

## Model Checkpoints
  Path | Train Dataset | Model
  :---:|:---:|:---:
  ckpts/AlignDiT_pretrain_hifigan_16k_LibriSpeech_notext/model_500000.pt | [LibriSpeech](https://www.openslr.org/12) | [download](https://drive.google.com/file/d/1-LddbcvUQmPOy_iLJ7I85eaMaYx1kgav/view)
  ckpts/AlignDiT_finetune_hifigan_16k_LRS3_char/model_400000.pt | [LRS3](https://mmai.io/datasets/lip_reading) | [download](https://drive.google.com/file/d/1gDRpB-5UKYy3NDz6uysNNMZQ25leXLrV/view)

## Test Samples
We provide audio samples generated by AlignDiT. For VTS task, we use a lip reading model ([Auto-AVSR](https://github.com/mpc001/auto_avsr)) to transcribe text from the silent video before inference.

  Task | Test Dataset | WER ↓ | AVSync ↑ | spkSIM ↑ | Samples
  :---:|:---:|:---:|:---:|:---:|:---:|
  ADR (automated dialogue replacement) | [LRS3-cross](https://github.com/kaistmm/AlignDiT/blob/main/data/lrs3_test_cross_sentence.lst) | 1.401 | 0.751 | 0.515 | [download](https://drive.google.com/file/d/1amU29Ax_E2USyJz5IjXwC9GFaBGlnCDk/view)
  VTS (video-to-speech synthesis) | [LRS3-cross](https://github.com/kaistmm/AlignDiT/blob/main/data/lrs3_test_cross_sentence.lst) | 19.513 | 0.688 | 0.508 | [download](https://drive.google.com/file/d/1L3MeKwACURdJ-ihxFml0kbK6B1ZyLk57/view)

<br>

## 1. Installation
```bash
conda create -y -n aligndit python=3.10 && conda activate aligndit

git clone https://github.com/kaistmm/AlignDiT.git && cd AlignDiT

pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121
pip install -e .
pip install -e .[eval]  # For evaluation
```

## 2. Data Preparation
We crop the mouth region from each video following [Auto-AVSR](https://github.com/mpc001/auto_avsr) and place the resulting videos in `data/LRS3_debug/autoavsr/video`. For both training and inference, we use these cropped videos.

#### Metadata
```bash
bash src/aligndit/run/misc/prepare_librispeech_notext.sh
bash src/aligndit/run/misc/prepare_lrs3.sh
```

#### Mel spectrogram
```bash
bash src/aligndit/run/misc/extract_mel.sh
```

#### HuBERT feature
```bash
bash src/aligndit/run/misc/extract_hubert.sh
```

#### AV-HuBERT video feature
This requires [Fairseq](https://github.com/facebookresearch/fairseq) and [AV-HuBERT](https://github.com/facebookresearch/av_hubert).
```bash
bash src/aligndit/run/misc/extract_avhubert_from_only_video.sh
```

## 3. Training
```bash
# 1. Pre-train on LibriSpeech for 500k updates
bash src/aligndit/run/train/pretrain.sh

# 2. Fine-tune on LRS3 for 400k updates
bash src/aligndit/run/train/finetune.sh
```

## 4. Inference
```bash
# ADR (automated dialogue replacement)
bash src/aligndit/run/eval/infer.sh

# VTS (video-to-speech synthesis)
bash src/aligndit/run/eval/infer_w_lipreader.sh
```

## 5. Evaluation
We follow [F5-TTS](https://github.com/SWivid/F5-TTS) for evaluation. Further details are avilable [here](https://github.com/SWivid/F5-TTS/tree/main/src/f5_tts/eval).
```bash
# For AVSync metric, run this script beforehand
bash src/aligndit/run/misc/extract_avhubert.sh

bash src/aligndit/run/eval/eval_lrs3_test.sh
```

<br>

## Acknowledgement
This repository is built using [F5-TTS](https://github.com/SWivid/F5-TTS), [AV-HuBERT](https://github.com/facebookresearch/av_hubert), [Fairseq](https://github.com/pytorch/fairseq), [CosyVoice](https://github.com/FunAudioLLM/CosyVoice), [HiFi-GAN](https://github.com/jik876/hifi-gan), [V2SFlow](https://github.com/kaistmm/V2SFlow). We appreciate the open source of the projects.

## Citation
If our work is useful for you, please cite the following paper:
```bibtex
@inproceedings{choi2025aligndit,
  title={AlignDiT: Multimodal Aligned Diffusion Transformer for Synchronized Speech Generation},
  author={Choi, Jeongsoo and Kim, Ji-Hoon and Sung-Bin, Kim and Oh, Tae-Hyun and Chung, Joon Son},
  booktitle={Proceedings of the 33rd ACM International Conference on Multimedia},
  year={2025}
}
```

## License
This project is released under the MIT License. Please note that the use of [AV-HuBERT](https://github.com/facebookresearch/av_hubert) models is subject to their original license terms.
