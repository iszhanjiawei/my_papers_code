# LibriTTS 6+12 双层 CTC 微调

本副本从 LibriSpeech S2c 70k EMA 初始化，使用 LibriTTS train-clean-100 和 train-clean-360 的完整缓存，训练和验证分别有 147,154 和 2,582 条，二者的说话人互不重叠。正式运行名为 `LibriTTS_mm6_audio12_ctc7_12_50k`。

前 6 层联合建模文本与音频，后 12 层只更新音频并接收 CAM++ 说话人条件。训练期间禁用视频和 REPA。第 7 和 12 层分别使用 40 Hz 字符 CTC 监督。[配置](src/aligndit/config/pretrain_libritts_text_audio.yaml) 中的层号从 0 开始。第 1 至 5,000 次优化器更新只训练 flow，第 5,001 至 15,000 步将两头平均损失的系数从 0 线性增加至 0.03，随后保持到第 50,000 步。4 卡各使用最多 2,400 帧，累积两次再更新，合计每次更新最多 19,200 帧。学习率峰值为 5e-5，EMA 衰减系数为 0.999。

## 运行与恢复

进入本目录，使用本机 aligndit 环境。下面的单卡自检只计算损失与梯度，使用真实缓存与 S2c 权重，不执行优化器更新。

```bash
source env.sh
mkdir -p logs
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src "${ROOT_PREFIX}/zjw524/ENTER/envs/aligndit/bin/python" -Bu scripts/check_libritts_ctc.py
```

正式训练与恢复使用相同命令。启动器会复用当前项目的 TensorBoard，读取本次实验的 latest.json 并核对完整的训练配置和权重。若进程仍在运行，文件锁会拒绝重复启动。

```bash
mkdir -p logs
setsid env PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/train_libritts_ctc.sh >>logs/train_libritts_ctc.log 2>&1 < /dev/null &
```

- 训练进程与日志保存在 `logs/train_libritts_ctc.pid` 和 `logs/train_libritts_ctc.log`。
- TensorBoard 读取 `runs/`，选择 `LibriTTS_mm6_audio12_ctc7_12_50k`。端口与 PID 见 `logs/tensorboard_libritts_ctc.json`。预热期间两路 CTC 显示 0。
- 权重目录为 `${ROOT_PREFIX}/zjw524/projects/data/ckpts/LibriTTS_mm6_audio12_ctc7_12_50k`。每 1,000 步做完整验证并保存模型、EMA、优化器、调度器和各进程的随机状态，保留最近三份。训练完成后使用 `model_00050000.pt` 的 `ema_model_state_dict`。
- 本次只运行 LibriTTS 阶段。下文保留原 VoxDub 项目记录，其启动脚本、迁移规则和输出路径仍指向原实验。后续接入 VoxDub 前，需单独适配新的 6+12 权重和 CTC 层号，并指定独立输出目录。

---

# VoxDub 80h 深度消融 · 6 层多模态 + 12 层纯音频

本目录是独立的 VoxDub 实验副本。训练使用本地 `src` 中的模型、加载器和独立的 [VoxDub 配置](src/aligndit/config/finetune_voxdub_repa.yaml)。下方上游说明以及目录里早期的 CelebV-Dub 训练和评测记录仅用于追溯。

## 实验设置

主干共 18 层。第 1 至 6 层执行音频、视频、文本联合注意力，第 7 至 18 层只更新音频并注入 CAM++ 条件。CTC 读取第 4、7 层，REPA 读取第 5 层。文中层号从 1 开始，[配置与校验](src/aligndit/model/depth_allocation.py)从 0 开始。

预训练模型为原始 12+6 的 LibriTTS 50k EMA。迁移保留全部 18 层音频路径，严格排除第 7 至 12 层中缺省的文本和视频分支，共 192 个张量。迁移 610 个张量时按词表重排其中 5 个，另有 6 个 REPA 投影头张量独立初始化。具体清单见权重目录的 `parent_migration.json`。推理时保留同目录的 `speaker_training_contract.json`，加载器会检查层数和监督位置。

## 单卡自检

从项目根目录执行下列命令。先选一张空闲 GPU。自检在独立目录训练 4 步，其中仅 CTC 系数依次取正式训练第 1、10000、10001、30000 步的值。它会检查监督位置、损失与梯度，保存并严格重载 EMA，用一条训练样本做 32 步采样验证。检查通过后清理自检权重，保留 `logs/smoke_*/*/smoke.json` 和 `runs/smoke_*` 的曲线。

```bash
source env.sh
mkdir -p logs
bash scripts/start_voxdub_repa_tensorboard.sh
setsid env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 ACCELERATE_MIXED_PRECISION=bf16 \
  "${ROOT_PREFIX}/zjw524/ENTER/envs/aligndit/bin/python" -u scripts/check_voxdub_depth.py \
  > logs/depth_smoke.log 2>&1 < /dev/null &
echo "$!" > logs/depth_smoke.pid
```

## 四卡训练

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
- 从 LibriTTS 第 50,000 步 EMA 初始化，保留原有 159 字符映射。VoxDub 的更新计数从 0 开始。四卡 BF16，每卡 3,600 帧，最多 32 条，种子 666。
- 峰值学习率 5e-5，预热 20,000 步，原有 200 轮学习率计划，每轮 841 次更新。REPA 系数 0.1，前 10,000 步 CTC 系数为 0，之后线性升至 30,000 步时的 0.03。
- 每 5,000 步更新 `ckpts.save_dir/model_last.pt`，先写完同目录临时文件再替换。到 150,000 步额外保存唯一的编号权重 `model_150000.pt` 并停止。中断后重新执行同一启动命令，会从最近一次成功保存的模型、EMA、优化器、学习率调度器和步数继续。使用 `PYTHONPATH=src /zjw524/ENTER/envs/aligndit/bin/python scripts/check_voxdub_saves.py` 可在 CPU 上测试保存和恢复。
- 训练日志位于 `logs/train_voxdub_150k_last5k.log`。TensorBoard 的 PID、端口和日志根目录记录在 `logs/tensorboard_voxdub_repa.json`，本次实验名包含 `mm6_audio12`，损失事件位于本目录的 `runs/`。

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
