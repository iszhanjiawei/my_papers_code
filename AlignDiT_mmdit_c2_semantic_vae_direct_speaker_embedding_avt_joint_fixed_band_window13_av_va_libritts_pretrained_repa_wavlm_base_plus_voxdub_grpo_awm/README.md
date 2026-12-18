# AlignDiT VoxDub 80h 单人配音

本目录是独立的 VoxDub 实验副本。训练使用本地 `src` 中的模型、加载器和独立的 [VoxDub 配置](src/aligndit/config/finetune_voxdub_repa.yaml)。下方上游说明以及目录里早期的 CelebV-Dub 训练和评测记录仅用于追溯。

## VoxDub 150k 的 GRPO/AWM 强化学习后训练

在本项目根目录运行。两组独立从同一份 150k EMA 初始化，使用相同的目标顺序、采样种子和验证集。Mixed 每步使用 4 条同句和 4 条跨句参考，Cross 每步使用 8 条跨句参考。两组独立保存和恢复，恢复时仅重新执行已停止组的命令。下列命令按本机两张 4090 的编号交叉分配策略和奖励。

```bash
mkdir -p logs
setsid env CUDA_VISIBLE_DEVICES=0,1 PYTHONUNBUFFERED=1 bash scripts/run_grpo_awm.sh >> logs/grpo_awm_voxdub_150k_mixed.log 2>&1 < /dev/null &
echo "$!" > logs/grpo_awm_voxdub_150k_mixed.pid

setsid env CUDA_VISIBLE_DEVICES=0,1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  bash scripts/run_grpo_awm.sh --policy-device cuda:1 --reward-device cuda:0 --same-conditions 0 \
  --output runs/grpo_awm/voxdub_150k_cross >> logs/grpo_awm_voxdub_150k_cross.log 2>&1 < /dev/null &
echo "$!" > logs/grpo_awm_voxdub_150k_cross.pid
```

两个进程启动后，可使用下列命令监控物理 GPU 0 和 1。环境需要 `nvidia-ml-py` 和 TensorBoard。监控每 2 秒采样一次，向 `logs/grpo_awm_gpu_memory.csv` 追加记录，在 TensorBoard 的 `gpu_memory` 下展示两卡的占用、可用显存、采样峰值和利用率。可用显存低于 2 GiB 时在监控日志中记录告警。监控只读显卡状态，两组训练都退出时自动结束，采样间隔内的瞬时峰值可能未记录。

```bash
source env.sh
setsid env PYTHONPATH=src "${ROOT_PREFIX}/zjw524/ENTER/envs/aligndit/bin/python" -u -B scripts/monitor_grpo_awm.py >> logs/grpo_awm_gpu_memory.log 2>&1 < /dev/null &
echo "$!" > logs/grpo_awm_gpu_memory.pid
```

- 由 [VoxDub 配置](src/aligndit/config/finetune_voxdub_repa.yaml) 的 `ckpts.save_dir/model_150000.pt` 加载 EMA，校验权重 SHA256 和固定带宽配置。在线策略和冻结参考均从同一份 EMA 初始化，重新建立 AdamW 优化器。原监督训练目录保持不变。
- 两组各训练 1,000 步，种子 666，每步 8 个不同目标，每个目标生成 4 个候选。使用 Euler/EPSS 32 NFE，文本和视频 CFG 分别为 5 和 2，sway 为 −1。解码时仅保留目标片段，并按清单的 `num_samples` 裁切。
- 训练和验证分别在 VoxDub 80h 的 train 和 val 分区内配对。跨句参考需来自同一视频、时间不重叠、长度 2–10 秒、CAM++ 余弦相似度至少 0.65，并排除相同声纹向量和高度重叠台词。使用种子与完整键的 SHA256 确定唯一参考。声纹相似度是身份筛选依据，未经过人工核验。首次构建后有 51,743 个训练目标和 345 个验证目标，配对及校验值位于 `runs/grpo_awm/cache/voxdub_pairs_v1/`。测试集不参与配对或训练。
- 文本、音画同步、声纹、情感奖励的权重依次为 2、1、1、1。文本使用英语 Whisper 的 1−WER，同步使用同一嘴部视频配合真实及合成音频的 AV-HuBERT 余弦相似度，声纹比较参考语音，情感比较目标语音。按批次标准差缩放各项后，在每组中计算带符号的相对优势。每个候选重加噪 2 次，优化优势加权的流匹配损失与系数 0.1 的参考速度约束。学习率 1e-6，梯度范数上限 1，EMA 衰减 0.95。
- 两组分别输出到 `runs/grpo_awm/voxdub_150k_mixed/` 和 `runs/grpo_awm/voxdub_150k_cross/`。每 250 步先原子替换 `checkpoints/model_last.pt`，再做 EMA 验证。首次验证还会计算起始模型的基线。验证固定抽取 256 个目标，每个目标分别用同句和跨句参考生成，并使用相同的采样种子。最终累计步数 151,000，另保留 `checkpoints/model_151000.pt`。两份权重包含模型、EMA 和优化器状态，推理时须保留同目录的 `speaker_training_contract.json`。若在首个存档前中断，将从 150k 重新开始。
- TensorBoard 服务状态见 `logs/tensorboard_voxdub_awm.json`，日志根目录为 `runs/grpo_awm`，曲线位于各组 `events` 的 `loss/`、`rollout/` 和 `dev/` 下。逐步奖励、种子与优势记录在运行目录下的 `train/`，验证结果在 `dev/`，均为 JSON。
- 运行 CPU 测试可使用 `PYTHONPATH=src /zjw524/ENTER/envs/aligndit/bin/python -m unittest -v scripts.test_grpo_awm scripts.test_voxdub_pairs`。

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
