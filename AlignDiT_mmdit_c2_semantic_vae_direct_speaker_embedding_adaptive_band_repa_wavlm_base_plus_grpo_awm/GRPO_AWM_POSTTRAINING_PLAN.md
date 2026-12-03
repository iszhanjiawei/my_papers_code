# AlignDiT 150k 的多目标 GRPO 与 AWM 配音后训练方案

从本项目 150k **EMA** 初始化。对同一个静音视频、同一句目标台词、同一条参考声音，用现有 ODE 生成多条配音。先用 FlowTTS-GRPO 的加权方案计算候选的组相对优势，再用 AWM 把优势作用于生成终点的 flow-matching 误差。推理时仍按原协议单次生成。本方案中的训练规模、权重和学习率均为先导实验建议，指标表给出已有监督训练的实测值。

## 1. 从哪组指标出发

| CelebV-Dub 协议 | EMA | WER (%) ↓ | AVSync ↑ | SPKSIM ↑ | EMOSIM ↑ |
|---|---:|---:|---:|---:|---:|
| Setting 1，同句完整 GT 参考，213 条 | 150k | 4.87805 | 0.56936 | 0.66590 | 0.76250 |
| 同上 | 200k | 6.26577 | 0.56415 | 0.66806 | 0.77299 |
| Setting 2，真实目标台词、跨句参考，115 条 | 150k | 5.75247 | 0.50976 | 0.64048 | 0.74057 |
| 同上 | 200k | 5.57815 | 0.50681 | 0.65412 | 0.73448 |

150k 到 200k 期间，两种协议的 SPKSIM 都上升，AVSync 都下降。Setting 1 还多出 33 个词编辑错误（116 → 149，分母 2,378），Setting 2 的 WER 却略有改善。**建议以跨句参考的 Setting 2 检验实际配音收益，同时完整复报项目历史 Setting 1 的四项指标。** 优先检验提高跨句音色相似度时能否同时改善或保住同步和可懂度。200k 是已有的监督续训对照，训练预算与 RL 另行列出。[Setting 1 原始记录](../实验结果/实验结果总汇.md#L1795) · [Setting 2 原始报告](../../Video-to-Speech-benchmark/reports/setting2_gttext_dubbing.md) · [真实台词协议](SETTING2_DUBBING.md)

起点权重位于共享数据区的 `ckpts/AlignDiT_MMDiT_c2_svae_speaker_adaptive_band_repa_wavlm_base_plus_ctc003_warmup10k30k_40hz_CelebVDub_char/model_150000.pt`。使用本项目配置严格加载 EMA，保留 adaptive band、speaker conditioning、64 维标准化 latent 和配套 Semantic-VAE 1000k EMA decoder。在线策略和冻结参考策略从相同权重出发，后训练新建优化器。[模型与权重说明](ADAPTIVE_BAND_WAVLM_REPA.md) · [EMA 加载与采样配置](src/aligndit/script/eval/infer_celebvdub_semantic_vae_s1.py)

## 2. 一组候选怎样生成

- **训练条件。** 复用共享数据区 `CelebVDub_role_pairs_v1/pairs.jsonl` 的 32,183 对训练片段，沿用目标项目原模型。参考片段提供音频 posterior latent、CAM++ 声纹和参考转录，目标片段提供 video-only 特征、目标台词和视频时长。沿用已有跨句推理入口的文本拼接、补齐、25 Hz 视频到 40 Hz latent 的转换。固定同组的参考 posterior、声纹、文本和时长。目标 GT 音频只供离线奖励计算。配对由声纹和文本自动筛选，存在身份误差；按源视频划分 RL-train 与 RL-dev，再按完整片段 ID 核对参考和目标均无交叉，并排除正式测试视频。RL-dev 只对本轮后训练留出，原 150k 已使用原训练集。[配对来源及抽核](../AlignDiT_mmdit_c2_semantic_vae_direct_speaker_embedding_adaptive_band_repa_wavlm_base_plus_celeb_role_conditioned/CELEB_ROLE_CONDITIONING.md#L5) · [条件拼接](src/aligndit/script/eval/infer_celebvdub_grid_reference.py#L37)
- **组采样。** 采样阶段冻结当前策略快照。每个条件生成 $G$ 条，沿用 Euler/EPSS、32 NFE、sway = −1、文本/视频 CFG = 5/2。用运行 seed、轮次、条件 ID 和候选序号生成独立可复现的高斯初值。当前采样器会在 batch 内逐项重新设置同一个标量 seed，直接复制条件并传同一个 seed 会得到重复候选。首个自检同时验证同 seed 可复现、不同 seed 的端点确实有差异。[ODE、CFG 与初噪实现](src/aligndit/model/cfm_vt.py#L190)
- **端点与波形。** 保存停止梯度的标准化 ODE 最终状态及条件、seed、参考长度 $P$、目标长度 $T$ 和有效掩码。实现会在积分完成后把输出的参考区覆回真实参考；重加噪使用覆写前的完整最终状态，可保留原有序列上下文。显式的参考条件始终传入真实参考 latent。只取目标区 $[P,P+T)$ 反标准化、解码并裁到目标视频对应的采样点数，得到评分用的 16 kHz 波形。AWM 同样只在该目标区计分；为长文本额外补出的尾帧也排除。中间 ODE 轨迹可在取出终点后释放。[终点覆写](src/aligndit/model/cfm_vt.py#L246) · [目标裁剪和解码](src/aligndit/script/eval/infer_celebvdub_setting2.py#L264)

## 3. 多目标奖励怎样归一化

首版直接优化项目的四个报告指标，使每个奖励都有明确的信号源和对应的评测量。权重先取 $1:1:1:1$，在 RL-dev 检查组内排序后再决定是否调整。FlowTTS-GRPO 原有的音色、ASR、DNSMOS 三项权重针对 TTS；这里借用其归一化顺序。自然度用盲听或 DNSMOS 作独立观察项。[FlowTTS-GRPO §2.3–2.4](https://arxiv.org/abs/2606.23190) · [本地公式 (12)](../../papers/rl/必看_FlowTTS-GRPO_2606.23190/auto/必看_FlowTTS-GRPO_2606.23190.md#L165)

| 奖励，均为越大越好 | 每条生成候选的定义 | 项目特有的注意点 |
|---|---|---|
| $r_\mathrm{text}$ | $1-(S+D+I)/N$，用冻结英文 ASR 对目标波形转录，与目标台词比较 | 沿用现有文本清洗。WER 在训练中用比例，插入过多时奖励可为负。记录同组 WER 全平比例；正式报告用 corpus WER |
| $r_\mathrm{sync}$ | 对同一目标嘴部视频，分别提取“视频 + 生成音频”和“视频 + 目标 GT 音频”的 AV-HuBERT 联合特征，在对应有效帧算余弦后取均值 | GT 联合特征可离线缓存；每个候选需重新提取生成侧特征。用音频平移核验得分对错位是否敏感 |
| $r_\mathrm{spk}$ | 生成音频和跨句参考音频的 WavLM-Large + ECAPA 声纹余弦 | 固定同组参考。CAM++ 是输入声纹，奖励沿用项目的另一套说话人模型 |
| $r_\mathrm{emo}$ | 生成音频和目标 GT 的 emotion2vec+ 分类分数向量余弦 | 使用项目评测所取的分类分数向量。跨句参考可能表达另一种情绪，情感目标取自目标片段 |

**训练侧的实际依赖是 AVSync。** 当前数据目录中的 `CelebVDub/video_mouth` 和 `CelebVDub/avhubert_feat` 只包含 test，train 有原始视频。先处理先导子集的嘴部裁剪和 GT 联合特征，验证音画长度与原评测器逐条一致，再扩展训练缓存。缓存固定参考声纹、目标情感向量和 GT 联合特征，生成侧四项均使用当前候选。40 Hz 的模型输入是 video-only 特征，缺少计算上述联合余弦所需的音频信息。[评测器](../../Video-to-Speech-benchmark/scripts/evaluate_setting2.py#L117) · [AV-HuBERT 特征提取](../../Video-to-Speech-benchmark/scripts/extract_setting2_avsync.sh)

设一次完整 rollout 有 $B$ 个条件，每个条件生成 $G$ 个候选，各项奖励以 $k$ 标记。

1. 汇总各卡上全部有效候选，为每项奖励估计当前批次标准差 $\sigma_k$，按原文直接缩放并加权，$R_{bg}=\sum_k \lambda_k\,r_{bgk}/\max(\sigma_k,\epsilon_k)$。此处不用逐条件减均值。某指标在全批恒定时，该项不参与本批排序。
2. 在**同一条件**内对融合分数计算 $A_{bg}=(R_{bg}-\overline R_b)/\max(\operatorname{std}_g R_{bg},\epsilon_A)$，保留符号并停止梯度。融合分数全平的组不给策略梯度；接近数值噪声的组按先导确定的容差处理。标准差按样本总体口径计算；跨卡拆组时用全局条件 ID 恢复完整组。阈值、无效组数和各项覆盖率均记录。[FlowTTS-GRPO 公式 (9)](../../papers/rl/必看_FlowTTS-GRPO_2606.23190/auto/必看_FlowTTS-GRPO_2606.23190.md#L122)

**两种归一化为何可能给出不同排序？** 忽略数值下限，令 $s_{bk}$ 为条件 $b$ 内该指标的标准差，$z_{bgk}$ 为该指标的组内标准分。则融合分数减组均值恰为 $R_{bg}-\bar R_b=\sum_k\lambda_k(s_{bk}/\sigma_k)z_{bgk}$，组内全平的项记作零。关键差异在系数 $s_{bk}/\sigma_k$。同一句中几条配音的音色几乎相同，它对排序的影响就较小；若口型同步差距明显，同步更容易影响排序。RL-Dubber 的逐项组内标准化会把两项的非零组内波动都缩放到相近尺度。批方差也可能被视频之间的差异主导，压低本来有用的组内信号，因此这个选择需要消融来检验。先导阶段记录各项的**平均组内方差 / 全批方差**、移除单项奖励后的候选对排序翻转率，以及 SPKSIM 与 AVSync 的组内排序冲突。出现评分服务错误时修复并补评完整组；真实漏读、静音等生成失败另记为失败候选，预先规定其低分，避免只对成功输出训练。

## 4. AWM 怎样更新 AlignDiT

令 $y_i$ 为采样策略产生的第 $i$ 个候选终点，$M_i$ 为上文定义的真实目标帧掩码。对每个端点抽 $K$ 组新的 $s\sim U(0,1)$、$\epsilon\sim\mathcal N(0,I)$，与 rollout 初噪独立。**AlignDiT 的时间从噪声走向数据**，因此

$$
x_s=(1-s)\epsilon+s\,y_i,\qquad u_i=y_i-\epsilon .
$$

首版 rollout 保留现有 CFG，匹配阶段依 AWM 使用完整条件的单分支速度 $v_\theta(x_s,s,c_i)$，固定模态和掩码。这样可在 CFG 生成的端点上计算前向代理，省去匹配阶段的三分支开销。在线模型与参考模型都使用同一分支、同一 $s,\epsilon,x_s,M_i$。以 eval 模式保留推理时的 block mask，在线模型显式开启梯度；匹配前向关闭推理缓存和随机条件 dropout。原监督 forward 会随机选 infill 区域并把整个 batch 的 MSE 化成一个标量，应直接从逐帧速度计算每条候选的损失。[本项目时间与 loss 定义](src/aligndit/model/cfm_vt.py#L310) · [MM-DiT 的 mask 行为](src/aligndit/model/backbone/dit_vt_mm.py#L915) · [AWM 原文 §3](https://proceedings.mlr.press/v306/xue26c.html)

记 $\langle\cdot\rangle_{M_i}$ 为在单条候选的有效目标帧和 64 个通道上取均值。先导采用均匀时间权重 $w(s)=1$，计算

$$
\ell_{\theta,i}=\frac1K\sum_{k=1}^{K}
 \left\langle \big(v_\theta(x_{s_k},s_k,c_i)-u_{ik}\big)^2\right\rangle_{M_i},
\qquad
d_{\mathrm{ref},i}=\frac1K\sum_{k=1}^{K}
 \left\langle \big(v_\theta-v_{\mathrm{150k}}\big)^2\right\rangle_{M_i}.
$$

**首版每轮采样只做一次 optimizer step。** 在整轮有效批上平均，允许用微批累积梯度，全部反传完成后统一更新并重新采样。该 on-policy 设置下，AWM 的一步策略梯度等价于最小化

$$
\mathcal L=\operatorname{mean}_i\!\left[\operatorname{stopgrad}(A_i)\,\ell_{\theta,i}\right]
       +\beta\,\operatorname{mean}_i[d_{\mathrm{ref},i}].
$$

正优势使策略更贴近该候选的目标速度，负优势使其远离低分候选。冻结的 150k 速度场持续约束更新幅度，$d_{\mathrm{ref}}$ 是速度偏离代理。首版更新生成速度场相关的 MM-DiT 参数（含 adaptive band 及 speaker conditioning），冻结 VAE、奖励器和监督专用 REPA/CTC 头；原模型已学到的 REPA 表征由初始权重继承。GT 音频既不作生成端点，也不参与该代理目标。

若后续要在同一批候选上做多次 optimizer step，则在采样时的旧策略下为相同的重加噪样本保存 $\ell_{\mathrm{old},i}$。取 $\rho_i=\exp(\ell_{\mathrm{old},i}-\ell_{\theta,i})$，用 $-\operatorname{mean}_i\min(\rho_i A_i,\operatorname{clip}(\rho_i,1-\delta,1+\delta) A_i)$ 替换策略项。旧策略在本轮固定，150k 参考策略在整个实验固定。这里采用对 $K$ 个误差先求均值再指数化的 FM 分数比，属于端点似然的代理。严格单步时，更新前新旧策略相同，$\rho_i=1$，裁剪没有作用。发布代码支持多种归约和误差权重，首版以上述论文基础式为准。[AWM 公式 (14)–(17)](<../../papers/rl/ICML206_AWM_Advantage Weighted Matching- Aligning RL with Pretraining in Diffusion Models/auto/ICML206_AWM_Advantage Weighted Matching- Aligning RL with Pretraining in Diffusion Models.md#L221>) · [实现中的两种归约](../../papers_codes/RL/advantage_weighted_matching/advantage_weighted_matching/scripts/train_sd3_awm.py#L1517)

## 5. 实验顺序与判定

| 阶段 | 建议起点 | 据此做什么决定 |
|---|---|---|
| 冻结 150k，检查奖励是否有信号 | 从训练配对按时长抽 128 个条件，$G=8$；先完成对应视频缓存。比较固定首个候选、按同一融合奖励选出的 best-of-8，另列各单项 oracle | 检查各项组内方差、WER 并列率、排序冲突和听感。时间平移同一音频、替换成不同参考声纹应分别拉低同步和音色得分。用未参与选优的同步测量和盲听验证共同选出的最佳候选。若候选重复、评分对错位无响应或改善仅出现在各项各选一条的 oracle，先修采样或奖励 |
| AWM 小试 | 每轮全局 $B=8,G=4$（32 个端点），每个端点 $K=2$，独立的新优化器 AdamW，学习率 $10^{-6}$、$\beta=0.1$、梯度裁剪 1.0；先做 200 轮，每 50 轮在固定 RL-dev 条件和种子上单次生成 | 对比 150k 的单样本四指标、自然度、参考速度偏离和梯度范数。如 dev 退化且偏离增大，降低 LR 或提高 $\beta$；若梯度存在但单样本变化小，用同一预算比较 $K=4$ 或 $G=8$。记录 rollout、解码、各奖励器及更新的耗时和峰值显存 |
| 扩展与正式评测 | 优先扩展训练条件覆盖，再按 dev 学习曲线延长更新。锁定权重、训练预算和选模规则后，使用原评测入口与原固定 seed 单次生成 | 完整报告 S1 的 213 条、S2 的 115 条/83 个独立参考，列四项绝对值及相对 150k、200k 的差值。WER 汇总词编辑数，另三项按样本均值；以源视频分组做配对 bootstrap 区间，有条件时重复训练种子 |

建议在 RL-dev 预先规定可接受的 WER、AVSync、EMOSIM 退化幅度，用基线多 seed 波动和实际可接受差值共同确定。在满足这些约束的 checkpoint 中选 SPKSIM 较高者，同时报告四项变化。若希望主张“四项同时提升”，须分别展示四项同向的单样本结果和不确定性。训练与正式评测共用评分器时，再用未参与训练的 SyncNet 零偏移距离及小规模盲听，检查真实同步、音色和自然度。best-of-$G$ 仅量化初始模型的可选空间，单列于诊断表。[项目独立 SyncNet 评测说明](../AGENTS.md)

### 最小消融

| 对照 | 可回答的问题 |
|---|---|
| 150k、历史 200k；再从 150k 做相同配对、相近 GPU 小时的监督续训 | 排除换用跨句配对和额外训练本身带来的收益；历史 200k 单列 |
| AWM + 原始四奖励加权 vs. AWM + FlowTTS 归一化 | 固定数据、原始奖励、权重、$G$、$K$、更新数和采样预算，检验按批次缩放是否改善单样本四指标的权衡 |
| 同一 AWM + 逐指标组内标准化、融合后全批标准化，保留有符号优势 | 只更换标准化顺序，检验容易读对的句子或组内近常量指标是否被放大。按句长、WER 全平组和说话人筛选置信度分层 |
| 同一归一化的 AWM vs. 只学习组内最高分候选的 FM | 检验利用全组的有符号优势能否超过挑选高分端点。首轮共享 150k 候选，随后各自用当轮策略在线生成，保持条件、随机种子表和候选预算一致，报告模型更新数和 GPU 小时 |
| 若需直接比较 RL-Dubber 的更新目标，在相同骨干和奖励下换为 DiffusionNFT | 只做算法组件对照时，把优势到 $[0,1]$ 的映射、正负速度分支及参考约束逐项注明。完整复现其组合时，另列整套方法对照 |

## 6. 与已有工作的界限

FlowTTS-GRPO 给出了上述按批次缩放奖励、再算组内优势的方法，其策略更新依赖随机轨迹。AWM 则从生成终点重新加噪，用带符号优势优化匹配损失。RL-Dubber 已经在配音中使用 ODE rollout 和四项奖励；其论文先按条件对每一项奖励标准化，融合后再全批标准化并映射到 $[0,1]$，用 DiffusionNFT 构造正负速度分支，并按 WER/AVSync 阈值触发参考约束。GA-AF-FlowSE 的语音端点处理、按条件管理随机数和微批累积可供工程参考；它的 AdvantageFlow 采用另一套回归目标，GA-AF 还依奖励梯度方向动态调整各项贡献。[RL-Dubber §3.2–3.4](../../papers/rl/RL-Dubber/auto/RL-Dubber.md#L156) · [GA-AF-FlowSE 方法说明](../../papers_codes/RL/GA-AF-FlowSE/README.md) · [AdvantageFlow 训练实现](../../papers_codes/RL/GA-AF-FlowSE/rl/af/advantage_flow.py#L362)

本项目可以检验的研究问题是，**跨句参考配音中，按整个批次估计奖励尺度，是否能让同一视频下有意义的候选差异进入优势，进而通过目标帧上的 AWM 转化为单次生成的收益？** 如果收益只见于候选筛选、单一奖励器或换用跨句配对后的监督续训，结论就应限于对应因素。只有归一化、更新目标和独立同步/听感检验的对照都支持时，再将其写成实证贡献。
