# VoxDub Cross Speaker Short A/B

The two runs initialize from the same VoxDub MMDiT 150k EMA. Each gets 1,000 updates, 8 short cross-speaker prompts per update and 4 new 32-NFE candidates per prompt. Training uses the bounded CTC adjustment only on exact full-group WER ties, plus the four shared rewards. Both runs use the original pair checks on the PCM, latent and mouth clocks, distinct videos and two speaker similarity checks. Speaker identity is inferred from those checks.

## Screening

All candidate selection uses train. The paired pilot matches 64 ordinary and 64 naturally repeated targets from 128 sources across four duration strata. It checks the original speech with the same Whisper model. The repeat detector considers adjacent spans of 1–5 words. No transcript or video is synthesized for the pilot. The pilot and miner draw noise from seed namespaces separate from training. WER is reduced from word counts across the corpus. A higher rate of within-group disagreements alone does not establish better final intelligibility.

Run at the snapshot root with its normal Python environment. The example is sequential to limit memory use. The pilot scorer can follow the generator on the other GPU with its default WAV wait. Keep WavLM extraction separate from other work on the same GPU. Use independent terminal sessions via setsid for sustained runs.

```bash
source env.sh
env_dir="${ROOT_PREFIX}/zjw524/ENTER/envs/aligndit"
python_bin="$env_dir/bin/python"
libs="$env_dir/lib/python3.10/site-packages/nvidia"
export LD_LIBRARY_PATH="$libs/cublas/lib:$libs/cudnn/lib:${LD_LIBRARY_PATH:-}"
export PATH="$env_dir/bin:$PATH" PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p logs
for stage in generate gt score summarize; do
    "$python_bin" -u -B scripts/probe_hard_pairs.py "$stage" || break
done
"$python_bin" -u -B scripts/build_hard_pairs.py --extract
"$python_bin" -u -B scripts/build_hard_pairs.py --prepare
"$python_bin" -u -B scripts/probe_hard_pairs.py gt-repeat --output runs/grpo_awm/cache_hard
CUDA_VISIBLE_DEVICES=0,1 "$python_bin" -u -B scripts/mine_unstable.py --limit 8 --workers 2 --quota 1600 --verify-batch
```

Review `runs/grpo_awm/pilot_hard_train_v1/summary.json`, the GT-clean subgroup and the single vs batch check. The initial mining pool contains 10,663 training targets outside A without adjacent repetitions. Historical training errors influence search order only. An unstable group requires zero word errors on the original speech and at least one correct and one erroneous candidate in the same four-way draw. Groups with more than 50% WER on any candidate are excluded from that draw. Only A/B screening tiers qualify. All-wrong and tied candidates cannot fill the instability quota.

The miner appends in deterministic inventory order with a single writer. Each device runs one isolated 150k EMA policy and Whisper process. If the first pass falls short, eligible GT-clean ties and bounded all-wrong disagreements get another draw with independent noise, holding the reference fixed. The new draw must meet the full acceptance criterion on its own. Count each target and reference once. A shortfall blocks B if the eligible search is exhausted or two successive passes add nothing. The miner can extend the original quota from 800 to 1,600 with identical checkpoint, ASR, train manifest, order, seed, NFE and group size. The old protocol is archived and completed scores are verified before resuming.

## Running both arms

The controller starts A and handles dual-GPU mining, including a single-card fallback on memory pressure. Run the following once after preparation. When taking over a running A from an earlier controller, use `--attach-a <trainer-pid>` after the old controller exits. A continues on its own process session. Use `logs/mine_unstable.log` and `runs/grpo_awm/mine_unstable/summary.json` for progress. The latter is refreshed every 50 attempts and at pass boundaries.

```bash
setsid "$python_bin" -u -B scripts/run_short_ab.py >logs/short_ab.log 2>&1 </dev/null &
echo $! >logs/short_ab.pid
```

The controller starts A on physical GPU 0 with rewards on GPU 1. It waits for mining and GT checks before assembling B and starting its policy on physical GPU 1 with rewards on GPU 0. Each trainer writes separate events under `runs/grpo_awm/voxdub_150k_cross_speaker_short{,_hard}/events`. TensorBoard service details are recorded in `logs/tensorboard_voxdub_awm.json`. The controller checks that all four losses are visible. The two run logs and PIDs have the prefix `logs/grpo_awm_voxdub_150k_cross_speaker_short`.

A retains the original 8,000 train pairs. B requires exactly 5,600 ordinary controls (70%), 800 natural repeats (10%) and 1,600 mined cases (20%). Targets and references are unique within each training arm. The builder prefers adjacent repeats with correct GT, then GT-clean repeated bigrams elsewhere in the sentence. It can use one-edit adjacent repeats if necessary. The builder and controller both check exact quotas before starting B. The actual allocation, reference repairs and hashes are in `runs/grpo_awm/cache_hard/voxdub_cross_speaker_short_v1/summary.json`. The two arms match four target duration bins with 2,000 pairs each. The final validation manifest must agree byte for byte. Compare the two sampling policies as a whole. This design does not isolate one kind of hard example.

## Selection and test

Checkpoints are retained every 250 updates. The controller chooses each arm's minimum corpus WER on the same 104 held-out validation pairs (1,739 words), breaking ties at the earlier update. Only then does it run the frozen 200-pair v4 Setting 2 protocol and audit both outputs against the existing 150k EMA baseline. Logs are under `logs/short_ab_*`. The final files are `voxdub_eval/results_v4/cross_speaker_short_ab_dev_best_summary.json` and `cross_speaker_short_ab_dev_best_report.md` relative to the workspace. Neither the v4 test data nor the old Mixed arm participate in mining or weight selection.
