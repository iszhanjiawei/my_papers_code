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
CUDA_VISIBLE_DEVICES=1 "$python_bin" -u -B scripts/mine_unstable.py --limit 8 --verify-batch
```

Review `runs/grpo_awm/pilot_hard_train_v1/summary.json`, the GT-clean subgroup and the single vs batch check before committing compute to training. The miner screens up to 10,663 non-adjacent-repeat targets outside A. Historical training errors affect search order only. Fresh GT must have zero edits. Admit A/B tiers with a perfect candidate and a different one, excluding severe outliers. If all candidates have been screened, bounded nonzero disagreements (tier C) may supplement the quota. Search terminates at 800 unique A/B tier references or pool exhaustion. The miner appends per-pair counts and can resume on the same frozen inventory.

## Running both arms

```bash
setsid env CUDA_VISIBLE_DEVICES=1 "$python_bin" -u -B scripts/mine_unstable.py --verify-batch \
    >logs/mine_unstable.log 2>&1 </dev/null &
echo $! >logs/mine_unstable.pid
setsid "$python_bin" -u -B scripts/run_short_ab.py >logs/short_ab.log 2>&1 </dev/null &
echo $! >logs/short_ab.pid
```

The controller starts A on physical GPU 0 with rewards on GPU 1. It waits for mining and GT checks before assembling B and starting its policy on physical GPU 1 with rewards on GPU 0. Each trainer writes separate events under `runs/grpo_awm/voxdub_150k_cross_speaker_short{,_hard}/events`. TensorBoard service details are recorded in `logs/tensorboard_voxdub_awm.json`. The controller checks that all four losses are visible. The two run logs and PIDs have the prefix `logs/grpo_awm_voxdub_150k_cross_speaker_short`.

A retains the original 8,000 train pairs. B targets 6,400 ordinary controls, 800 natural repeats and 800 mined cases. Targets and references are unique within each training arm. The builder prefers adjacent repeats with correct GT, then GT-clean repeated bigrams elsewhere in the sentence. It can use one-edit adjacent repeats if necessary. A mining shortfall is filled with additional screened repeats or ordinary pairs. The actual allocation, reference repairs and hashes are in `runs/grpo_awm/cache_hard/voxdub_cross_speaker_short_v1/summary.json`. The two arms match four target duration bins with 2,000 pairs each. The final validation manifest must agree byte for byte. Compare the two sampling policies as a whole. This design does not isolate one kind of hard example.

## Selection and test

Checkpoints are retained every 250 updates. The controller chooses each arm's minimum corpus WER on the same 104 held-out validation pairs (1,739 words), breaking ties at the earlier update. Only then does it run the frozen 200-pair v4 Setting 2 protocol and audit both outputs against the existing 150k EMA baseline. Logs are under `logs/short_ab_*`. The final files are `voxdub_eval/results_v4/cross_speaker_short_ab_dev_best_summary.json` and `cross_speaker_short_ab_dev_best_report.md` relative to the workspace. Neither the v4 test data nor the old Mixed arm participate in mining or weight selection.
