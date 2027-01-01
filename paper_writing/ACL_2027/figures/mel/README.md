# Figure 4 on CrossDub-Bench

Each column compares a recorded utterance and five dubs of the same video.
The original text and cross-speaker reference come from Setting 2 of the
1,000-pair natural-margin release (v4_margin100_listening1000). The panels
use the same time window within each column, without rescaling the audio.

We inspected the archived Whisper transcripts for all 1,000 targets and
looked for contrasts where the original recording and JointDub matched the
script. We recovered word times for ten candidates (65, 116, 258, 327, 570,
652, 674, 829, 894 and 995). We chose these four for the contrasts in the
table and for label legibility. The examples illustrate individual cases.
Use the full benchmark to compare performance across systems.

| Column | Manifest row (one-based) | Video | Window (s) | What to compare |
| --- | ---: | --- | --- | --- |
| 1 | 674 | FriwRsAz4DA | 0.00–2.50 | Onset of “Wow” and the alternatives “Well” and “While” |
| 2 | 652 | 94F82TEaBGQ | 2.42–4.37 | Different transcriptions of “IMF” |
| 3 | 65 | A7IvS5stFFI | 3.01–4.52 | Repeated “what” and the low-energy interval at 3.71–3.96 s |
| 4 | 894 | 4UE4e6b2qtA | 3.52–5.72 | The name “OpenAI” |

Ours uses the VoxDub + SpeakerVid JointDub variant with 16 candidates
for each of eight prompts per update. We used EMA weights at step 151,000,
after 1,000 RL updates. The baselines are AlignDiT 100k EMA, ProDubber
Stage 2 125k, Speaker2Dubber 100k and StyleDubber 50k, all trained on VoxDub.
The run names and hashes in alignment.json identify the exact recordings
and checkpoints. The figure does not recompute or change Table 3.

## Reading the figure

We computed 80 mel bands from mono 16 kHz PCM with 40 ms Hann windows
and a 10 ms hop. The color limits are −65 to 0 dB relative to each full
recording's peak mel power. Time increases to the right and frequency
increases upward. The timestamps in the headers refer to the input clips.
The dashed boxes mark fixed intervals across the six rows.

We transcribed the complete recordings with faster-whisper large-v3
(English, beam size 5, FP16, word timestamps, no prompt). The code checks
the token sequence against the original WER run before aligning it to
the original GT script. GT itself has zero word edits in these four cases.
We show the corresponding phrase from each track, with punctuation removed.
We position each word at its estimated midpoint and move labels as little
as possible to avoid overlaps. The CSV records the offsets in seconds.
Red words mark substitutions. Red dashes mark words missing from the
transcript. We place a dash between adjacent words as an edit marker.
Whisper can miss an audible word, particularly a repetition.

## Reproduce the current figure

From the ACL paper directory in the persistent workspace, run these commands
using the aligndit environment. The extraction reads the archived WAVs.
It leaves all existing evaluation files unchanged.

~~~bash
root=/zjw524/projects/alignDiT_idea6
results="$root/crossdub_eval/results_v4_margin100_listening1000"
source "$results/scripts/env.sh"
work="$PWD/build/mel-crossdub"
mkdir -p "$work"
CUDA_VISIBLE_DEVICES=2 python -B figures/mel/align_crossdub.py \
  --release "$CROSSDUB_RELEASE" --results "$results" \
  --whisper /zjw524/projects/data/faster-whisper-large-v3 \
  --output "$work/selected.json" 674 652 65 894
python -B figures/mel/plot_crossdub.py "$work/selected.json" "$work/figure"
cp "$work/figure/Mel-Spectrogram.pdf" figures/
~~~

For a CPU redraw, unzip JointDub-Mel-analysis.zip and run this command
inside it. The archive includes the 24 mel arrays, full word timestamps,
displayed edits and source code. It excludes the WAVs and model weights.

~~~bash
python -B plot_crossdub.py figure/alignment.json redraw --maps figure/maps.npz
~~~

The tested versions are Python 3.10, Matplotlib 3.10.9, SciPy 1.15.3,
NumPy 2.2.6, soundfile 0.13.1 and jiwer 3.1.0. Recomputing from the WAVs
also uses librosa 0.9.2 and faster-whisper 0.10.1. Use a separate output
directory for the earlier VoxDub plot described below.

## Previous figure on VoxDub-EN-80h

This two-column figure uses the same cross-speaker evaluation as Table 2.
Each row shows one target video, its original soundtrack (GT) and six dubs.
The seven spectrograms share a time axis within each row. Time runs from
left to right and the time labels refer to the start of the original clip.
GT, JointDub and AlignDiT occupy adjacent columns for direct comparison.
The stored arrays retain the model order in Table 2.

### Examples

| Panel | Manifest index | Target ID | Excerpt | Highlight |
| --- | --- | --- | --- | --- |
| (a) | 158 | test/ankijBUHM1A/S00037 | 5.00–6.50 s | 5.40–6.02 s, lowest 38 Mel bands |
| (b) | 002 | test/BwhDdXFnUho/S00012 | 2.20–3.70 s | 2.70–3.15 s, all bands |

We selected two examples after inspecting all 200 targets. We looked for
clips where JointDub matched the timing and local structure of GT, with
few transcription errors in HPMDubbing. The examples illustrate two
specific features and do not establish a ranking for the test set.

The white boxes show two groups of harmonics. The pink boxes span the
quiet interval in GT. The marked range is identical for every method.
Each excerpt lasts 1.5 seconds. The four frames in its video grid follow
reading order, from left to right and then top to bottom. Each is the full
frame at the midpoint of one quarter of the displayed interval.
Indices start at zero. Intervals include the start and exclude the end.

### Redraw from the analysis archive

Run this command from the unpacked archive with NumPy and Matplotlib.

~~~bash
python plot.py source figure
~~~

The script writes a 160 mm PDF with embedded TrueType text, an editable
SVG and a 600 dpi PNG. The archive includes **source/examples.npz** with
the original full-length arrays for these two clips, sampled video frames
and frame indices. **source/clips.csv** records file hashes, durations,
padding and per-clip measurements. **source/summary.json** specifies the
checkpoints by run directory, manifest hashes and system order.

### Recompute from the recorded WAVs

Run from the ACL paper directory with access to the original evaluation
files. Both manifests and the media paths they reference must be available.

~~~bash
base="${ROOT_PREFIX:-}/zjw524"
run="$base/projects/alignDiT_idea6/voxdub_eval/results_v4"
manifest="$base/datasets/voxdub_80h/test_sets/v4/setting2/inference.jsonl"
work="$PWD/build/voxm"
export TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache" MPLCONFIGDIR="$work/cache/mpl"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"
python -u figures/mel/evaluate.py "$run" "$manifest" "$work/source"
python -u figures/mel/plot.py "$work/source" "$work/figure" --manifest "$manifest" --atlas
~~~

Use Python with assertions enabled. The original environment used Python
3.10.12, NumPy 2.2.6, SciPy 1.15.3, SoundFile 0.13.1, librosa 0.9.2,
Matplotlib 3.10.9 and OpenCV 4.13.0. The optional atlas shows all 200
full clips in manifest order. The paper excerpts come from pages 159 and 3.

### Signal processing

The evaluator verifies all 1,400 mono PCM16 WAVs at 16 kHz against their
recorded digests. It compares the inference inputs with the matching fields
in the evaluation manifest, which supplies GT. It removes reported trailing
zero padding, then keeps the common whole number of 10 ms bins across
all seven recordings. There is no time shifting or warping.

The spectrogram uses a 40 ms periodic Hann window with a 10 ms hop,
reflection at both ends, a 640-point FFT and 80 Slaney Mel filters from
0 to 8 kHz. Power is expressed in dB relative to each full recording's
strongest time-frequency cell. All panels use the same viridis color scale
from −65 to 0 dB. The display clips values below −65 dB. The arrays used
for diagnostics retain values down to −80 dB.

The private comparison files include mean absolute log-Mel differences
and zero-lag Pearson correlations of energy contours over the common
duration. For the contour, sum linear Mel power over bands before taking
dB relative to the peak frame. Each target receives equal weight. These
diagnostics help inspect candidate examples. The paper describes only the
visible features in the marked regions.
