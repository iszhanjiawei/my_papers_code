# Mel-spectrograms on VoxDub-EN-80h

This two-column figure uses the same cross-speaker evaluation as Table 2.
Each row shows one target video, its original soundtrack (GT) and six dubs.
The seven spectrograms share a time axis within each row. Time runs from
left to right and the time labels refer to the start of the original clip.
GT, JointDub and AlignDiT occupy adjacent columns for direct comparison.
The stored arrays retain the model order in Table 2.

## Examples

| Panel | Manifest index | Target ID | Excerpt | Highlight |
| --- | --- | --- | --- | --- |
| (a) | 158 | test/ankijBUHM1A/S00037 | 5.00–6.50 s | 5.40–6.02 s, lowest 38 Mel bands |
| (b) | 002 | test/BwhDdXFnUho/S00012 | 2.20–3.70 s | 2.70–3.15 s, all bands |

We selected two examples after inspecting all 200 targets. We looked for
clips where JointDub matched the timing and local structure of GT, with
few transcription errors in HPMDubbing. The examples illustrate two
specific features and do not establish a ranking for the test set.

The white boxes show two groups of harmonics. The green boxes span the
quiet interval in GT. The marked range is identical for every method.
Each excerpt lasts 1.5 seconds. The four frames in its video grid follow
reading order, from left to right and then top to bottom. Each is the full
frame at the midpoint of one quarter of the displayed interval.
Indices start at zero. Intervals include the start and exclude the end.

## Redraw from the analysis archive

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

## Recompute from the recorded WAVs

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

## Signal processing

The evaluator verifies all 1,400 mono PCM16 WAVs at 16 kHz against their
recorded digests. It compares the inference inputs with the matching fields
in the evaluation manifest, which supplies GT. It removes reported trailing
zero padding, then keeps the common whole number of 10 ms bins across
all seven recordings. There is no time shifting or warping.

The spectrogram uses a 40 ms periodic Hann window with a 10 ms hop,
reflection at both ends, a 640-point FFT and 80 Slaney Mel filters from
0 to 8 kHz. Power is expressed in dB relative to each full recording's
strongest time-frequency cell. All panels use the same inferno color scale
from −65 to 0 dB. The display clips values below −65 dB. The arrays used
for diagnostics retain values down to −80 dB.

The private comparison files include mean absolute log-Mel differences
and zero-lag Pearson correlations of energy contours over the common
duration. For the contour, sum linear Mel power over bands before taking
dB relative to the peak frame. Each target receives equal weight. These
diagnostics help inspect candidate examples. The paper describes only the
visible features in the marked regions.
