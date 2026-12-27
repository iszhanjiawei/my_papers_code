# Mel-spectrogram comparison on CelebV-Dub

The paper compares the original soundtrack (GT) and six dubs of the same
video. The outputs come from the cross-speaker evaluation used in Table 1.
GT is the original target audio. All systems use the same script, silent
video and reference recording from another video.

## Redraw the single-column figure

From the unpacked analysis archive, run the following with NumPy and
Matplotlib.

~~~bash
python plot.py source figure
~~~

The outputs are a 77 mm PDF with embedded TrueType text, an editable SVG,
a 600 dpi PNG and a CSV for the marked regions. The archive contains
the seven plotted matrices, energy contours and five video stills in
**source/example.npz**. It also includes results for each test clip in
**source/clips.csv**, plus run identifiers, means, medians and counts in
**source/summary.json**. The six entries in each summary vector follow the
model order in the figure, excluding GT.

## Recompute from the original evaluation

Run from the paper directory with access to the evaluation WAVs and
the dataset paths recorded in the manifests. For a relocated filesystem,
mount the media at the paths recorded there.

~~~bash
base="${ROOT_PREFIX:-}/zjw524"
run="$base/projects/alignDiT_idea6/celebvdub_eval/results_v4/run_20261224_200336"
manifest="$base/datasets/CelebV-Dub/test_sets/v4/setting2/inference.jsonl"
work="$PWD/build/mel"
export TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache" MPLCONFIGDIR="$work/cache/mpl"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"
python -u figures/mel/evaluate.py "$run" "$manifest" "$work/source"
python -u figures/mel/plot.py "$work/source" "$work/figure" --manifest "$manifest" --atlas
~~~

The environment used Python 3.10.12, NumPy 2.2.6, SciPy 1.15.3,
SoundFile 0.13.1, librosa 0.9.2, Matplotlib 3.10.9 and OpenCV 4.13.0.
Use a standard Python interpreter with assertions enabled. The full
run writes **maps.npz** to the source directory. It contains the arrays
for all clips in manifest order, with zero-based indices. The plotter
writes **example.npz** and **CelebV-Dub-Mel-atlas.pdf** to the figure
directory. Atlas page 1 corresponds to index 000. Page 204 reproduces
the seven spectrograms in the paper without annotations.

## Measurements and scope

Each row uses 16 kHz mono PCM16. The evaluator checks 213 matched sets
of seven WAVs against the full target IDs, reference IDs and SHA-256
receipts. It excludes recorded right padding and truncates all seven
signals to a common whole number of 10 ms bins, without moving the
starting point. It does not stretch, realign or filter the recordings.

A periodic Hann window of 640 samples advances by 160 samples with
reflection at both edges. Centers lie at 5, 15, 25 ms and so on.
Use the squared magnitude of a 640-point FFT and 80 area-normalized
Slaney Mel filters over 0–8 kHz. Each map uses decibels relative to
its strongest time-frequency cell, with a floor of −80 dB. The same
linear color scale applies to all seven rows. Frequency increases
upward. The dB value under each model name is the mean absolute
difference from GT over the entire grid.

For the energy contour, sum linear Mel powers across bands before
converting to dB relative to the peak frame in that recording. Apply
the same −80 dB floor. Compute each model's Pearson correlation with
the GT contour at zero lag. Average each statistic over the 213 clips
with equal weight. These comparisons are descriptive. Differences in
speaker timbre and background sound can affect spectral error.

## Example and annotations

The paper shows manifest index 203, target **test/-_zyvfId578/1_0_3**.
After comparing the full set, we chose a short example with two clear
pauses and a visible harmonic contour between them. It is the shortest
of the 20 examples in which GT has at least two internal runs of at
least 25 frames at or below −30 dB on the energy contour. Runs touching
either end of the clip do not qualify. Five video frames are sampled
at the midpoints of five equal time spans. They show the full frame.

The pink outlines span both GT intervals, [0.71, 0.97) and [2.46, 2.81)
seconds. For each row, **regions.csv** records the number of quiet
frames in each interval and the boundaries of the longest overlapping
quiet run, if present. White outlines mark a manually chosen range
from 1.50 to 2.10 seconds over the lowest 30 bands, identical in all
rows. All region boundaries are half-open. The local MAEs describe
this example only. The summary statistics use the entire common
duration of each clip, including speech and quiet intervals.
