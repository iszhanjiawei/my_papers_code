# Frame-to-text attention on CelebV-Dub

The two figures use the same cross-speaker test pairs and checkpoints as the
CelebV-Dub comparison in the ACL manuscript. The model code and the recorded
test outputs remain unchanged. The 213 pairs are the units of comparison.

## Redraw from the figure data

The analysis archive includes `source/` and the scripts in this directory.
In that archive, run the command below with Python, NumPy and Matplotlib.
The paper used Python 3.10.12, NumPy 2.2.6 and Matplotlib 3.10.9.

```bash
python plot.py source figure
```

This writes PDF, editable SVG and 600 dpi PNG files for both figures. The
paper uses the two PDFs at the ACL text width of 160 mm. Heatmaps use
native frame times, nearest-neighbor rendering and a shared square-root
scale across the models in each figure. The main panels span 0–25 percent,
and the appendix panels span 0–55 percent. The close-ups cover the last
word of the reference and the first word of the script within 500 ms of
either side of the transition. Each ring marks the highest attention
weight for that letter over the full clip, located at the frame center.
The two systems have different frame rates, so the horizontal axis shows time.

## Recompute from the original evaluation

Use the original model environment, including CUDA, PyTorch and SoundFile.
Set `RUN` to the v4 evaluation directory containing the recorded scripts,
receipts and WAVs for both systems. Set `MANIFEST` to the corresponding
Setting 2 inference JSONL and `WORK` to a writable work directory. Use
absolute paths and the evaluation workspace layout. The recorded projects,
models, decoders, input features and manifests must still be accessible.
Keep temporary and cache directories on persistent storage.

```bash
python -u extract.py "$RUN" "$WORK/raw" aligndit
python -u extract.py "$RUN" "$WORK/raw" ours
python summarize.py "$WORK/raw" "$WORK/source" "$MANIFEST"
python plot.py "$WORK/source" "$WORK/figure"
```

Each extraction runs one model per process. The default traverses the
original manifest in order. A separate process can take a disjoint subset
with `--shard i --shards n`, starting at zero. The observers reuse the
fully conditioned branch. They read the projected queries, keys and
masks, reconstruct softmax probabilities in float32 and return the
original attention outputs to the sampler. If a replay differs, check the
environment and rerun in manifest order. Summarization checks waveform
hashes, clip identities, geometry and independent sums over the 32 steps.
Run Python with assertions enabled.

## Reading the source data

- `clips.csv` contains one row per pair in manifest order. Prefixes
  `aligndit_` and `ours_` denote AlignDiT (100,000 updates, 100 Hz) and
  JointDub (150,000 supervised updates, 40 Hz). Both use EMA and seed 0.
  Fractions are stored on a 0–1 scale.
- `target_to_ref_200` measures reference text attention in the first 200 ms
  of the target. `ref_to_target_200` measures target text attention in the
  final 200 ms of the reference. Average native probabilities across steps,
  heads and blocks 1–12 before normalizing each frame over the two transcripts.
  The two inserted separators are always removed. The `_spaces` and `_other`
  components sum to the original share. The `_nonspace` calculation excludes
  spaces from both transcripts and renormalizes each frame.
- `_100` uses a shorter window. `_18` includes the six extra AlignDiT blocks
  using stored half-precision head means. `_first` and `_last` use the first
  and last 16 solver steps. Temporal peaks for individual characters use
  the full map and score non-space characters only.
- `summary.json` gives equally weighted clip means and paired differences
  (JointDub minus AlignDiT). Optional 95% percentile intervals resample
  the 33 target videos as clusters, keeping pairs together, 10,000 times
  with seed 20261227. These intervals omit uncertainty across training
  seeds and shared references. The aggregate percentages are descriptive means.
- `reference_share.npy` holds the reference share for 213 clips × 2 models
  × 8 consecutive 50 ms bins from −200 ms to +200 ms, in the same order.
- `example.npz` contains the two maps for the transition from *have* to
  *mark* at manifest index 82 (zero-based). We use this clip to illustrate
  target letters peaking before the frame boundary in AlignDiT. The paired
  counts over all clips and signed offsets for the four letters are in
  `summary.json` under `first_target_pairs` and `letter_peaks_ms`.
- `p10.npz`, `p50.npz` and
  `p90.npz` contain the nearest observed ranks of the paired difference
  in `target_to_ref_200`. Each array is frames × characters. Prefix length
  and frame rate locate time zero, and `reference_chars` locates the text
  boundary.

Alignment is implicit in both systems. AlignDiT has a dedicated
audiovisual-to-text softmax. JointDub uses the speech-to-text slice of
joint attention. The comparison concerns the distribution **within text**.
The word-space and reference-length checks are exploratory. Attention alone
cannot identify a causal mechanism or establish that a word was spoken.
