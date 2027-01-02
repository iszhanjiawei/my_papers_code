# Frame-to-text attention

The current Figure 3 uses [CrossDub-Bench](CROSSDUB.md). The instructions below reproduce the earlier CelebV-Dub figures.

## Earlier CelebV-Dub figures

The two figures use the same cross-speaker test pairs and checkpoints as the
CelebV-Dub comparison in the ACL manuscript. The model code and the recorded
test outputs remain unchanged. Each aggregate comparison uses all 213 pairs.

## Redraw from the figure data

The analysis archive includes `source/` and the scripts in this directory.
In that archive, run the command below with Python, NumPy and Matplotlib.
The paper used Python 3.10.12, NumPy 2.2.6 and Matplotlib 3.10.9.

```bash
python plot.py source figure
```

This produces PDFs, editable SVGs and PNG previews. The main figure
is one ACL column wide (77 mm, PNG at 1200 dpi). The appendix figure
spans 160 mm (PNG at 600 dpi). Both use nearest-neighbor rendering.

## How to read the attention paths

For each model we fix one head for all 213 clips. For each clip, average
the native text weights over 32 steps. Find the peak text position in each
frame, including the two separator positions. Multiply mean peak weight,
the fraction of all text positions visited and squared positive Pearson
correlation between frame and peak indices. The highest mean score across
clips selects block 12, head 6 for AlignDiT and block 7, head 7 for JointDub
(one-based). This choice does not use the reference boundaries and stays
the same when any one clip is held out.

For the path, exclude the two inserted separators, retain internal spaces
and take each frame's highest-weight text character at every sampling step.
Plot just the most frequent winner, resolving ties in favor of the earlier
index. The linear 0–1 color scale shows its fraction of the 32 steps.
Unplotted cells take the background color. This sparse view shows agreement
among steps. The appendix heatmaps show pooled weights on a square-root
scale of 0–55 percent. No temporal smoothing or alignment fitting is applied.

Both panels use the same CelebV-Dub input, manifest index 69 (zero-based).
We chose this example to illustrate how attention to the reference can
continue into the start of the target. The horizontal guide separates
reference and target characters. The vertical guide marks the start of
the first target frame on each model's own time grid. The orange boxes
span six characters and 200 ms on either side of the intersection.
The lower panels enlarge exactly those cells, using the same linear
color scale as the full paths.

The reference ends with *back* and the target starts with *and*. We
measure the time from the first target frame to the first frame where
the modal character belongs to the target script. The arrows point to
the interval of continued reference attention and to the boundary
crossing. Times describe the attention paths inside the models. The
figure does not measure the acoustic onset of the synthesized word.

- AlignDiT first enters the target frames at index 268 (100 Hz).
  The modal character remains 64 (*k*) for frames 268–270, winning
  32, 26 and 18 of 32 steps. It switches to 65 (*a*) at frame 271,
  30 ms after the frame boundary.
- JointDub (40 Hz) switches from character 64 at frame 106 to character
  65 at frame 107, the first target frame. The two characters win 19 and
  21 of 32 steps on their respective frames.

The two paths have no ties at the switch. If the inserted separators are
included, AlignDiT selects *k* on frames 268–269, *a* on 270 and the two
separators on 271–272 before returning to *a*. JointDub still switches
directly from *k* to *a*. With the separators excluded, selecting the
peak of the mean weights across steps places the AlignDiT switch at
20 ms and the JointDub switch at 0 ms. Appendix E reports paired
measurements across all 213 clips.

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
python paths.py "$WORK/raw" "$WORK/source"
python -u extract.py "$RUN" "$WORK/trace" aligndit --trace-head 12 6
python -u extract.py "$RUN" "$WORK/trace" ours --trace-head 7 7
python paths.py "$WORK/raw" "$WORK/source" --traces "$WORK/trace" --indices 69 69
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
- `head_scores.csv` lists the mean selection score for every head.
- `paths.npz` contains the illustrated heads, manifest indices, clip IDs,
  frame and token boundaries, full per-step weights, per-step winners
  (`top`), modal indices (`path`) and proportions (`share`). Only the raw
  weight arrays include separator columns.
- `top_tokens.npz` stores per-step winners for every clip with keys such
  as `aligndit_061` and `ours_124`. `boundary.csv` gives modal indices and
  proportions on the two frames adjacent to the boundary in each model.
  The pooled temporal peak counts in `summary.json` answer a separate
  question by maximizing over frames for a fixed character.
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
