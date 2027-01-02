# CrossDub-Bench by program format

The comparison asks whether the overall ordering of systems persists within the eight estimated program formats. The counts and assignments are those of the benchmark overview. The two JointDub runs use 16 candidates per training condition, eight conditions per update and EMA at 500 or 1,000 updates. Each score uses one existing synthesis per pair. No candidate selection occurs at test time.

## Figure design

The Python quantitative grid pairs two formats per metric. Podcast and Interview focus on reference voice identity in conversation. News and Education focus on script accuracy. Entertainment and Discussion show emotional consistency. Speech and Vlog have the smallest and largest median face heights relative to the frame, so they illustrate synchrony under different framing. In every panel the other two systems are the best two of the four baselines on that metric over the entire benchmark. This selection uses no JointDub score. The full matrix includes unplotted metrics and systems. All bars start at zero. Each metric uses a shared scale across its two formats and both checkpoints. The ACL figure is 160 mm wide, with editable PDF and SVG text, a PNG preview and eight separate vector panels per checkpoint.

## Reproduction

Run these from the paper directory with Python 3.10 or newer, NumPy and Matplotlib. The first step uses the frozen manifests, audio, AV-HuBERT features and score files. It checks the run configs, rehashes the weights, joins on full clip IDs and verifies the script of every utterance. The second step can be run independently on an exported directory containing the aggregate CSV files.

```sh
OPENBLAS_NUM_THREADS=1 python3 figures/formats/aggregate.py --check-weights
python3 figures/formats/plot.py
```

The `--root` option to the first script specifies the evaluation folder. The `--out` option to either script specifies the data and output directory. The default is `build/format-results`. The separate figure asset for the manuscript is copied from the 500-update export. The Word Error Rate (WER) uses integer Levenshtein distance between the archived normalized script and Whisper tokens, summed over clips and divided by the number of script words. The other three scores are arithmetic means across clips. All aggregate scores are on a percentage scale. The clip file keeps the raw similarities and word counts.

Intervals are the 2.5th and 97.5th percentiles of 10,000 resamples of target channels within each format, drawing as many channels as observed with replacement and retaining every clip of each selected channel. All systems use the same draw. The overall bootstrap resamples channels across the complete test set. The paired change is the score at 1,000 updates minus the score at 500. These intervals describe sensitivity to the target-channel mix. They do not measure training-seed variability or account for repeated reference voices across channels. No hypothesis tests or corrections were applied. Format labels are estimates and channel composition varies substantially. The results are descriptive.

The main appendix uses 500 RL updates. The companion outputs use 1,000 updates with identical baseline checkpoints, panel assignments, resamples and scales. The ProDubber run is stage 2 at 50k throughout the format analysis. The earlier qualitative spectrograms use another ProDubber checkpoint. The summary is independent of the author-supplied main comparison. Per-format numbers must be recombined with clip weights for similarities and script-word weights for WER.

To rebuild the numerical table after aggregation, run `python3 figures/formats/table.py`. It exports one TeX table for each JointDub checkpoint. In the analysis bundle, run `python3 plot.py --out .` and `python3 table.py --out .` from the unpacked root. Run `python3 make_workbook.py` there with openpyxl for the spreadsheet. The PDF and SVG are the editable publication assets. The 160 mm width is intentional for the full ACL text block.
