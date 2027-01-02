# Figure 3 · Frame-to-text attention on CrossDub-Bench

The figure shows **one selected example** of a timing difference. It cannot establish a population effect or measure the acoustic onset of a word.

## Read the plot

Both models received pair #0036 (one-based) from the frozen 1,000-pair CrossDub-Bench v4 Setting 2 manifest. The target is `test/QIr_eNVtJ58/S00149`. Its reference is `test/z8oRVYE21_s/R010560_042560`. The ending “event” and the start of “one” make the junction easy to read.

| Model trained on VoxDub-EN-80h | EMA update | Block / head | Reference frames | Last reference character → first space |
|---|---:|---:|---:|---:|
| AlignDiT | 100,000 | 7 / 8 | 200 at 100 Hz | −50 ms |
| JointDub, 16 candidates per prompt and 500 RL updates | 150,500 | 7 / 2 | 80 at 40 Hz | 0 ms |

The dashed lines mark the two ends of the reference, in frames and in characters. The vertical line lies on the left edge of the first target frame. The horizontal line lies just after the last reference letter, before **two actual separator spaces** supplied to both tokenizers. In the insets, ␣ denotes a space. The first target letter `o` is two rows above the first space. It first wins at +230 ms in AlignDiT and +200 ms in JointDub. AlignDiT returns to the first space at +240 ms and to `o` at +250 ms. The early shift in the figure refers specifically to leaving the reference transcript.

In the fully conditioned branch we read the audio queries against the text keys. For JointDub we retain the text slice of the native softmax over all keys. For each frame, find the highest-weight text token separately at each of 32 sampling steps. Plot the most frequent winner, breaking ties by smaller token index. Color is its vote count divided by 32. The background masks other tokens. The lower panels show the central ±350 ms and ten token rows from the same arrays. No fitting, smoothing, interpolation of token paths, time shift or gap filling is applied.

## Selection and checks

1. Calibrate one head per model on manifest rows 985–1000, apart from the example search. For each head, average the native weights over the steps. Multiply the mean peak weight by token coverage and the squared positive part of the Pearson correlation between frame and peak-token indices. Maximize the mean score across the 16 clips. Both winners remain unchanged when any one calibration clip is omitted. This criterion uses neither boundary location nor direction of the shift.
2. Screen rows 1–96, then 104 additional rows outside calibration where the sum of reference trailing and target leading low-energy intervals is at most 270 ms. The second pass favors short pauses. The 200 pairs are a search pool, not a random sample for inference. All replays use the original input features, seed 0, 32 Euler steps, EPSS, sway −1, and text/video guidance 5/2. We compare both WAV hashes with the frozen releases. Of 200 pairs, 197 match byte for byte on both models. Exclude #0001, #0002 and #0163 from selection because JointDub replays differed.
3. In ±200 ms, require both paths to stay within six rows on either side and advance by zero or one character per frame. Require AlignDiT to leave the reference early and JointDub to do so at the frame boundary. The previous CelebV-Dub readout discards both inserted spaces before choosing peaks. That variant gives **zero** matches here. Removing the spaces can let weak, distant characters win during the pause. Using the complete input for both models gives three matches, #0036, #0037 and #0598. We use the first. The wider panels also show the target letters and retain any excursions outside the screening window. All 28 displayed JointDub frames follow successive characters without skipping or reversing.

We also replayed #0036 by itself. The two 32-step attention tensors were byte-identical to the screened tensors. In that isolated run the JointDub waveform differed from the archive by up to 5 signed 16-bit PCM units. The original screened pair used for the figure matched both archived WAV files exactly. A further JointDub replay of rows 30–36 reproduced both the #0036 archive WAV and its attention tensor byte for byte.

## Reproduce

The figure archive includes the full float32 matrices for the two heads, votes, paths, calibration scores, selected input identifiers, checksums, and screening table. From its root, regenerate the artwork without either model or a GPU.

```bash
python3 plot.py source figure --crossdub
```

To replay using the original workspace, set `WORKSPACE` to the directory containing `crossdub_eval` and `my_papers_code`. The launcher locates the model projects from the frozen evaluation receipts and uses the original inference environment. Set `OUT` to a fresh persistent directory outside the archived runs. The following commands use GPUs 2 and 3 as examples. Each launcher prints its detached PID and log location.

```bash
bash crossdub_run.sh align 2 "$OUT" --indices "$PWD/source/indices.txt"
bash crossdub_run.sh joint 3 "$OUT" --indices "$PWD/source/indices.txt"
# After both logs report completion
python3 crossdub_select.py "$OUT" --select 36
python3 plot.py "$OUT/source" "$OUT/figure" --crossdub
```

For a shorter replay, replace the index-file argument in each launch with `--start 30 --end 36`. Calibration runs once per model unless the output directory already holds that model's calibration file. The two native clocks and all 32 per-step vote counts are preserved in `source/paths.npz`.
