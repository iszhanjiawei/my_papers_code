# CrossDub-Bench protocol comparison

The comparison asks which of the frozen cross-speaker test sets supply 5–9 s targets with at most 2 s of reference speech. The three panels have common axes and include one point per test pair without filtering, jitter, synthetic observations or resampling. A lightly shaded box shows this design condition. The counts concern coverage, not difficulty. This quantitative grid uses Python and Matplotlib at the ACL text width of 160 mm. The point data, table values, vector PDF, editable SVG, TIFF and PNG are generated under the paper build directory.

Run the following from the paper directory. The feature extractor needs the three archived evaluation manifests, the original full-frame videos they identify and the local facebook/dinov2-small model. It uses PyTorch, Transformers, Pillow and OpenCV. Set the device with CUDA_VISIBLE_DEVICES or use --device cpu. NumPy suffices for computing the table. The figure can be remade from durations.csv alone.

```sh
python methods/benchmark/extract.py
OPENBLAS_NUM_THREADS=1 python methods/benchmark/compare.py
python methods/benchmark/plot.py
```

Set ROOT_PREFIX for a mirrored /zjw524 tree. All scripts accept --out for an alternative output directory. The paper uses benchmark_comparison.tex from that directory under tables/ and Benchmark-Coverage.pdf under figures/. The data release is pinned by the three evaluation-manifest SHA-256 digests in manifests.py. Use the English test scripts for all sets, removing punctuation before whitespace tokenization. Compute seconds from samples at 16 kHz. Reference share is the mean of the per-pair reference duration divided by the sum of target and reference durations. The joint count includes both endpoints.

Following the five-frame protocol in UltraDub Appendix D, use DINOv2-S/14 on unmasked RGB frames. The five uniformly spaced bin centers, frame rounding rule, full-image bicubic resize to 224 by 224, and ImageNet normalization specify our preprocessing. Take the class token at each frame, average within the clip, then normalize. Compute the Vendi Score from the spectrum of the cosine matrix divided by the number of clips. Check it independently using the smaller feature covariance matrix without centering. The manuscript reports a single score per test set using all target clips.

The analysis files retain a separate sample-size check for reproducibility. It is excluded from the manuscript table. To compare sets of the same size, average 100 scores on subsets of 200 distinct clips from each larger set, with NumPy default_rng seeded at 42 per set. VoxDub-EN-80h uses all 200 clips once. Samples need not be disjoint across draws. The optional standard deviation describes variation across subsets and is not a confidence interval. No model-quality ranking or significance test is implied.

## Literature context

Appendix D discusses GRID and LRS3-Cross only as published benchmarks. UltraDub (Cong et al., Appendix D, Table S1) reports full-image Vendi Scores of 4.36 and 8.80, respectively, and a mean target length of 7.87 words and 2.42 seconds on LRS3-Cross. Those values do not enter the locally computed table, figure or subset comparisons. The available GRID sample videos and LRS3-Cross pair list alone do not support a new full-set visual comparison. The CelebV-Dub score in the table is recomputed, so it can differ from the published value.
