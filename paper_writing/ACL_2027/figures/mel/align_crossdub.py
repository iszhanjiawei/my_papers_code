"""Recover word times from the full-length, archived CrossDub-Bench recordings."""
import argparse
import hashlib
import json
from pathlib import Path

import soundfile as sf

RUNS = {
    "GT": None,
    "Ours": "mmdit_rl_cross_dual_v4_equal_speakervid_g16_151000",
    "AlignDiT": "baseline_100k",
    "ProDubber": "produbber_125k",
    "Speaker2Dubber": "speaker2dubber_100k",
    "StyleDubber": "styledubber_voxdub_50k",
}
MANIFEST = "e467045249ce8ee5b955899248d8820710c9f116b74198693d843f19cc05d655"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]


def prepare(release, results, indices):
    assert sha(release / "setting2/inference.jsonl") == MANIFEST
    manifest = records(release / "setting2/evaluation.jsonl")
    assert len(manifest) == len({x["id"] for x in manifest}) == 1000
    clips = {}
    for index in indices:
        assert 1 <= index <= len(manifest)
        row = manifest[index - 1]
        clips[str(index)] = {k: row[k] for k in ("id", "reference_id", "target_text")}
        clips[str(index)]["tracks"] = {}
    metadata = {}
    for name, run in RUNS.items():
        if run:
            folder = results / run / "setting2"
            cfg = json.loads((folder / "run_config.json").read_text())
            assert cfg["manifest_sha256"] == MANIFEST
            if name == "Ours":
                assert cfg["update"] == 151000 and cfg["sampler"]["use_ema"]
                assert "g16_b8_4gpu" in cfg["checkpoint"]
            metadata[name] = dict(run=run, checkpoint=Path(cfg["checkpoint"]).name,
                                  sha256=cfg.get("checkpoint_sha256"))
        else:
            folder = results.parent / "listen_v4/gt_eval/wer"
        archive = {x["id"]: x for x in records(folder / "_wer_results.jsonl") if "id" in x}
        for index in indices:
            clip = clips[str(index)]
            old = archive[clip["id"]]
            assert old["raw_truth"].strip() == clip["target_text"].strip()
            wav = folder / (clip["id"] + ".wav") if run else Path(manifest[index-1]["target_audio"])
            info = sf.info(wav)
            assert (info.samplerate, info.channels) == (16000, 1)
            clip["tracks"][name] = dict(path=str(wav), sha256=sha(wav), samples=info.frames,
                                        truth=old["truth"].strip(), hypothesis=old["hypo"].strip())
    return dict(manifest_sha256=MANIFEST, runs=metadata, clips=clips)


def main():
    import faster_whisper

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--whisper", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("indices", nargs="+", type=int)
    args = parser.parse_args()
    data = prepare(args.release, args.results, args.indices)
    params = dict(language="en", beam_size=5, word_timestamps=True)
    data["asr"] = dict(model=args.whisper.name, version=faster_whisper.__version__,
                       compute_type="float16", **params)
    asr = faster_whisper.WhisperModel(str(args.whisper), device="cuda", device_index=0,
                                      compute_type="float16", cpu_threads=2, num_workers=1)
    for index, clip in data["clips"].items():
        print(index, clip["id"], flush=True)
        for name, track in clip["tracks"].items():
            segments, _ = asr.transcribe(track["path"], **params)
            words = [[w.word.strip(), w.start, w.end] for s in segments for w in s.words]
            assert words and all(0 <= start <= end for _, start, end in words)
            track["words"] = words
            print(name, " ".join(w[0] for w in words), flush=True)
        args.output.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
