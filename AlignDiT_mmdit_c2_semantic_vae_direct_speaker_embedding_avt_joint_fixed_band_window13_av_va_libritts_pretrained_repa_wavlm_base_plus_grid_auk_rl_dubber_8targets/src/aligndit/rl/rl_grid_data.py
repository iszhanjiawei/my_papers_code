"""RL inputs from the independent-reference GRID training pairs used by the SFT checkpoint."""

import numpy as np
import torch

from aligndit.script.eval.grid_eval_inputs import artifact_path
from aligndit.script.train.finetune_grid import dataset_from_config


def load_grid_dataset(config):
    """Validate the complete source inventory, split and fixed same-speaker pair table."""
    if config.datasets.name != "GRID":
        raise ValueError("RL-Dubber expects the GRID AUK configuration")
    dataset = dataset_from_config(config)
    if getattr(dataset, "pair_contract", {}).get("mode") != "fixed_same_speaker_different_text":
        raise ValueError("Expected the paired GRID training split")
    return dataset


def get_group_input(dataset, index):
    """Load B's text/video and A's latent/CAM++ once for all candidates of a group."""
    source = dataset.source
    target_id, reference_id = dataset.pairs[index]
    target, reference = source.records[target_id], source.records[reference_id]
    video = np.load(artifact_path(source.cache_root, target, "video"), allow_pickle=False)
    frames = int(target["latent_frames"])
    samples = int(target["original_num_samples"])
    if (video.shape != (frames, 1024) or video.dtype != np.float32 or not np.isfinite(video).all()
            or not (frames - 1) * 400 < samples <= frames * 400):
        raise ValueError(f"Invalid GRID video or target duration for {target['utterance_key']}")
    reference_latent = source._normalized_latent(reference)
    speaker = torch.from_numpy(source._load_speaker_embedding_array(reference))
    batch = {
        "reference_latent": reference_latent.unsqueeze(0),
        "reference_lengths": torch.tensor([reference_latent.size(1)]),
        "speaker_embedding": speaker.unsqueeze(0),
        "text": [target["text"]],
        "video": torch.from_numpy(video).unsqueeze(0),
        "video_lengths": torch.tensor([frames]),
    }
    pair = {
        "target_key": target["utterance_key"],
        "reference_key": reference["utterance_key"],
        "target_text": target["text"],
    }
    return batch, pair, samples
