"""Read AlignDiT's fully conditioned AV-to-text attention.

Run in the original aligndit environment (PyTorch 2, NumPy). The v4 evaluator
uses one clip per call and packs [AV + text, text only, unconditional].
Use this context in one inference process/thread at a time. A temporary
SDPA wrapper observes projected Q and K, and returns PyTorch's original output.
"""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F


@contextmanager
def observe(model, row, steps, emit, *, block=None):
    """Call emit(step, layer, P[heads, frames, chars], prefix, target), zero-based."""
    steps = set(steps)
    net = model.transformer
    blocks = net.transformer_blocks
    if net.training or len(blocks) != 18 or not steps.issubset(range(32)):
        raise ValueError("Expected the 18-block AlignDiT EMA in eval mode and steps in 0..31")
    if row["fps"] != 25 or model.audio_video_ratio != 4:
        raise ValueError("Unexpected AlignDiT frame rate")
    # Match check_inputs.baseline_prompt: mel frames follow the 25 Hz video clock.
    if "reference_video_feature" in row:
        prefix = 4 * len(np.load(row["reference_video_feature"], mmap_mode="r", allow_pickle=False))
    else:  # CrossDub-Bench has audio-only references, counted on the 25 Hz clock.
        prefix = 4 * row["reference_frames_25hz"]
    target = 4 * row["num_frames"]
    ref = row["reference_text"]
    chars = len(ref + ("  " if ref[-1].isascii() else " ") + row["target_text"])
    frames = prefix + target
    layers = {block.cross_attn: i for i, block in enumerate(blocks)}
    step, layer, active = -1, len(blocks), False
    sdpa = F.scaled_dot_product_attention

    def start_step(module, args, kwargs):
        nonlocal step, layer
        if layer != len(blocks) or active or step >= 31:
            raise RuntimeError("Incomplete or unexpected AlignDiT step")
        if (not kwargs.get("cfg_infer") or kwargs.get("drop_text") or kwargs.get("drop_video")
                or kwargs["x"].shape[:2] != (1, frames) or kwargs["text"].shape != (1, chars)):
            raise RuntimeError("Expected the single-clip, fully conditioned v4 inference layout")
        step, layer = step + 1, 0

    def enter(module, args):
        nonlocal active
        if active or layers[module] != layer:
            raise RuntimeError("Unexpected cross-attention block order")
        active = True

    def leave(module, args, output):
        if active:
            raise RuntimeError("Missing cross-attention SDPA call")

    def capture(query, key, value, *args, **kwargs):
        nonlocal active, layer
        out = sdpa(query, key, value, *args, **kwargs)
        if active:
            active = False
            if step in steps and (block is None or layer == block):
                # torch.nn.functional.multi_head_attention_forward passes
                # attn_mask, dropout_p and is_causal positionally in this build.
                mask = args[0] if args else kwargs.get("attn_mask")
                dropout = args[1] if len(args) > 1 else kwargs.get("dropout_p", 0.)
                causal = args[2] if len(args) > 2 else kwargs.get("is_causal", False)
                if (dropout or causal or query.shape != (3, 12, frames, 64)
                        or key.shape != (3, 12, chars, 64) or value.shape != key.shape):
                    raise RuntimeError("Unexpected AlignDiT SDPA dimensions, dropout, or masking")
                scale = kwargs.get("scale") or query.size(-1) ** -0.5
                logits = torch.bmm(query[0].float(), key[0].float().transpose(1, 2)).mul_(scale)
                if mask is not None:
                    m = mask[0] if mask.ndim == 4 else mask
                    if m.dtype == torch.bool:
                        logits.masked_fill_(~m, -torch.inf)
                    else:
                        logits.add_(m)
                emit(step, layer, logits.softmax(dim=-1), prefix, target)
            layer += 1
        return out

    with ExitStack() as stack:
        stack.enter_context(net.register_forward_pre_hook(start_step, with_kwargs=True))
        for cross_attn in layers:
            stack.enter_context(cross_attn.register_forward_pre_hook(enter))
            stack.enter_context(cross_attn.register_forward_hook(leave))
        stack.enter_context(patch.object(F, "scaled_dot_product_attention", capture))
        yield
    if step != 31 or layer != len(blocks) or active:
        raise RuntimeError("Expected 32 complete AlignDiT inference steps")
