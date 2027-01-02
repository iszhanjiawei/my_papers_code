"""Read JointDub's A->T slice of joint attention without changing sampling.

Use with a 12+6 AVT fixed-window-13 checkout on PYTHONPATH,
in the same single-process, single-clip inference loop as the v4 adapter.
The temporary proxy affects only that checkout's dit_vt_mm module.
"""
from contextlib import contextmanager
from unittest.mock import patch

import torch


@contextmanager
def observe(model, row, steps, emit, *, block=None):
    from aligndit.model.backbone import dit_vt_mm as mm
    from aligndit.script.eval.infer_setting2_dubbing import model_text

    net = model.transformer
    blocks = net.transformer_blocks
    if (net.training or len(blocks) != 18 or net.temporal_band is None
            or not all(isinstance(b, mm.MMDiTBlock_AVT) for b in blocks[:12])):
        raise RuntimeError("Expected the 12+6 JointDub AVT model with its fixed audiovisual bias in eval mode")
    prefix = (row["reference_samples_16khz"] + 399) // 400
    target = (row["target_samples_16khz"] + 399) // 400
    n = prefix + target
    chars = len(model_text(row["reference_text"], row["target_text"]))
    if n < chars + 1:
        raise ValueError("Unexpected length padding for CelebV-Dub v4")
    wanted = set(steps)
    if not wanted or not wanted.issubset(range(32)):
        raise ValueError("Expected zero-based step indices in [0, 31]")
    base = mm.F

    class Tap:
        step = -1
        calls = 0

        def __getattr__(self, name):
            return getattr(base, name)

        def begin(self, module, args, kwargs):
            if self.step >= 0 and self.calls != 36:
                raise RuntimeError(f"Expected 12 x (A,V,T) SDPA calls at step {self.step}, found {self.calls}")
            self.step += 1
            self.calls = 0
            if (not kwargs.get("cfg_infer") or kwargs.get("drop_video") or kwargs.get("drop_text")
                    or kwargs["x"].shape[:2] != (1, n) or kwargs["text"].shape != (1, chars)):
                raise RuntimeError("Unexpected JointDub conditioning or single-sample geometry")

        def scaled_dot_product_attention(self, q, k, v, **kwargs):
            # The AVT block issues A, V, T queries in sequence against shared
            # keys. Calling the original operation first preserves its output.
            output = base.scaled_dot_product_attention(q, k, v, **kwargs)
            layer, stream = divmod(self.calls, 3)
            self.calls += 1
            if stream == 0 and self.step in wanted and (block is None or layer == block):
                mask = kwargs.get("attn_mask")
                if (q.shape != (3, 12, n, 64) or k.shape != (3, 12, 2*n + chars, 64)
                        or mask is None or mask.shape != (3, 1, n, 2*n + chars)
                        or not mask.is_floating_point() or kwargs.get("is_causal")
                        or kwargs.get("dropout_p", 0.) != 0.):
                    raise RuntimeError("Unexpected JointDub SDPA geometry, mask, or dropout")
                # Branch 0 is fully conditioned. Q,K are post-normalization,
                # post-RoPE. Preserve the actual additive AV bias and masks.
                scale = kwargs.get("scale") or q.size(-1) ** -0.5
                logits = torch.baddbmm(mask[0].float(), q[0].float(),
                                       k[0].float().transpose(-2, -1), alpha=scale)
                probs = logits.softmax(dim=-1)[:, :, 2*n:].contiguous()
                emit(self.step, layer, probs, prefix, target)
            return output

    tap = Tap()
    handle = net.register_forward_pre_hook(tap.begin, with_kwargs=True)
    try:
        with patch.object(mm, "F", tap):
            yield
        if (tap.step, tap.calls) != (31, 36):
            raise RuntimeError(f"Expected 32 evaluations and 36 SDPA calls per step, got {tap.step+1}, {tap.calls}")
    finally:
        handle.remove()
