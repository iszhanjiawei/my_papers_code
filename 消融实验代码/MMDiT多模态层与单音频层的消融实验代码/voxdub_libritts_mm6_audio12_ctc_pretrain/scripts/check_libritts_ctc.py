"""Verify real LibriTTS gradients at the four CTC schedule boundaries without updating weights."""

import json
import math
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F
from accelerate.utils import set_seed
from hydra import compose, initialize_config_dir

from aligndit.model.libritts_text_audio_dataset import LibriTTSTextAudioDataset
from aligndit.model.text_audio_checkpoint import initialize_from_s2c
from aligndit.model.trainer_text_audio import ctc_weight
from aligndit.script.train.pretrain_libritts_text_audio import build_model


def grad_norm(module):
    grads = [p.grad.detach().float().norm() for p in module.parameters() if p.grad is not None]
    return torch.stack(grads).norm().item() if grads else 0.0


def main():
    if not __debug__ or not torch.cuda.is_available():
        raise RuntimeError("Run with CUDA and Python assertions enabled")
    root = Path(__file__).resolve().parents[1]
    with initialize_config_dir(version_base="1.3", config_dir=str(root / "src/aligndit/config")):
        cfg = compose(config_name="pretrain_libritts_text_audio")
    set_seed(cfg.seed)
    train = LibriTTSTextAudioDataset(cfg.datasets.cache_root, split="train", require_complete=True)
    batch = train.collate_fn([train[i] for i in range(4)])
    assert batch["ctc_feasible"].all()
    model = build_model(cfg, train)
    initialize_from_s2c(model, cfg)
    model.cuda().train()
    # Keep both conditions visible in this diagnostic to test both gradient paths.
    model.audio_drop_prob = model.cond_drop_prob = model.text_drop_prob = 0.0
    tr = model.transformer
    assert tr.text_audio_only and tr.n_mm_layers == tr.n_text_layers == tr.speaker_condition_start_layer == 6
    assert len(tr.transformer_blocks) == 18 and tr.layer_map_ctc == {6: 0, 11: 1}
    assert not any(p.requires_grad for p in tr.video_embed.parameters())
    blank = tr.text_embed.text_embed.num_embeddings
    assert blank == train.vocab_size + 1 == 172
    audio, lens, speaker = (batch[k].cuda() for k in ("audio", "lens", "speaker_embedding"))
    valid = torch.arange(audio.size(1), device=audio.device)[None, :] < lens[:, None]
    tokens = torch.tensor([train.vocab_char_map[c] for s in batch["text"] for c in s], device=audio.device)
    lengths = torch.tensor([len(s) for s in batch["text"]], device=audio.device)

    def reject_video(*_):
        raise AssertionError("Unexpected visual computation in LibriTTS")

    for step, expected in ((5000, 0.0), (5001, 3e-6), (10000, 0.015), (15000, 0.03)):
        weight = ctc_weight(step, cfg.model.ctc_lambda, cfg.model.ctc_warmup_start, cfg.model.ctc_warmup_end)
        assert math.isclose(weight, expected)
        model.ctc_lambda = weight
        model.zero_grad(set_to_none=True)
        hidden, seen = {}, []

        def verify_tap(head, args, output):
            layer = (6, 11)[len(seen)]
            assert head is tr.projectors_ctc[tr.layer_map_ctc[layer]]
            torch.testing.assert_close(args[0][valid], hidden[layer][valid], rtol=0, atol=0)
            logits, frames = output
            assert torch.equal(frames, lens) and logits.shape[-1] == blank + 1
            seen.append(logits.detach().float())

        with ExitStack() as hooks:
            hooks.enter_context(tr.video_embed.register_forward_pre_hook(reject_video))
            for idx in (6, 11):
                def capture(block, args, out, index=idx):
                    hidden[index] = out.detach()
                hooks.enter_context(tr.transformer_blocks[idx].register_forward_hook(capture))
            for head in tr.projectors_ctc:
                hooks.enter_context(head.register_forward_hook(verify_tap))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, parts, _, prediction = model(audio, batch["text"], lens=lens, speaker_embedding=speaker)
        assert torch.isfinite(prediction).all() and torch.isfinite(loss)
        assert len(seen) == (2 if weight else 0)
        # Recompute independently with concatenated targets and no zero-infinity fallback.
        per_head = [F.ctc_loss(z.transpose(0, 1).log_softmax(-1), tokens, lens, lengths,
                               blank=blank, zero_infinity=False).item() for z in seen]
        assert all(math.isfinite(x) and x > 0 for x in per_head)
        assert math.isclose(parts["ctc_loss"], sum(per_head) / 2, rel_tol=1e-5)
        assert math.isclose(loss.item(), parts["diff_loss"] + weight * parts["ctc_loss"], rel_tol=1e-6)
        loss.backward()
        norms = [grad_norm(head) for head in tr.projectors_ctc]
        assert all(math.isfinite(v) and (v > 0) == bool(weight) for v in norms)
        cond_norms = [grad_norm(m) for m in (tr.text_embed, tr.speaker_proj)]
        assert all(math.isfinite(v) and v > 0 for v in cond_norms)
        print(json.dumps(dict(step=step, weight=weight, total=loss.item(), flow=parts["diff_loss"],
                              ctc_per_head=per_head, ctc_grad=norms, text_speaker_grad=cond_norms)), flush=True)
    print("LibriTTS 6+12 CTC check passed")


if __name__ == "__main__":
    main()
