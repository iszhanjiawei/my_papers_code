"""DiT-block LoRA policies for online RL-Dubber training and inference."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class PolicyLinear(nn.Module):
    """Share one frozen SFT projection across the training and sampling policies."""

    def __init__(self, base: nn.Linear, rank: int):
        super().__init__()
        self.base = base
        self.lora_a = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.lora_b = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.register_buffer("old_a", self.lora_a.detach().clone())
        self.register_buffer("old_b", self.lora_b.detach().clone())
        self.policy = "current"

    def forward(self, x):
        result = self.base(x)
        if self.policy == "reference":
            return result
        a, b = (self.lora_a, self.lora_b) if self.policy == "current" else (self.old_a, self.old_b)
        # LoRA alpha equals rank, giving a unit multiplier.
        return result + F.linear(F.linear(x, a), b)


def _blocks(model):
    return getattr(model, "transformer", model).transformer_blocks


def _adapters(model):
    return ((name, layer) for name, layer in _blocks(model).named_modules() if isinstance(layer, PolicyLinear))


def install_adapters(model, rank: int = 64) -> list[nn.Parameter]:
    """Freeze SFT weights, attach LoRA to every linear projection in DiT blocks."""
    if type(rank) is not int or rank < 1:
        raise ValueError("LoRA rank must be a positive integer")
    blocks = _blocks(model)
    if any(_adapters(model)):
        raise ValueError("LoRA policies are already installed")
    targets = [(path, module) for path, module in blocks.named_modules() if isinstance(module, nn.Linear)]
    if not targets:
        raise ValueError("No DiT block linear projections found")
    model.requires_grad_(False)
    parameters = []
    for path, projection in targets:
        parent_path, _, name = path.rpartition(".")
        wrapped = PolicyLinear(projection, rank)
        setattr(blocks.get_submodule(parent_path), name, wrapped)
        parameters.extend((wrapped.lora_a, wrapped.lora_b))
    return parameters


def set_policy(model, policy: str):
    """Use the given policy in subsequent forwards. Keep current active through backward."""
    if policy not in ("current", "old", "reference"):
        raise ValueError(f"Unknown LoRA policy {policy!r}")
    for _, layer in _adapters(model):
        layer.policy = policy


@torch.no_grad()
def update_old(model, decay: float):
    """Update sampling-policy factors once after a completed online update."""
    if not 0 <= decay <= 1:
        raise ValueError("Old-policy EMA decay must be in [0, 1]")
    for _, layer in _adapters(model):
        layer.old_a.lerp_(layer.lora_a, 1 - decay)
        layer.old_b.lerp_(layer.lora_b, 1 - decay)


def _state_tensors(model):
    return {
        f"{path}.{name}": getattr(layer, name)
        for path, layer in _adapters(model)
        for name in ("lora_a", "lora_b", "old_a", "old_b")
    }


def adapter_state(model):
    """Create an independent CPU snapshot of both policies, excluding base weights."""
    tensors = _state_tensors(model)
    if not tensors:
        raise ValueError("Install adapters before saving")
    snapshot = {key: tensor.detach().to(device="cpu", copy=True, non_blocking=True)
                for key, tensor in tensors.items()}
    for device in {tensor.device for tensor in tensors.values() if tensor.is_cuda}:
        torch.cuda.current_stream(device).synchronize()
    # torch.save stores shared storage only once. After a hard rollout-policy
    # update the two sets of factors are bit-for-bit identical.
    for path, _ in _adapters(model):
        for factor in ("a", "b"):
            old_key = f"{path}.old_{factor}"
            current = snapshot[f"{path}.lora_{factor}"]
            if torch.equal(current.view(torch.uint8), snapshot[old_key].view(torch.uint8)):
                snapshot[old_key] = current
    return snapshot


@torch.no_grad()
def load_adapter_state(model, state):
    """Validate adapter-only weights against the installed rank and backbone."""
    expected = _state_tensors(model)
    if not expected or not isinstance(state, dict) or state.keys() != expected.keys():
        raise ValueError("Adapter tensor names do not match the installed DiT block projections")
    for name, target in expected.items():
        saved = state[name]
        if not isinstance(saved, torch.Tensor) or saved.shape != target.shape or not saved.is_floating_point():
            raise ValueError(f"Incompatible adapter tensor {name}")
    for name, target in expected.items():
        target.copy_(state[name])


def load_inference_adapter(model, path, sft_step: int, sft_sha256: str):
    """Load a training checkpoint on its exact SFT base and return inference metadata."""
    from aligndit.script.eval.semantic_vae_decoder import sha256_file

    checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if checkpoint.get("sft_sha256") != sft_sha256 or checkpoint.get("sft_step") != sft_step:
        raise ValueError("RL adapter belongs to a different SFT checkpoint (SHA-256 or update differs)")
    rank = checkpoint["adapter_rank"]
    install_adapters(model, rank)
    load_adapter_state(model, checkpoint["adapter_state"])
    set_policy(model, "current")
    model.eval().requires_grad_(False)
    return {"path": str(path.resolve()), "sha256": sha256_file(path), "step": int(checkpoint["step"]),
            "rank": rank, "policy": "current"}
