"""Publish EMA evaluation weights and rotate full recovery state for the six-word run."""

import os

import torch

from aligndit.rl.awm_model import BASE_UPDATE
from aligndit.rl.train_awm import save_checkpoint


def save_step(output, model, ema, optimizer, step, *, milestone, recovery_slot):
    if milestone:
        folder = output / "checkpoints"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"model_{BASE_UPDATE + step}.pt"
        temporary = path.with_suffix(".pt.tmp")
        ema_state = {f"ema_model.{key}": value for key, value in ema.state_dict().items()}
        ema_state.update(initted=torch.tensor(True), step=torch.tensor(step))
        # The official evaluator checks this five-key schema and reads only the EMA.
        # latest.json always points to the full, optimizer-bearing recovery below.
        payload = dict(ema_model_state_dict=ema_state, model_state_dict={},
                       optimizer_state_dict={}, scheduler_state_dict={}, update=BASE_UPDATE + step)
        torch.save(payload, temporary)
        os.replace(temporary, path)
    save_checkpoint(output, model, ema, optimizer, step, recovery_slot=recovery_slot)
