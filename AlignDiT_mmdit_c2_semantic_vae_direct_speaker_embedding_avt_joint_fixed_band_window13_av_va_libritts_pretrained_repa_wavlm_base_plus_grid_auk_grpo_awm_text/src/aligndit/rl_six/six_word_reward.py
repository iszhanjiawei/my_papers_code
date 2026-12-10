"""Apply independent, real-audio-verified focus penalties to word edit counts."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess

import torch

from aligndit.rl.rewards import RewardScorer


def apply_focus_reward(alignment, checked):
    """Count only aligned target slots whose real-audio transcript passed the gate."""
    if isinstance(checked, str):
        checked = checked.split(",") if checked else []
    if not isinstance(checked, (list, tuple, set, frozenset)):
        raise ValueError("Expected explicit real-audio-verified GRID words")
    correct = alignment["focus_correct"]
    if len(set(checked)) != len(checked) or set(checked).difference(correct):
        raise ValueError(f"Invalid verified focus words {checked!r} for target slots {list(correct)}")
    verified = {word: correct[word] for word in sorted(checked)}
    b = sum(not flag for flag in verified.values())
    return dict(alignment, verified_focus_correct=verified, verified_focus_count=len(verified),
                focus_edits=b, reward=-alignment["edits"] - b / 3)


class SixWordRewardScorer(RewardScorer):
    def _start(self):
        python = os.environ.get(
            "ALIGNDIT_REWARD_PYTHON",
            os.environ.get("ROOT_PREFIX", "") + "/zjw524/ENTER/envs/aligndit/bin/python",
        )
        env = os.environ.copy()
        source = Path(__file__).resolve().parents[2]
        env["PYTHONPATH"] = str(source) + os.pathsep + env.get("PYTHONPATH", "")
        index = self.device.index if self.device.index is not None else torch.cuda.current_device()
        self.worker = subprocess.Popen(
            [python, "-u", "-m", "aligndit.rl_six.six_word_worker", str(self.asr_path), str(index)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env,
        )

    def score(self, pair, wave):
        checked = pair["focus_words_checked_on_real"]
        return apply_focus_reward(super().score(pair, wave), checked)
