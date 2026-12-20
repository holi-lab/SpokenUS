"""Listening Mode decision: when to stop listening to the assistant, and why."""
from typing import Optional, Tuple

import torch

CLASSES = ("listen", "turn_end", "barge_in")
WINDOW = 6
TURN_END_THRESHOLD = 0.45
BARGE_IN_THRESHOLD = 0.05


class Decider:
    """Turn-taking decision over frames as they arrive.

    At each frame the probabilities of the last `window` frames are averaged
    with linearly increasing weights, the newest frame weighing most. A class
    fires once its average reaches its threshold; if both do, the larger wins.
    Nothing fires before a full window has been heard.
    """

    def __init__(
        self,
        window: int = WINDOW,
        turn_end_threshold: float = TURN_END_THRESHOLD,
        barge_in_threshold: float = BARGE_IN_THRESHOLD,
    ):
        self.window = window
        self.thresholds = {1: turn_end_threshold, 2: barge_in_threshold}
        self.rows = []

    def update(self, frame_probs) -> str:
        """Take the (3,) probabilities of the next frame; return the decision at this frame."""
        self.rows = (self.rows + [torch.as_tensor(frame_probs, dtype=torch.float32).cpu()])[-self.window:]
        if len(self.rows) < self.window:
            return "listen"
        weights = torch.arange(1, self.window + 1, dtype=torch.float32)
        scores = (weights.unsqueeze(1) * torch.stack(self.rows)).sum(dim=0) / weights.sum()
        fired = [c for c in self.thresholds if scores[c].item() >= self.thresholds[c]]
        return CLASSES[max(fired, key=lambda c: scores[c].item())] if fired else "listen"


def first_decision(
    probs: torch.Tensor,
    window: int = WINDOW,
    turn_end_threshold: float = TURN_END_THRESHOLD,
    barge_in_threshold: float = BARGE_IN_THRESHOLD,
) -> Tuple[str, Optional[int]]:
    """The first non-listen decision over per-frame probabilities of shape (T, 3).

    Returns (class, frame index), or ("listen", None) if nothing fires.
    """
    decider = Decider(window, turn_end_threshold, barge_in_threshold)
    for frame, row in enumerate(torch.as_tensor(probs, dtype=torch.float32)):
        decision = decider.update(row)
        if decision != "listen":
            return decision, frame
    return "listen", None
