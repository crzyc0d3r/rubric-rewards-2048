"""A tiny linear-softmax policy over 2048 afterstate features.

For each legal action the policy evaluates the deterministic afterstate
(the board after sliding/merging, before the random spawn), extracts a
handful of features, and samples an action from a softmax over the
feature scores.  The log-probability gradient of a linear softmax is

    grad log pi(a|s) = f(s, a) - sum_b pi(b|s) * f(s, b)

which is all we need for the GRPO-style update in ``train.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from env import ACTIONS, Game2048, apply_move

FEATURE_NAMES = [
    "bias",
    "empty_frac",       # fraction of empty cells after the move
    "max_tile_log",     # log2(max tile) / 15
    "merge_gain",       # log1p(points gained by the move) / 10
    "corner_anchor",    # 1 if the max tile sits in a corner
    "monotonicity",     # fraction of monotone rows+cols
]
N_FEATURES = len(FEATURE_NAMES)


def _monotonicity(board: np.ndarray) -> float:
    """Fraction of rows and columns whose non-zero pattern is monotone."""
    count, total = 0, 0
    lines = list(board) + list(board.T)
    for line in lines:
        total += 1
        diffs = np.diff(line)
        if np.all(diffs <= 0) or np.all(diffs >= 0):
            count += 1
    return count / total


def features(board: np.ndarray, action: int) -> np.ndarray | None:
    """Feature vector of the afterstate, or None if the move is illegal."""
    after, gained, moved = apply_move(board, action)
    if not moved:
        return None
    max_tile = max(int(after.max()), 2)
    corners = (after[0, 0], after[0, -1], after[-1, 0], after[-1, -1])
    return np.array([
        1.0,
        float((after == 0).mean()),
        np.log2(max_tile) / 15.0,
        np.log1p(gained) / 10.0,
        1.0 if after.max() in corners else 0.0,
        _monotonicity(after),
    ])


@dataclass
class Trajectory:
    """One full game plus the accumulated policy-gradient statistic."""
    score: int = 0
    max_tile: int = 0
    n_moves: int = 0
    grad_logp: np.ndarray = field(
        default_factory=lambda: np.zeros(N_FEATURES))
    move_counts: dict[str, int] = field(default_factory=dict)


class SoftmaxPolicy:
    def __init__(self, seed: int = 0):
        self.theta = np.zeros(N_FEATURES)
        self.rng = np.random.default_rng(seed)

    def action_distribution(self, board: np.ndarray):
        """Return (legal actions, probabilities, feature matrix)."""
        acts, feats = [], []
        for a in ACTIONS:
            f = features(board, a)
            if f is not None:
                acts.append(a)
                feats.append(f)
        if not acts:
            return [], np.array([]), np.zeros((0, N_FEATURES))
        F = np.stack(feats)
        logits = F @ self.theta
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        return acts, probs, F

    def play_episode(self, seed: int | None = None,
                     max_moves: int = 300, greedy: bool = False) -> Trajectory:
        game = Game2048(seed=seed)
        traj = Trajectory()
        while not game.is_over() and traj.n_moves < max_moves:
            acts, probs, F = self.action_distribution(game.board)
            if not acts:
                break
            if greedy:
                idx = int(np.argmax(probs))
            else:
                idx = int(self.rng.choice(len(acts), p=probs))
            action = acts[idx]
            # grad log pi(a|s) for a linear softmax policy.
            traj.grad_logp += F[idx] - probs @ F
            game.step(action)
            traj.n_moves += 1
            name = ACTIONS[action]
            traj.move_counts[name] = traj.move_counts.get(name, 0) + 1
        traj.score = game.score
        traj.max_tile = game.max_tile
        return traj
