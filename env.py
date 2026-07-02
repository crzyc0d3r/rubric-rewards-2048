"""A small, dependency-light 2048 environment.

Board cells hold tile values (0 = empty).  Actions: 0=left, 1=up,
2=right, 3=down.  ``preview`` computes the deterministic "afterstate"
(board after sliding/merging but before the random tile spawn), which is
what the policy's features are computed on.
"""

from __future__ import annotations

import numpy as np

ACTIONS = {0: "left", 1: "up", 2: "right", 3: "down"}
SIZE = 4


def _move_left(board: np.ndarray) -> tuple[np.ndarray, int]:
    """Slide every row left, merging equal adjacent tiles once."""
    new = np.zeros_like(board)
    gained = 0
    for i in range(board.shape[0]):
        tiles = board[i][board[i] != 0]
        out = []
        j = 0
        while j < len(tiles):
            if j + 1 < len(tiles) and tiles[j] == tiles[j + 1]:
                merged = int(tiles[j]) * 2
                out.append(merged)
                gained += merged
                j += 2
            else:
                out.append(int(tiles[j]))
                j += 1
        if out:
            new[i, :len(out)] = out
    return new, gained


def apply_move(board: np.ndarray, action: int) -> tuple[np.ndarray, int, bool]:
    """Return (afterstate, merge score gained, whether the board changed)."""
    if action == 0:                                # left
        new, gained = _move_left(board)
    elif action == 2:                              # right
        new, gained = _move_left(np.fliplr(board))
        new = np.fliplr(new)
    elif action == 1:                              # up
        new, gained = _move_left(board.T)
        new = new.T
    elif action == 3:                              # down
        new, gained = _move_left(np.fliplr(board.T))
        new = np.fliplr(new).T
    else:
        raise ValueError(f"unknown action {action}")
    moved = not np.array_equal(new, board)
    return new, gained, moved


class Game2048:
    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)
        self.board = np.zeros((SIZE, SIZE), dtype=np.int64)
        self.score = 0
        self.reset()

    def reset(self) -> np.ndarray:
        self.board = np.zeros((SIZE, SIZE), dtype=np.int64)
        self.score = 0
        self._spawn()
        self._spawn()
        return self.board.copy()

    def _spawn(self) -> None:
        empty = np.argwhere(self.board == 0)
        if len(empty) == 0:
            return
        r, c = empty[self.rng.integers(len(empty))]
        self.board[r, c] = 2 if self.rng.random() < 0.9 else 4

    def legal_actions(self) -> list[int]:
        return [a for a in ACTIONS
                if apply_move(self.board, a)[2]]

    def step(self, action: int) -> tuple[np.ndarray, int, bool]:
        """Apply an action; returns (board, gained, moved)."""
        new, gained, moved = apply_move(self.board, action)
        if moved:
            self.board = new
            self.score += gained
            self._spawn()
        return self.board.copy(), gained, moved

    def is_over(self) -> bool:
        return len(self.legal_actions()) == 0

    @property
    def max_tile(self) -> int:
        return int(self.board.max())

    def render(self) -> str:
        rows = []
        for row in self.board:
            rows.append("|" + "|".join(f"{v or '.':>5}" for v in row) + "|")
        return "\n".join(rows)
