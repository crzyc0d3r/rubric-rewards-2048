"""Train the 2048 policy with GRPO-style, rubric-judged rewards.

Each iteration:
  1. roll out a *group* of trajectories with the current policy;
  2. ask the judge to score the group against the plain-English rubric
     (rubric.txt) — no hand-coded reward function anywhere;
  3. convert scores to group-relative advantages
         adv_i = (s_i - mean(s)) / std(s)
     (the GRPO trick: the group itself is the baseline, no critic model);
  4. policy-gradient step:
         theta += lr * mean_i( adv_i * grad log pi(traj_i) / n_moves_i ).

Outputs a training curve (training_curve.png) and a greedy demo game.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from env import Game2048
from judge import get_judge, load_rubric
from policy import FEATURE_NAMES, SoftmaxPolicy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=60)
    parser.add_argument("--group-size", type=int, default=16,
                        help="trajectories per GRPO group")
    parser.add_argument("--lr", type=float, default=0.15)
    parser.add_argument("--max-moves", type=int, default=250)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rubric = load_rubric()
    judge = get_judge()
    policy = SoftmaxPolicy(seed=args.seed)

    print(f"Judge: {judge.name}")
    print(f"Rubric:\n{rubric}\n")

    hist_score, hist_tile = [], []
    for it in range(1, args.iterations + 1):
        group = [policy.play_episode(max_moves=args.max_moves)
                 for _ in range(args.group_size)]
        scores = np.array(judge.score_group(rubric, group), dtype=float)

        # GRPO-style group-relative advantages.
        std = scores.std()
        adv = (scores - scores.mean()) / (std + 1e-8)

        grad = np.zeros_like(policy.theta)
        for a, traj in zip(adv, group):
            if traj.n_moves > 0:
                grad += a * traj.grad_logp / traj.n_moves
        policy.theta += args.lr * grad / len(group)

        mean_score = float(np.mean([t.score for t in group]))
        mean_tile = float(np.mean([t.max_tile for t in group]))
        hist_score.append(mean_score)
        hist_tile.append(mean_tile)
        if it == 1 or it % 5 == 0 or it == args.iterations:
            print(f"iter {it:3d}  mean game score={mean_score:7.1f}  "
                  f"mean max tile={mean_tile:6.1f}  judge std={std:5.1f}")

    print("\nLearned feature weights:")
    for name, w in zip(FEATURE_NAMES, policy.theta):
        print(f"  {name:<14} {w:+.3f}")

    # ------------------------------------------------------------------ #
    # Greedy demo game with the trained policy.
    # ------------------------------------------------------------------ #
    demo = policy.play_episode(seed=123, max_moves=args.max_moves,
                               greedy=True)
    print(f"\nGreedy demo game: score={demo.score}, "
          f"max tile={demo.max_tile}, moves={demo.n_moves}")

    # Show a fresh board just for flavor.
    game = Game2048(seed=123)
    print("Sample starting board:")
    print(game.render())

    # ------------------------------------------------------------------ #
    # Training curve.
    # ------------------------------------------------------------------ #
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(hist_score, color="tab:blue", label="mean game score")
    ax1.set_xlabel("iteration")
    ax1.set_ylabel("mean game score", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(hist_tile, color="tab:orange", label="mean max tile")
    ax2.set_ylabel("mean max tile", color="tab:orange")
    ax1.set_title("Rubric-judged GRPO on 2048")
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("training_curve.png", dpi=150)
    print("Saved training_curve.png")


if __name__ == "__main__":
    main()
