# rubric-rewards-2048

Natural-language reward functions for reinforcement learning, demonstrated
end-to-end on 2048 with a GRPO-style update — no GPU, no hand-coded reward
function.

## What this does and why

The classic bottleneck in applying RL to real agent tasks is the reward
function. A single scalar is a very low-dimensional channel for expressing
what "good" means, and hand-coding a scoring function for a nontrivial
pipeline takes days and breaks whenever the task changes. GRPO worked
beautifully for math and code precisely because those domains hand you a
binary verifier for free — most agent tasks don't.

The RULER approach (shipped in [OpenPipe ART](https://github.com/OpenPipe/ART))
replaces the hand-coded scorer with a rubric written in plain English: an
LLM judge reads the rubric, looks at a *group* of trajectories from the same
policy, and assigns each one a relative score. Because GRPO only consumes
group-relative advantages, the judge never needs absolute calibration — it
only has to rank the group sensibly. Reward engineering becomes prompt
engineering.

This repo is a minimal, CPU-only reconstruction of that loop:

- a from-scratch 2048 environment;
- a linear-softmax policy over afterstate features (empty cells, max tile,
  merge gain, corner anchoring, monotonicity);
- a plain-English rubric (`rubric.txt`) as the *only* reward specification;
- a judge that scores each rollout group against the rubric — a
  deterministic offline stand-in by default, or any OpenAI-compatible LLM
  when `OPENAI_API_KEY` is set;
- a GRPO-style update: advantages are the group-normalized judge scores
  (the group is its own baseline; no critic network).

## Code map

| File | Responsibility |
| --- | --- |
| `env.py` | 2048 game: slide/merge mechanics, random tile spawns, legal-move detection, afterstate `preview` via `apply_move`. |
| `policy.py` | Afterstate feature extraction, linear-softmax policy, episode rollout, per-trajectory `grad log pi` accumulation. |
| `judge.py` | RULER-style judges: `HeuristicJudge` (offline, deterministic) and `LLMJudge` (OpenAI-compatible chat endpoint via stdlib `urllib`); `get_judge()` picks based on env vars. |
| `rubric.txt` | The natural-language reward definition — edit this to change what the agent optimizes. |
| `train.py` | The GRPO loop: rollout group → judge scores → normalized advantages → policy-gradient step; saves `training_curve.png` and plays a greedy demo game. |
| `requirements.txt` | numpy, matplotlib. |

## Architecture / data flow

```mermaid
flowchart LR
    R[rubric.txt<br/>plain-English reward] --> J{Judge}
    subgraph iteration
        P[SoftmaxPolicy] -->|G rollouts| T[trajectory group]
        T --> J
        J -->|scores 0-100| A["group-relative advantages<br/>(s - mean) / std"]
        A --> U[policy-gradient update]
        U --> P
    end
    ENV[env.py 2048 game] --> T
    J -. "OPENAI_API_KEY set" .-> L[LLM judge]
    J -. "no key" .-> H[heuristic stand-in]
    U --> C[training_curve.png]
```

## Run it

```bash
pip install -r requirements.txt

# Zero-config run with the offline judge:
python train.py

# Use a real LLM judge (any OpenAI-compatible endpoint):
#   OPENAI_API_KEY   your API key (placeholder below — never commit real keys)
#   OPENAI_BASE_URL  optional, defaults to https://api.openai.com/v1
#   JUDGE_MODEL      optional, defaults to gpt-4o-mini
export OPENAI_API_KEY=YOUR_KEY_HERE
python train.py --iterations 30 --group-size 8
```

Useful flags: `--iterations`, `--group-size`, `--lr`, `--max-moves`, `--seed`.

Within a few dozen iterations the mean game score and max tile climb, and
the learned feature weights become interpretable (empty cells, corner
anchoring, and monotone rows get positive weight). Try editing `rubric.txt`
— e.g. reward *short* games — and watch the behavior change with zero code
edits: that is the point.

## Upstream projects

- OpenPipe ART (RULER implementation, GRPO trainers for real LLM agents):
  https://github.com/OpenPipe/ART
- DeepSeek's GRPO: https://arxiv.org/abs/2402.03300

This repo intentionally trains a tiny linear policy instead of an LLM so the
whole loop runs on a laptop CPU in seconds; ART is where to go for the
production-grade version that fine-tunes actual language models.
