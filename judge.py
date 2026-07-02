"""RULER-style judges: score a *group* of trajectories against a rubric.

The core idea (from RULER, shipped in OpenPipe's ART framework): instead of
hand-coding a reward function, you describe what "good" means in plain
English and let an LLM judge assign each trajectory in a rollout group a
relative score.  Because the scores are only ever consumed as
*group-relative* advantages, the judge does not need to be absolutely
calibrated — it only has to rank trajectories sensibly.

Two implementations:

* ``HeuristicJudge`` — a deterministic offline stand-in so the demo runs
  with zero API keys.  It ranks trajectories by the same qualities the
  rubric describes (final score, max tile, board tidiness).
* ``LLMJudge``       — posts the rubric plus trajectory summaries to any
  OpenAI-compatible chat-completions endpoint and parses JSON scores.
  Enabled automatically when the OPENAI_API_KEY env var is set.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request

import numpy as np

from policy import Trajectory


def load_rubric(path: str = "rubric.txt") -> str:
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read().strip()


class HeuristicJudge:
    """Offline stand-in for an LLM judge.

    Produces group-relative scores in [0, 100] from the observable
    qualities the rubric asks for.  Deterministic, free, instant.
    """

    name = "heuristic (offline stand-in)"

    def score_group(self, rubric: str, group: list[Trajectory]) -> list[float]:
        raw = np.array([
            np.log1p(t.score)
            + 0.6 * np.log2(max(t.max_tile, 2))
            + 0.2 * np.log1p(t.n_moves)
            for t in group
        ])
        lo, hi = raw.min(), raw.max()
        if hi - lo < 1e-9:
            return [50.0] * len(group)
        return list(100.0 * (raw - lo) / (hi - lo))


class LLMJudge:
    """Judge trajectories with an OpenAI-compatible chat model.

    Environment variables:
        OPENAI_API_KEY   (required)  placeholder API key, e.g. YOUR_KEY_HERE
        OPENAI_BASE_URL  (optional)  default https://api.openai.com/v1
        JUDGE_MODEL      (optional)  default gpt-4o-mini
    """

    name = "llm"

    def __init__(self) -> None:
        self.api_key = os.environ["OPENAI_API_KEY"]
        self.base_url = os.environ.get(
            "OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.model = os.environ.get("JUDGE_MODEL", "gpt-4o-mini")
        self.name = f"llm ({self.model})"

    @staticmethod
    def _summarize(i: int, t: Trajectory) -> str:
        return (f"Trajectory {i}: final_score={t.score}, "
                f"max_tile={t.max_tile}, moves_survived={t.n_moves}, "
                f"move_mix={t.move_counts}")

    def score_group(self, rubric: str, group: list[Trajectory]) -> list[float]:
        summaries = "\n".join(self._summarize(i, t)
                              for i, t in enumerate(group))
        prompt = (
            "You are a reward judge for reinforcement learning.\n"
            f"Rubric:\n{rubric}\n\n"
            f"Here are {len(group)} game trajectories from the same "
            f"policy:\n{summaries}\n\n"
            "Score each trajectory 0-100 RELATIVE to the others in this "
            "group, according to the rubric. Respond with ONLY a JSON "
            "array of numbers, one per trajectory, in order."
        )
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        text = payload["choices"][0]["message"]["content"]
        match = re.search(r"\[[^\]]*\]", text, re.DOTALL)
        if not match:
            raise ValueError(f"judge returned no JSON array: {text!r}")
        scores = [float(x) for x in json.loads(match.group(0))]
        if len(scores) != len(group):
            raise ValueError("judge returned wrong number of scores")
        return scores


def get_judge():
    """Use the LLM judge when an API key is configured, else the stand-in."""
    if os.environ.get("OPENAI_API_KEY"):
        return LLMJudge()
    return HeuristicJudge()
