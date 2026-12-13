from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Protocol

import numpy as np

from .env import DTTSEnv

DEATH_CAUSES = ("side_spike", "ceiling", "floor")


class Agent(Protocol):
    name: str

    def reset(self, seed: int | None = None) -> None: ...

    def act(self, obs: np.ndarray) -> int: ...


@dataclass
class EpisodeResult:
    seed: int
    ret: float
    length: int
    score: int
    coins: int
    jumps: int
    truncated: bool
    death_cause: str


def run_episode(env: DTTSEnv, agent: Agent, seed: int) -> EpisodeResult:
    obs, info = env.reset(seed=seed)
    agent.reset(seed=seed)
    ret, jumps = 0.0, 0
    terminated = truncated = False
    while not (terminated or truncated):
        action = agent.act(obs)
        jumps += action
        obs, reward, terminated, truncated, info = env.step(action)
        ret += reward
    return EpisodeResult(
        seed=seed,
        ret=ret,
        length=info["steps"],
        score=info["score"],
        coins=info["coins"],
        jumps=jumps,
        truncated=truncated,
        death_cause=info["death_cause"] if terminated else "",
    )



def evaluate(agent: Agent, seeds: Iterable[int], level: int = 2) -> list[EpisodeResult]:
    env = DTTSEnv(level=level)
    return [run_episode(env, agent, s) for s in seeds]


def summarize(results: list[EpisodeResult]) -> dict:
    def stats(values: list[float]) -> dict:
        a = np.asarray(values, dtype=np.float64)
        return {
            "mean": float(a.mean()),
            "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
            "median": float(np.median(a)),
            "min": float(a.min()),
            "max": float(a.max()),
        }

    causes = [r.death_cause for r in results if r.death_cause]
    return {
        "episodes": len(results),
        "return": stats([r.ret for r in results]),
        "length": stats([r.length for r in results]),
        "score": stats([r.score for r in results]),
        "coins": stats([r.coins for r in results]),
        "jump_rate": float(sum(r.jumps for r in results) / max(1, sum(r.length for r in results))),
        "success_rate": float(np.mean([r.truncated for r in results])),
        "death_causes": {c: causes.count(c) for c in DEATH_CAUSES},
    }


def to_rows(results: list[EpisodeResult]) -> list[dict]:
    return [asdict(r) for r in results]


def write_json(path: str | Path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def eval_row(step: int, episodes: int, s: dict, best: bool) -> dict:
    return {"step": step, "episodes": episodes, "return_mean": s["return"]["mean"], "return_std": s["return"]["std"],
            "score_mean": s["score"]["mean"], "length_mean": s["length"]["mean"], "coins_mean": s["coins"]["mean"],
            "success_rate": s["success_rate"], "best": int(best)}


def death_causes_cell(summary: dict) -> str:
    c = summary["death_causes"]
    return f"{c['side_spike']} / {c['ceiling']} / {c['floor']}"
