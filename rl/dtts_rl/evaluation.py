from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Protocol

import numpy as np

from .env import DTTSEnv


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
        death_cause=_death_cause(env) if terminated else "",
    )


def _death_cause(env: DTTSEnv) -> str:
    from .config import HEIGHT, WALL_MARGIN

    b = env.game.bird
    if b.y < WALL_MARGIN:
        return "ceiling"
    if b.y + b.height > HEIGHT - WALL_MARGIN:
        return "floor"
    return "spike"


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
        "death_causes": {c: causes.count(c) for c in ("spike", "ceiling", "floor")},
    }


def to_rows(results: list[EpisodeResult]) -> list[dict]:
    return [asdict(r) for r in results]
