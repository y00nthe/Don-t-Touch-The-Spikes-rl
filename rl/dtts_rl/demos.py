from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .env import DTTSEnv
from .agents import HeuristicAgent


@dataclass
class Demos:
    # nagroda liczona dopiero w uczeniu ze zdarzeń (coin, bounced, terminated); q = oceny akcji eksperta
    obs: np.ndarray
    action: np.ndarray
    next_obs: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    coin: np.ndarray
    bounced: np.ndarray
    q: np.ndarray

    def __len__(self) -> int:
        return len(self.action)

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, **{k: getattr(self, k) for k in self.__dataclass_fields__})

    @classmethod
    def load(cls, path: str | Path) -> "Demos":
        d = np.load(path)
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})

    @classmethod
    def concat(cls, parts: list["Demos"]) -> "Demos":
        return cls(**{k: np.concatenate([getattr(p, k) for p in parts]) for k in cls.__dataclass_fields__})


def heuristic_scores(expert: HeuristicAgent, obs: np.ndarray) -> np.ndarray:
    # heurystyka nie ocenia akcji: dopuszczalna jest tylko akcja eksperta
    q = np.full(2, -1e6)
    q[expert.act(obs)] = 0.0
    return q


def collect_episode(seed: int, max_steps: int, level: int = 2) -> Demos:
    # ekspertem jest agent heurystyczny
    env = DTTSEnv(level=level, max_episode_steps=max_steps)
    heuristic = HeuristicAgent(level)
    heuristic.reset(seed)
    obs, _ = env.reset(seed=seed)
    rows: dict[str, list] = {k: [] for k in Demos.__dataclass_fields__}
    terminated = truncated = False
    while not (terminated or truncated):
        q = heuristic_scores(heuristic, obs)
        action = int(q[1] > q[0])
        next_obs, _, terminated, truncated, info = env.step(action)
        for k, v in (("obs", obs), ("action", action), ("next_obs", next_obs), ("terminated", terminated),
                     ("truncated", truncated), ("coin", info["coin_collected"]), ("bounced", info["bounced"]),
                     ("q", q)):
            rows[k].append(v)
        obs = next_obs
    dtypes = {"obs": np.float32, "next_obs": np.float32, "action": np.int64, "q": np.float64}
    return Demos(**{k: np.asarray(v, dtype=dtypes.get(k, bool)) for k, v in rows.items()})


def acceptable_actions(q: np.ndarray, delta: float) -> np.ndarray:
    return q >= q.max(axis=1, keepdims=True) - delta
