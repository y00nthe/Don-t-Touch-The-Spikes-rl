from __future__ import annotations

import inspect

import numpy as np
import pytest

from dtts_rl import agents
from dtts_rl.agents import HeuristicAgent, RandomAgent
from dtts_rl.env import DTTSEnv
from dtts_rl.evaluation import evaluate, summarize


def collect_observations(seed: int, steps: int = 400) -> list[np.ndarray]:
    env, agent = DTTSEnv(), HeuristicAgent()
    obs, _ = env.reset(seed=seed)
    out = [obs]
    for _ in range(steps):
        obs, _, terminated, truncated, _ = env.step(agent.act(obs))
        if terminated or truncated:
            break
        out.append(obs)
    return out


def test_agents_module_does_not_touch_game_state() -> None:
    src = inspect.getsource(agents)
    for forbidden in ("Game", ".game", "bird", "spikes_", "current_coin", "import game"):
        assert forbidden not in src, forbidden


def test_heuristic_is_pure_function_of_observation() -> None:
    observations = collect_observations(seed=21)
    a1 = [HeuristicAgent().act(o) for o in observations]
    fresh = HeuristicAgent()
    a2 = [fresh.act(o.copy()) for o in observations]
    assert a1 == a2
    assert set(a1) == {0, 1}


def test_heuristic_handles_any_observation_in_space() -> None:
    space = DTTSEnv().observation_space
    space.seed(0)
    agent = HeuristicAgent()
    for _ in range(200):
        assert agent.act(space.sample()) in (0, 1)


def test_random_agent_rate_and_reproducibility() -> None:
    obs = np.zeros(19, dtype=np.float32)
    agent = RandomAgent(p=0.2, seed=0)
    actions = [agent.act(obs) for _ in range(20_000)]
    assert np.mean(actions) == pytest.approx(0.2, abs=0.01)
    agent.reset(seed=5)
    first = [agent.act(obs) for _ in range(50)]
    agent.reset(seed=5)
    assert [agent.act(obs) for _ in range(50)] == first
    with pytest.raises(ValueError):
        RandomAgent(p=1.5)


def test_heuristic_beats_random() -> None:
    seeds = range(900, 905)
    h = summarize(evaluate(HeuristicAgent(), seeds))
    r = summarize(evaluate(RandomAgent(p=0.05), seeds))
    assert h["score"]["mean"] > 5 * max(1.0, r["score"]["mean"])
    assert h["return"]["mean"] > r["return"]["mean"]
