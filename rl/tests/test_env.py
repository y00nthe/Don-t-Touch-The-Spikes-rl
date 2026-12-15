from __future__ import annotations

import numpy as np
import pytest

from dtts_rl.agents import HeuristicAgent
from dtts_rl.config import SPIKE_HEIGHT, WALL_MARGIN
from dtts_rl.env import (
    DT,
    IDX_COIN_X,
    IDX_COIN_Y,
    IDX_DIST,
    IDX_VY,
    IDX_Y,
    MAX_EPISODE_STEPS,
    SLOTS,
    DTTSEnv,
)


def test_spaces_and_constants() -> None:
    env = DTTSEnv()
    assert env.observation_space.shape == (19,)
    assert env.observation_space.dtype == np.float32
    assert env.action_space.n == 2
    assert DT == 1 / 60
    assert MAX_EPISODE_STEPS == 10_000
    assert env.max_episode_steps == 10_000
    assert env.level == 2


def test_reset_observation_matches_formulas() -> None:
    env = DTTSEnv()
    obs, info = env.reset(seed=123)
    g = env.game
    assert g.started and not g.game_over
    assert (g.bird.x, g.bird.y, g.bird.vx, g.bird.vy) == (190, 290, 200, 0)

    assert obs[IDX_Y] == np.float32(290 / 600)
    assert obs[IDX_DIST] == np.float32((400 - 210) / 400)
    assert obs[IDX_VY] == 0.0
    slots = np.zeros(14, dtype=np.float32)
    for s in g.spikes_right:
        slots[(s.y - WALL_MARGIN) // SPIKE_HEIGHT] = 1
    assert np.array_equal(obs[SLOTS], slots)
    assert obs[SLOTS].sum() == 3
    c = g.current_coin
    assert obs[IDX_COIN_X] == np.float32(c.x / 400)
    assert obs[IDX_COIN_Y] == np.float32(c.y / 600)
    assert info == {"score": 0, "coins": 0, "steps": 0}
    assert env.observation_space.contains(obs)


def test_observation_follows_game_state_every_step() -> None:
    env = DTTSEnv()
    agent = HeuristicAgent()
    obs, _ = env.reset(seed=5)
    saw_waiting = saw_left = saw_no_coin = False
    for _ in range(1500):
        obs, _, terminated, truncated, _ = env.step(agent.act(obs))
        if terminated or truncated:
            break
        g, b = env.game, env.game.bird
        right = b.vx > 0
        assert obs[IDX_Y] == np.float32(b.y / 600)
        assert obs[IDX_VY] == np.float32(b.vy / 600)
        assert obs[IDX_DIST] == np.float32(((400 - b.x - 20) if right else b.x) / 400)
        wall = g.spikes_right if right else g.spikes_left
        expected = np.zeros(14, dtype=np.float32)
        for s in wall:
            expected[(s.y - WALL_MARGIN) // SPIKE_HEIGHT] = 1
        assert np.array_equal(obs[SLOTS], expected)
        if g.waiting_for_spikes:
            saw_waiting = True
            assert obs[SLOTS].sum() == 0
        saw_left |= not right
        if g.current_coin is None:
            saw_no_coin = True
            assert obs[IDX_COIN_X] == obs[IDX_COIN_Y] == -1.0
        assert env.observation_space.contains(obs)
    assert saw_waiting and saw_left and saw_no_coin


def test_rewards_and_termination() -> None:
    env = DTTSEnv()
    agent = HeuristicAgent()
    obs, _ = env.reset(seed=11)
    coins = 0
    while True:
        obs, reward, terminated, truncated, info = env.step(agent.act(obs))
        if info["died"]:
            assert reward == -100.0 and terminated and not truncated
            break
        expected = 0.1 + (10.0 if info["coin_collected"] else 0.0)
        assert reward == pytest.approx(expected) and not terminated
        coins += info["coin_collected"]
        assert info["coins"] == coins
        if truncated:
            break
    assert coins >= 1


def test_ceiling_death_without_agent_skill() -> None:
    env = DTTSEnv()
    env.reset(seed=0)
    for t in range(200):
        _, reward, terminated, truncated, info = env.step(1)
        if terminated:
            break
    assert terminated and reward == -100.0 and info["died"] and not truncated
    assert info["death_cause"] == "ceiling"
    with pytest.raises(RuntimeError):
        env.step(0)


def test_floor_death_cause() -> None:
    env = DTTSEnv()
    env.reset(seed=0)
    terminated = False
    while not terminated:
        _, _, terminated, _, info = env.step(0)
    assert info["death_cause"] == "floor"
    assert env.game.bird.y + 20 > 560


def place_bird_at_right_spike(env: DTTSEnv) -> float:
    spike = env.game.spikes_right[0]
    env.game.bird.x = 400 - 20 - 1
    env.game.bird.vy = 0
    return spike.y


def test_side_spike_death_cause() -> None:
    env = DTTSEnv()
    env.reset(seed=0)
    env.game.bird.y = place_bird_at_right_spike(env) + 8
    _, reward, terminated, _, info = env.step(0)
    assert terminated and reward == -100.0
    assert info["death_cause"] == "side_spike"


def test_side_spike_has_priority_over_ceiling_like_in_game() -> None:
    env = DTTSEnv()
    env.reset(seed=0)
    env.game.spikes_right = [type(env.game.spikes_right[0])(384, 40, False)]
    place_bird_at_right_spike(env)
    env.game.bird.y = 30
    _, _, terminated, _, info = env.step(0)
    assert terminated and env.game.bird.y < 40
    assert info["death_cause"] == "side_spike"


def test_no_death_cause_while_alive() -> None:
    env = DTTSEnv()
    env.reset(seed=0)
    _, _, terminated, _, info = env.step(0)
    assert not terminated and info["death_cause"] == ""


def test_truncation_is_not_termination() -> None:
    env = DTTSEnv(max_episode_steps=300)
    agent = HeuristicAgent()
    obs, _ = env.reset(seed=3)
    for t in range(1, 301):
        obs, reward, terminated, truncated, info = env.step(agent.act(obs))
        assert not terminated
        assert truncated == (t == 300)
    assert info["steps"] == 300 and reward > 0


def test_reset_with_seed_is_reproducible_and_without_seed_continues_stream() -> None:
    env = DTTSEnv()
    a, _ = env.reset(seed=77)
    b, _ = env.reset(seed=77)
    assert np.array_equal(a, b)
    c, _ = env.reset()
    assert not np.array_equal(a, c)
    env2 = DTTSEnv()
    env2.reset(seed=77)
    d, _ = env2.reset()
    assert np.array_equal(c, d)


def test_gymnasium_env_checker() -> None:
    from gymnasium.utils.env_checker import check_env

    check_env(DTTSEnv(), skip_render_check=True)


def _longest_free_run(game) -> int:
    from dtts_rl.config import SPIKE_SLOTS

    wall = game.spikes_left or game.spikes_right
    taken = {round((s.y - WALL_MARGIN) / SPIKE_HEIGHT) for s in wall}
    best = run = 0
    for i in range(SPIKE_SLOTS):
        run = 0 if i in taken else run + 1
        best = max(best, run)
    return best


def test_spikes_always_leave_gap_and_grow_with_score() -> None:
    import random

    from dtts_rl.config import GAP_SLOTS
    from dtts_rl.game import Game

    for score in (0, 5, 20, 40, 100):
        for seed in range(50):
            g = Game(2, rng=random.Random(seed).random)
            g.score = score
            g._generate_spikes()
            wall = g.spikes_left or g.spikes_right
            assert len(wall) == g.spike_count()  # liczba kolców rośnie z wynikiem
            assert _longest_free_run(g) >= GAP_SLOTS
