from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import (
    BIRD_JUMP_STRENGTH,
    BIRD_SIZE,
    HEIGHT,
    SPIKE_HEIGHT,
    SPIKE_SLOTS,
    WALL_MARGIN,
    WIDTH,
)
from .game import Game
from .rng import SeededRng

DT = 1 / 60
MAX_EPISODE_STEPS = 10_000

REWARD_DEATH = -100.0
REWARD_ALIVE = 0.1
REWARD_COIN = 10.0

OBS_DIM = 3 + SPIKE_SLOTS + 2
IDX_Y = 0
IDX_DIST = 1
IDX_VY = 2
SLOTS = slice(3, 3 + SPIKE_SLOTS)
IDX_COIN_X = 3 + SPIKE_SLOTS
IDX_COIN_Y = IDX_COIN_X + 1
NO_COIN = -1.0

Y_SCALE = float(HEIGHT)
X_SCALE = float(WIDTH)
VY_SCALE = float(-BIRD_JUMP_STRENGTH)


RELATIVE_HALF = SPIKE_SLOTS // 2


def relative_obs(obs: np.ndarray) -> np.ndarray:
    out = obs.copy()
    y = float(obs[IDX_Y]) * Y_SCALE
    centre = int(round((y + BIRD_SIZE / 2 - WALL_MARGIN - SPIKE_HEIGHT / 2) / SPIKE_HEIGHT))
    slots = obs[SLOTS]
    for j in range(SPIKE_SLOTS):
        i = centre - RELATIVE_HALF + j
        out[SLOTS.start + j] = 1.0 if i < 0 or i >= SPIKE_SLOTS else slots[i]
    return out


class DTTSEnv(gym.Env):
    metadata = {"render_modes": [], "render_fps": 60}

    def __init__(self, level: int = 2, max_episode_steps: int = MAX_EPISODE_STEPS) -> None:
        super().__init__()
        self.level = level
        self.max_episode_steps = max_episode_steps
        self.action_space = spaces.Discrete(2)

        low = np.full(OBS_DIM, -1.0, dtype=np.float32)
        high = np.full(OBS_DIM, 1.0, dtype=np.float32)
        low[IDX_Y], low[SLOTS] = 0.0, 0.0
        high[IDX_VY] = 3.0
        self.observation_space = spaces.Box(low, high, dtype=np.float32)

        self.game: Game | None = None
        self._rng: SeededRng | None = None
        self.steps = 0
        self.episode_coins = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = SeededRng(seed)
        elif self._rng is None:
            self._rng = SeededRng(int(self.np_random.integers(0, 2**32)))
        self.game = Game(self.level, rng=self._rng)
        self.game.start()
        self.steps = 0
        self.episode_coins = 0
        return self._observation(), self._info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.game is None:
            raise RuntimeError("Wywołaj reset() przed step().")
        if self.game.game_over:
            raise RuntimeError("Epizod zakończony – wywołaj reset().")

        if int(action) == 1:
            self.game.jump()
        events = self.game.update(DT)
        self.steps += 1

        if events.died:
            reward = REWARD_DEATH
        else:
            reward = REWARD_ALIVE + REWARD_COIN * events.coin_collected
            self.episode_coins += events.coin_collected

        terminated = events.died
        truncated = not terminated and self.steps >= self.max_episode_steps
        info = self._info()
        info.update(bounced=events.bounced, coin_collected=events.coin_collected, died=events.died,
                    death_cause=events.death_cause)
        return self._observation(), reward, terminated, truncated, info

    def _observation(self) -> np.ndarray:
        g = self.game
        b = g.bird
        obs = np.zeros(OBS_DIM, dtype=np.float32)

        moving_right = b.vx > 0
        dist = WIDTH - (b.x + BIRD_SIZE) if moving_right else b.x
        obs[IDX_Y] = b.y / Y_SCALE
        obs[IDX_DIST] = dist / X_SCALE
        obs[IDX_VY] = b.vy / VY_SCALE

        wall = g.spikes_right if moving_right else g.spikes_left
        for spike in wall:
            obs[3 + round((spike.y - WALL_MARGIN) / SPIKE_HEIGHT)] = 1.0

        c = g.current_coin
        if c is None:
            obs[IDX_COIN_X] = obs[IDX_COIN_Y] = NO_COIN
        else:
            obs[IDX_COIN_X] = c.x / X_SCALE
            obs[IDX_COIN_Y] = c.y / Y_SCALE
        return obs

    def _info(self) -> dict[str, Any]:
        return {"score": self.game.score, "coins": self.episode_coins, "steps": self.steps}
