from __future__ import annotations

import math

import numpy as np

from .config import (
    BIRD_GRAVITY,
    BIRD_JUMP_STRENGTH,
    BIRD_SIZE,
    HEIGHT,
    LEVELS,
    SPIKE_HEIGHT,
    SPIKE_HITBOX_MARGIN,
    SPIKE_SLOTS,
    SPIKE_WIDTH,
    WALL_MARGIN,
)
from .env import DT, IDX_DIST, IDX_VY, IDX_Y, SLOTS, VY_SCALE, X_SCALE, Y_SCALE


class RandomAgent:
    name = "random"

    def __init__(self, p: float, seed: int | None = None) -> None:
        if not 0.0 <= p <= 1.0:
            raise ValueError("p musi należeć do [0, 1]")
        self.p = p
        self.rng = np.random.default_rng(seed)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray) -> int:
        return int(self.rng.random() < self.p)


class HeuristicAgent:
    name = "heuristic"

    def __init__(self, level: int = 2) -> None:
        speed, _ = LEVELS[level]
        self.step_px = speed * DT
        self.g_term = BIRD_GRAVITY * DT * DT / 2
        self.jump_v = BIRD_JUMP_STRENGTH * DT
        self.y_min = float(WALL_MARGIN)
        self.y_max = float(HEIGHT - WALL_MARGIN - BIRD_SIZE)
        self.danger_dist = SPIKE_HITBOX_MARGIN + (SPIKE_WIDTH - 2 * SPIKE_HITBOX_MARGIN)
        slot_top = WALL_MARGIN + SPIKE_HEIGHT * np.arange(SPIKE_SLOTS)
        self.slot_lo = slot_top + SPIKE_HITBOX_MARGIN - BIRD_SIZE
        self.slot_hi = slot_top + SPIKE_HEIGHT - SPIKE_HITBOX_MARGIN
        rise, v = 0.0, float(BIRD_JUMP_STRENGTH)
        while v < 0:
            rise -= v * DT
            v += BIRD_GRAVITY * DT
        self.jump_rise = rise
        self.post_bounce_frames = math.ceil(-BIRD_JUMP_STRENGTH / (BIRD_GRAVITY * DT)) + 2

    def reset(self, seed: int | None = None) -> None:
        pass

    def act(self, obs: np.ndarray) -> int:
        y = float(obs[IDX_Y]) * Y_SCALE
        vy = float(obs[IDX_VY]) * VY_SCALE
        dist = float(obs[IDX_DIST]) * X_SCALE
        occupied = np.flatnonzero(obs[SLOTS] > 0.5)

        n = max(1, math.ceil(dist / self.step_px - 1e-6))
        horizon = n + self.post_bounce_frames
        k = np.arange(1, horizon + 1, dtype=np.float64)
        j = np.append(np.arange(n, dtype=np.float64), np.inf)[:, None]

        y_free = y + vy * DT * k + self.g_term * k * (k - 1)
        y_free_at_j = np.concatenate(([y], y_free[: n - 1], [y]))[:, None]
        m = k[None, :] - j
        with np.errstate(invalid="ignore"):
            y_jump = y_free_at_j + self.jump_v * m + self.g_term * m * (m - 1)
        traj = np.where(m > 0, y_jump, y_free[None, :])

        margin = np.minimum(
            (traj - self.y_min).min(axis=1),
            (self.y_max - traj[:, :n]).min(axis=1),
        )
        if occupied.size:
            danger = dist - k[:n] * self.step_px < self.danger_dist
            danger = np.concatenate((danger, np.zeros(horizon - n, dtype=bool)))
            if danger.any():
                yd = traj[:, danger][:, :, None]
                gap = np.maximum(self.slot_lo[occupied] - yd, yd - self.slot_hi[occupied])
                margin = np.minimum(margin, gap.min(axis=(1, 2)))

        best = int(np.argmax(margin))
        if margin[best] >= 0:
            if best == 0 and margin[1:].max() >= margin[0]:
                return 0
            return int(best == 0)

        below_target = y > self._hover_target(occupied) and vy > 0
        return int(below_target and y - self.jump_rise > self.y_min + 1.0)

    def _hover_target(self, occupied: np.ndarray) -> float:
        if occupied.size == 0:
            return (self.y_min + self.y_max) / 2
        free = np.ones(SPIKE_SLOTS, dtype=bool)
        free[occupied] = False
        best_start, best_len, start = 0, 0, -1
        for i in range(SPIKE_SLOTS + 1):
            is_free = i < SPIKE_SLOTS and free[i]
            if is_free and start < 0:
                start = i
            if not is_free and start >= 0:
                if i - start > best_len:
                    best_start, best_len = start, i - start
                start = -1
        center = WALL_MARGIN + (best_start + best_len / 2) * SPIKE_HEIGHT
        return min(max(center - BIRD_SIZE / 2, self.y_min + self.jump_rise), self.y_max - 10)
