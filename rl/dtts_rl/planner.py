from __future__ import annotations

import math

import numpy as np

from .config import (
    BIRD_GRAVITY,
    BIRD_JUMP_STRENGTH,
    BIRD_SIZE,
    HEIGHT,
    LEVELS,
    SPIKE_DELAY_TIME,
    SPIKE_HEIGHT,
    SPIKE_HITBOX_MARGIN,
    SPIKE_SLOTS,
    SPIKE_WIDTH,
    WALL_MARGIN,
    WIDTH,
)
from .env import DT, IDX_DIST, IDX_VY, IDX_Y, SLOTS, VY_SCALE, X_SCALE, Y_SCALE

Y_MIN = float(WALL_MARGIN)
Y_MAX = float(HEIGHT - WALL_MARGIN - BIRD_SIZE)
Y_CENTRE = (Y_MIN + Y_MAX) / 2
DANGER_DIST = SPIKE_HITBOX_MARGIN + (SPIKE_WIDTH - 2 * SPIKE_HITBOX_MARGIN)
SLOT_TOP = WALL_MARGIN + SPIKE_HEIGHT * np.arange(SPIKE_SLOTS)
SLOT_LO = SLOT_TOP + SPIKE_HITBOX_MARGIN - BIRD_SIZE
SLOT_HI = SLOT_TOP + SPIKE_HEIGHT - SPIKE_HITBOX_MARGIN
POST_FRAMES = math.ceil(SPIKE_DELAY_TIME / DT) + 2
VY_STEP = BIRD_GRAVITY * DT
# y z obserwacji (float32) różni się od prawdziwego o ~1e-5 px
EPS = 0.1
CLEARANCE_CAP = 4.0
CLEARANCE_WEIGHT = 1000.0


class ValuePlannerAgent:
    name = "value_planner"

    def __init__(self, level: int = 2, y_res: float = 1.0, max_s: int = 64, vy_weight: float = 0.02,
                 cache_size: int = 4) -> None:
        speed, _ = LEVELS[level]
        self.step_px = speed * DT
        self.y_res = y_res
        self.vy_weight = vy_weight
        self.ys = np.arange(Y_MIN, Y_MAX + 1e-9, y_res)
        self.max_s = max_s
        # vy zawsze leży na siatce: skok + s * g * dt
        self.vys = BIRD_JUMP_STRENGTH + VY_STEP * np.arange(max_s)
        self.max_t = math.ceil((WIDTH - BIRD_SIZE) / self.step_px) + POST_FRAMES + 2
        self.cache: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}
        self.cache_size = cache_size
        self.tables_built = 0

    def reset(self, seed: int | None = None) -> None:
        pass

    def _danger(self, t_after: int) -> bool:
        r_after = t_after - POST_FRAMES
        # r_after = -1: klatka zapasu na wypadek zaokrąglenia momentu odbicia
        return r_after >= -1 and r_after * self.step_px < DANGER_DIST

    def _child_values(self, c_prev: np.ndarray, k_prev: np.ndarray, t: int, y: np.ndarray, s: np.ndarray,
                      occupied: np.ndarray) -> tuple[np.ndarray, ...]:
        out = []
        danger = occupied.size > 0 and self._danger(t - 1)
        shape = np.broadcast_shapes(y.shape, s.shape)
        for action in (0, 1):
            if action == 0:
                ny = y + (BIRD_JUMP_STRENGTH + VY_STEP * s) * DT
                ns = np.minimum(s + 1, self.max_s - 1)
            else:
                ny = np.broadcast_to(y + BIRD_JUMP_STRENGTH * DT, shape)
                ns = np.ones_like(s)
            idx = np.clip(np.rint((ny - Y_MIN) / self.y_res).astype(np.int64), 0, self.ys.size - 1)
            c = c_prev[idx, ns].astype(np.float64)
            k = k_prev[idx, ns].astype(np.float64)
            if danger:
                clr = np.max(np.stack([SLOT_LO[occupied] - EPS - ny[..., None],
                                       ny[..., None] - SLOT_HI[occupied] - EPS]), axis=0).min(axis=-1)
                c = np.minimum(c, np.where(clr > 0, np.minimum(clr, CLEARANCE_CAP), -np.inf))
            alive = (ny >= Y_MIN + EPS) & (ny <= Y_MAX - EPS)
            out += [np.where(alive, c, -np.inf), k]
        return tuple(out)

    @staticmethod
    def _score(c: np.ndarray, k: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(c), CLEARANCE_WEIGHT * c - k, -np.inf)

    def _table(self, occupied: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        key = occupied.astype(np.int16).tobytes()
        if key in self.cache:
            return self.cache[key]
        ny, ns = self.ys.size, self.max_s
        C = np.empty((self.max_t + 1, ny, ns), dtype=np.float32)
        K = np.empty((self.max_t + 1, ny, ns), dtype=np.float32)
        C[0] = CLEARANCE_CAP
        K[0] = np.abs(self.ys - Y_CENTRE)[:, None] + self.vy_weight * np.abs(self.vys)[None, :]
        y = self.ys[:, None]
        s = np.arange(ns)[None, :]
        for t in range(1, self.max_t + 1):
            c0, k0, c1, k1 = self._child_values(C[t - 1], K[t - 1], t, y, s, occupied)
            jump = self._score(c1, k1) > self._score(c0, k0)
            C[t] = np.where(jump, c1, c0)
            K[t] = np.where(jump, k1, k0)
        if len(self.cache) >= self.cache_size:
            self.cache.pop(next(iter(self.cache)))
        self.cache[key] = (C, K)
        self.tables_built += 1
        return C, K

    def action_scores(self, obs: np.ndarray) -> np.ndarray:
        y = float(obs[IDX_Y]) * Y_SCALE
        vy = float(obs[IDX_VY]) * VY_SCALE
        dist = float(obs[IDX_DIST]) * X_SCALE
        occupied = np.flatnonzero(obs[SLOTS] > 0.5)
        s = int(np.clip(round((vy - BIRD_JUMP_STRENGTH) / VY_STEP), 0, self.max_s - 1))
        t = int(np.clip(round(dist / self.step_px) + POST_FRAMES, 1, self.max_t))
        C, K = self._table(occupied)
        c0, k0, c1, k1 = self._child_values(C[t - 1], K[t - 1], t, np.array([y]), np.array([s]), occupied)
        return np.array([self._score(c0, k0)[0], self._score(c1, k1)[0]])

    def act(self, obs: np.ndarray) -> int:
        q = self.action_scores(obs)
        return int(q[1] > q[0])
