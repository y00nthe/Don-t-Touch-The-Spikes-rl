from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable

from .config import (
    BIRD_GRAVITY,
    BIRD_JUMP_STRENGTH,
    BIRD_SIZE,
    COIN_SIZE,
    HEIGHT,
    LEVELS,
    MAX_DT,
    GAP_SLOTS,
    MIN_FREE_SLOTS,
    SPIKE_DELAY_TIME,
    SPIKE_HEIGHT,
    SPIKE_HITBOX_MARGIN,
    SPIKE_SLOTS,
    SPIKE_WIDTH,
    WALL_MARGIN,
    WIDTH,
)

Rect = tuple[float, float, float, float]


def intersects(a: Rect, b: Rect) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah


@dataclass(frozen=True)
class StepEvents:
    bounced: bool = False
    coin_collected: bool = False
    died: bool = False
    death_cause: str = ""


NO_EVENTS = StepEvents()


class Bird:
    __slots__ = ("x", "y", "width", "height", "vx", "vy", "facing_right")

    def __init__(self, x: float, y: float) -> None:
        self.x = x
        self.y = y
        self.width = BIRD_SIZE
        self.height = BIRD_SIZE
        self.vx = 0
        self.vy = 0
        self.facing_right = True

    def bounds(self) -> Rect:
        return (self.x, self.y, self.width, self.height)

    def set_velocity_x(self, vx: float) -> None:
        self.vx = vx
        if vx != 0:
            self.facing_right = vx > 0

    def reverse_velocity_x(self) -> None:
        self.set_velocity_x(-self.vx)

    def jump(self) -> None:
        self.vy = BIRD_JUMP_STRENGTH

    def update(self, dt: float) -> None:
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.vy += BIRD_GRAVITY * dt


class Spike:
    __slots__ = ("x", "y", "left_side")

    def __init__(self, x: float, y: float, left_side: bool) -> None:
        self.x = x
        self.y = y
        self.left_side = left_side

    def hitbox(self) -> Rect:
        m = SPIKE_HITBOX_MARGIN
        return (self.x + m, self.y + m, SPIKE_WIDTH - 2 * m, SPIKE_HEIGHT - 2 * m)


class Coin:
    __slots__ = ("x", "y", "total_time")

    def __init__(self, x: float, y: float) -> None:
        self.x = x
        self.y = y
        self.total_time = 0

    def bounds(self) -> Rect:
        return (self.x, self.y, COIN_SIZE, COIN_SIZE)

    def update(self, dt: float) -> None:
        self.total_time += dt


class Game:
    def __init__(self, level: int = 2, rng: Callable[[], float] | None = None) -> None:
        self.difficulty = min(4, max(1, math.trunc(level) or 1))
        self.speed, self.spike_frequency = LEVELS[self.difficulty]
        self.rng = rng if rng is not None else random.random

        self.high_score = 0
        self.coins = 0

        self.restart_game()

    def restart_game(self) -> None:
        self.bird = Bird(WIDTH / 2 - 10, HEIGHT / 2 - 10)
        self.bird.set_velocity_x(self.speed)
        self.spikes_left: list[Spike] = []
        self.spikes_right: list[Spike] = []
        self.score = 0
        self.game_over = False
        self.started = False
        self.waiting_for_spikes = False
        self.spike_delay_timer = 0
        self.current_coin: Coin | None = None

        self._generate_spikes()
        self._spawn_coin()

    def spike_count(self) -> int:
        count = self.spike_frequency + self.score // 5
        return min(count, SPIKE_SLOTS - MIN_FREE_SLOTS)

    def _generate_spikes(self) -> None:
        left_side = self.bird.vx < 0
        slots = list(range(SPIKE_SLOTS))
        count = self.spike_count()
        # losowe okno GAP_SLOTS sąsiednich miejsc zostaje wolne
        gap = math.floor(self.rng() * (SPIKE_SLOTS - GAP_SLOTS + 1))
        slots = [s for s in slots if not gap <= s < gap + GAP_SLOTS]
        count = min(count, len(slots))

        for i in range(count):
            j = i + math.floor(self.rng() * (len(slots) - i))
            slots[i], slots[j] = slots[j], slots[i]
        chosen = sorted(slots[:count])

        x = 0 if left_side else WIDTH - SPIKE_WIDTH
        spikes = [Spike(x, WALL_MARGIN + slot * SPIKE_HEIGHT, left_side) for slot in chosen]

        if left_side:
            self.spikes_left = spikes
        else:
            self.spikes_right = spikes

    def _spawn_coin(self) -> None:
        size = COIN_SIZE
        min_x = 60
        max_x = WIDTH - 60 - size
        min_y = WALL_MARGIN + 40
        max_y = HEIGHT - WALL_MARGIN - 40 - size
        x = min_x + self.rng() * (max_x - min_x)
        y = min_y + self.rng() * (max_y - min_y)
        self.current_coin = Coin(x, y)

    def _check_spike_collision(self, spike: Spike) -> bool:
        return intersects(self.bird.bounds(), spike.hitbox())

    def _end_game(self) -> None:
        self.game_over = True
        if self.score > self.high_score:
            self.high_score = self.score

    def _on_wall_bounce(self) -> None:
        self.score += 1
        self.spikes_left = []
        self.spikes_right = []
        self.waiting_for_spikes = True
        self.spike_delay_timer = 0
        if self.current_coin is None and self.score % 3 == 0:
            self._spawn_coin()

    def update(self, dt: float) -> StepEvents:
        dt = min(max(dt, 0), MAX_DT)
        if self.current_coin is not None:
            self.current_coin.update(dt)

        if self.game_over or not self.started:
            return NO_EVENTS

        bird = self.bird
        bird.update(dt)

        for spike in (*self.spikes_left, *self.spikes_right):
            if self._check_spike_collision(spike):
                self._end_game()
                return StepEvents(died=True, death_cause="side_spike")

        if bird.y < WALL_MARGIN:
            self._end_game()
            return StepEvents(died=True, death_cause="ceiling")
        if bird.y + bird.height > HEIGHT - WALL_MARGIN:
            self._end_game()
            return StepEvents(died=True, death_cause="floor")

        bounced = False
        if bird.x <= 0:
            bird.x = 0
            bird.reverse_velocity_x()
            self._on_wall_bounce()
            bounced = True
        elif bird.x + bird.width >= WIDTH:
            bird.x = WIDTH - bird.width
            bird.reverse_velocity_x()
            self._on_wall_bounce()
            bounced = True

        coin_collected = False
        if self.current_coin is not None and intersects(bird.bounds(), self.current_coin.bounds()):
            self.coins += 1
            self.current_coin = None
            coin_collected = True

        if self.waiting_for_spikes:
            self.spike_delay_timer += dt
            if self.spike_delay_timer >= SPIKE_DELAY_TIME:
                self._generate_spikes()
                self.waiting_for_spikes = False

        return StepEvents(bounced=bounced, coin_collected=coin_collected, died=False)

    def start(self) -> None:
        if self.game_over:
            return
        self.started = True

    def jump(self) -> None:
        self.start()
        if self.game_over:
            return
        self.bird.jump()

    def snapshot(self) -> dict:
        b = self.bird
        c = self.current_coin
        return {
            "bird": [b.x, b.y, b.vx, b.vy, b.facing_right],
            "score": self.score,
            "highScore": self.high_score,
            "coins": self.coins,
            "gameOver": self.game_over,
            "started": self.started,
            "waitingForSpikes": self.waiting_for_spikes,
            "spikeDelayTimer": self.spike_delay_timer,
            "coin": None if c is None else [c.x, c.y, c.total_time],
            "spikesLeft": [s.y for s in self.spikes_left],
            "spikesRight": [s.y for s in self.spikes_right],
        }
