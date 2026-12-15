from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from dtts_rl.env import REWARD_COIN, DTTSEnv, relative_obs
from dtts_rl.evaluation import death_causes_cell, eval_row, evaluate, summarize, write_json
from dtts_rl.seeds import TEST_SEEDS, TRAIN_SEED_OFFSET, VALIDATION_SEEDS

ROOT = Path(__file__).resolve().parents[1]


class TrainEnv(gym.Wrapper):
    def __init__(self, seed: int, index: int, relative: bool, coin_reward: float = REWARD_COIN) -> None:
        super().__init__(DTTSEnv())
        self.base = TRAIN_SEED_OFFSET + seed * 1_000_000 + index * 100_000
        self.episode = 0
        self.relative = relative
        self.coin_reward = coin_reward

    def _obs(self, obs: np.ndarray) -> np.ndarray:
        return relative_obs(obs) if self.relative else obs

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=self.base + self.episode)
        self.episode += 1
        return self._obs(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(int(action))
        if not terminated and info["coin_collected"]:
            reward += (self.coin_reward - REWARD_COIN) * info["coin_collected"]
        return self._obs(obs), reward, terminated, truncated, info


class SB3Agent:
    def __init__(self, model, name: str, relative: bool) -> None:
        self.model = model
        self.name = name
        self.relative = relative

    def reset(self, seed: int | None = None) -> None:
        pass

    def act(self, obs: np.ndarray) -> int:
        x = relative_obs(obs) if self.relative else obs
        action, _ = self.model.predict(x, deterministic=True)
        return int(action)


class Validation(BaseCallback):
    def __init__(self, agent: SB3Agent, out: Path, interval: int, episodes: int) -> None:
        super().__init__()
        self.agent = agent
        self.out = out
        self.interval = interval
        self.seeds = VALIDATION_SEEDS[:episodes]
        self.next_eval = interval
        self.best_val, self.best_step = -math.inf, 0
        self.log: list[dict] = []
        self.t0 = time.perf_counter()

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.interval
            self.run()
        return True

    def run(self) -> None:
        s = summarize(evaluate(self.agent, self.seeds))
        is_best = s["return"]["mean"] > self.best_val
        if is_best:
            self.best_val, self.best_step = s["return"]["mean"], self.num_timesteps
            self.model.save(self.out / "best_model")
        self.log.append(eval_row(self.num_timesteps, 0, s, is_best))
        write_json(self.out / "eval_log.json", self.log)
        print(f"[{self.agent.name}] walidacja @ {self.num_timesteps}: zwrot {s['return']['mean']:.1f}  "
              f"wynik {s['score']['mean']:.1f}  ({time.perf_counter() - self.t0:.0f}s)"
              f"{'  *najlepszy*' if is_best else ''}", flush=True)


def build(env, seed: int, hidden: list[int]) -> PPO:
    return PPO("MlpPolicy", env, n_steps=512, batch_size=256, n_epochs=10, gamma=0.99, gae_lambda=0.95,
               learning_rate=3e-4, ent_coef=0.01, clip_range=0.2, policy_kwargs={"net_arch": list(hidden)},
               seed=seed, device="cpu", verbose=0)


def fmt(s: dict, key: str, digits: int = 1) -> str:
    return f"{s[key]['mean']:.{digits}f} ± {s[key]['std']:.{digits}f}"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser()
    p.add_argument("--total-steps", type=int, default=1_000_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--relative-spikes", action="store_true")
    p.add_argument("--coin-reward", type=float, default=REWARD_COIN)
    p.add_argument("--hidden", type=int, nargs="+", default=[128, 128])
    p.add_argument("--run-name", default=None)
    p.add_argument("--eval-interval", type=int, default=25_000)
    p.add_argument("--val-episodes", type=int, default=20)
    p.add_argument("--out", type=Path, default=ROOT / "results" / "sb3")
    args = p.parse_args()

    torch.set_num_threads(1)
    name = "ppo" + ("_rel" if args.relative_spikes else "") + ("" if args.coin_reward == REWARD_COIN else f"_c{args.coin_reward:g}")
    run_dir = args.out / (args.run_name or f"{name}_seed{args.seed}")
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"-> {run_dir}")

    env = DummyVecEnv([lambda i=i: TrainEnv(args.seed, i, args.relative_spikes, args.coin_reward)
                       for i in range(args.n_envs)])
    model = build(env, args.seed, args.hidden)
    agent = SB3Agent(model, name, args.relative_spikes)
    callback = Validation(agent, run_dir, args.eval_interval, args.val_episodes)
    t0 = time.perf_counter()
    model.learn(total_timesteps=args.total_steps, callback=callback)
    wall = round(time.perf_counter() - t0, 1)

    agent = SB3Agent(PPO.load(run_dir / "best_model", device="cpu"), name, args.relative_spikes)
    test = summarize(evaluate(agent, TEST_SEEDS))
    training = {"wall_time_s": wall, "best_val_return": callback.best_val, "best_step": callback.best_step}
    summary = {"algo": name, "config": vars(args), "training": training,
               "test_seeds": [TEST_SEEDS.start, TEST_SEEDS.stop - 1], "test": test}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str),
                                          encoding="utf-8")
    label = "PPO" + (" + względne kolce" if args.relative_spikes else "")
    if args.coin_reward != REWARD_COIN:
        label += f" + nagroda za monetę {args.coin_reward:g}"
    line = (f"| {label} (najlepszy checkpoint, krok {callback.best_step}) | {fmt(test, 'return')} | "
            f"{fmt(test, 'score', 2)} | {test['score']['median']:.0f} | {fmt(test, 'coins', 2)} | "
            f"{fmt(test, 'length')} | {100 * test['success_rate']:.1f}% | {death_causes_cell(test)} |")
    print(line)


if __name__ == "__main__":
    main()
