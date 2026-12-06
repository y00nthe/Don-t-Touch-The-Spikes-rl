from __future__ import annotations

import csv
import json
import math
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .env import OBS_DIM, DTTSEnv
from .evaluation import evaluate, summarize
from .seeds import TRAIN_SEED_OFFSET, VALIDATION_SEEDS


@dataclass
class DQNConfig:
    double: bool = False
    n_step: int = 1
    dueling: bool = False
    total_steps: int = 1_000_000
    hidden: tuple[int, ...] = (128, 128)
    gamma: float = 0.99
    lr: float = 1e-4
    batch_size: int = 128
    buffer_size: int = 200_000
    learning_starts: int = 20_000
    train_freq: int = 4
    target_update_interval: int = 5_000
    huber_delta: float = 1.0
    reward_scale: float = 1.0
    max_grad_norm: float = 10.0
    eps_start: float = 1.0
    eps_end: float = 0.02
    eps_decay_steps: int = 300_000
    explore_jump_prob: float = 0.1
    eval_interval: int = 25_000
    val_episodes: int = 20
    level: int = 2
    seed: int = 0
    device: str = "cpu"
    log_every_episodes: int = 50

    def epsilon(self, step: int) -> float:
        frac = min(1.0, step / self.eps_decay_steps)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    @property
    def algo(self) -> str:
        return algo_name(self.double, self.n_step, self.dueling)


def variant_label(algo: str) -> str:
    parts = algo.split("_")
    label = "Double DQN" if parts[0] == "ddqn" else "DQN"
    for part in parts[1:]:
        if part.startswith("n") and part[1:].isdigit():
            label += f" + n-step (n = {part[1:]})"
        elif part == "dueling":
            label += " + dueling"
    return label


def algo_name(double: bool, n_step: int = 1, dueling: bool = False) -> str:
    name = "ddqn" if double else "dqn"
    if n_step > 1:
        name += f"_n{n_step}"
    if dueling:
        name += "_dueling"
    return name


class QNetwork(nn.Module):
    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        n_actions: int = 2,
        hidden: Iterable[int] = (128, 128),
        dueling: bool = False,
    ) -> None:
        super().__init__()
        hidden = list(hidden)
        self.dueling = dueling
        trunk_sizes = hidden[:-1] if dueling else hidden
        layers: list[nn.Module] = []
        prev = obs_dim
        for h in trunk_sizes:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        if dueling:
            last = hidden[-1]
            self.net = nn.Sequential(*layers)
            self.value = nn.Sequential(nn.Linear(prev, last), nn.ReLU(), nn.Linear(last, 1))
            self.advantage = nn.Sequential(nn.Linear(prev, last), nn.ReLU(), nn.Linear(last, n_actions))
        else:
            layers.append(nn.Linear(prev, n_actions))
            self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.dueling:
            return self.net(x)
        h = self.net(x)
        a = self.advantage(h)
        return self.value(h) + a - a.mean(dim=1, keepdim=True)


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int = OBS_DIM, seed: int | None = None) -> None:
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.discounts = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.size

    def add(self, obs, action: int, reward: float, next_obs, terminated: bool, discount: float) -> None:
        i = self.pos
        self.obs[i] = obs
        self.next_obs[i] = next_obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.dones[i] = float(terminated)
        self.discounts[i] = discount
        self.pos = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, ...]:
        idx = self.rng.integers(0, self.size, size=batch_size)

        def to(a: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(a[idx], device=device)

        return (to(self.obs), to(self.actions), to(self.rewards), to(self.next_obs), to(self.dones),
                to(self.discounts))


class NStepAccumulator:
    def __init__(self, n: int, gamma: float) -> None:
        if n < 1:
            raise ValueError("n musi być >= 1")
        self.n = n
        self.gamma = gamma
        self.queue: deque[tuple[np.ndarray, int, float]] = deque()

    def push(self, obs, action: int, reward: float, next_obs, terminated: bool, truncated: bool) -> list[tuple]:
        self.queue.append((obs, action, reward))
        out = []
        if terminated or truncated:
            while self.queue:
                out.append(self._pop(next_obs, terminated))
        elif len(self.queue) == self.n:
            out.append(self._pop(next_obs, False))
        return out

    def _pop(self, next_obs, terminated: bool) -> tuple:
        ret, discount = 0.0, 1.0
        for _, _, r in self.queue:
            ret += discount * r
            discount *= self.gamma
        obs, action, _ = self.queue.popleft()
        return obs, action, ret, next_obs, terminated, discount


def td_targets(
    online: QNetwork,
    target: QNetwork,
    rewards: torch.Tensor,
    next_obs: torch.Tensor,
    dones: torch.Tensor,
    gamma: float | torch.Tensor,
    double: bool,
) -> torch.Tensor:
    with torch.no_grad():
        q_next_target = target(next_obs)
        if double:
            best = online(next_obs).argmax(dim=1, keepdim=True)
            q_next = q_next_target.gather(1, best).squeeze(1)
        else:
            q_next = q_next_target.max(dim=1).values
        return rewards + gamma * (1.0 - dones) * q_next


class DQNAgent:
    def __init__(self, network: QNetwork, name: str = "dqn", device: str = "cpu") -> None:
        self.q = network.to(device).eval()
        self.name = name
        self.device = torch.device(device)

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "DQNAgent":
        ckpt = torch.load(path, map_location=device, weights_only=False)
        cfg = ckpt["config"]
        net = QNetwork(hidden=cfg["hidden"], dueling=cfg["dueling"])
        net.load_state_dict(ckpt["state_dict"])
        return cls(net, name=algo_name(cfg["double"], cfg["n_step"], cfg["dueling"]), device=device)

    def reset(self, seed: int | None = None) -> None:
        pass

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> int:
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        return int(self.q(x).argmax(dim=1).item())


@dataclass
class TrainResult:
    best_val_return: float
    best_step: int
    episodes: int
    wall_time_s: float
    files: dict[str, str] = field(default_factory=dict)


def save_checkpoint(path: Path, net: QNetwork, cfg: DQNConfig, step: int, extra: dict | None = None) -> None:
    torch.save({"state_dict": net.state_dict(), "config": asdict(cfg), "step": step, **(extra or {})}, path)


def train(cfg: DQNConfig, out_dir: str | Path, verbose: bool = True) -> TrainResult:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = torch.device(cfg.device)

    online = QNetwork(hidden=cfg.hidden, dueling=cfg.dueling).to(device)
    target = QNetwork(hidden=cfg.hidden, dueling=cfg.dueling).to(device)
    target.load_state_dict(online.state_dict())
    target.eval()
    optimizer = torch.optim.Adam(online.parameters(), lr=cfg.lr)
    buffer = ReplayBuffer(cfg.buffer_size, seed=cfg.seed)
    nstep = NStepAccumulator(cfg.n_step, cfg.gamma)
    greedy = DQNAgent(online, name=cfg.algo, device=cfg.device)
    val_seeds = VALIDATION_SEEDS[: cfg.val_episodes]

    ep_file = (out / "train_episodes.csv").open("w", newline="", encoding="utf-8")
    ep_log = csv.writer(ep_file)
    ep_log.writerow(["episode", "step", "seed", "return", "score", "length", "coins", "epsilon", "loss", "death_cause"])
    ev_file = (out / "eval_log.csv").open("w", newline="", encoding="utf-8")
    ev_log = csv.writer(ev_file)
    ev_log.writerow(["step", "episodes", "return_mean", "return_std", "score_mean", "length_mean", "coins_mean",
                     "success_rate", "best"])

    env = DTTSEnv(level=cfg.level)
    episode = 0
    obs, _ = env.reset(seed=TRAIN_SEED_OFFSET + cfg.seed * 1_000_000 + episode)
    ep_ret, ep_losses = 0.0, []
    best_val, best_step = -math.inf, 0
    recent: list[tuple[float, int]] = []
    t0 = time.perf_counter()

    for step in range(1, cfg.total_steps + 1):
        eps = cfg.epsilon(step)
        if rng.random() < eps:
            action = int(rng.random() < cfg.explore_jump_prob)
        else:
            online.eval()
            action = greedy.act(obs)

        next_obs, reward, terminated, truncated, info = env.step(action)
        for transition in nstep.push(obs, action, reward * cfg.reward_scale, next_obs, terminated, truncated):
            buffer.add(*transition)
        ep_ret += reward
        obs = next_obs

        if step >= cfg.learning_starts and len(buffer) > 0 and step % cfg.train_freq == 0:
            online.train()
            o, a, r, o2, d, disc = buffer.sample(cfg.batch_size, device)
            q = online(o).gather(1, a.unsqueeze(1)).squeeze(1)
            y = td_targets(online, target, r, o2, d, disc, cfg.double)
            loss = F.huber_loss(q, y, delta=cfg.huber_delta)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(online.parameters(), cfg.max_grad_norm)
            optimizer.step()
            ep_losses.append(loss.item())

        if step % cfg.target_update_interval == 0:
            target.load_state_dict(online.state_dict())

        if terminated or truncated:
            loss_mean = float(np.mean(ep_losses)) if ep_losses else float("nan")
            ep_log.writerow([episode, step, TRAIN_SEED_OFFSET + cfg.seed * 1_000_000 + episode,
                             round(ep_ret, 4), info["score"], info["steps"], info["coins"], round(eps, 5),
                             loss_mean, info["death_cause"] if terminated else ""])
            recent.append((ep_ret, info["score"]))
            episode += 1
            if verbose and episode % cfg.log_every_episodes == 0:
                ep_file.flush()
                r_mean = np.mean([x[0] for x in recent])
                s_mean = np.mean([x[1] for x in recent])
                print(f"[{cfg.algo}] krok {step:>8} ep {episode:>6}  eps={eps:.3f}  "
                      f"zwrot {r_mean:8.1f}  wynik {s_mean:5.1f}  ({time.perf_counter() - t0:.0f}s)", flush=True)
                recent.clear()
            obs, _ = env.reset(seed=TRAIN_SEED_OFFSET + cfg.seed * 1_000_000 + episode)
            ep_ret, ep_losses = 0.0, []

        if step % cfg.eval_interval == 0 or step == cfg.total_steps:
            online.eval()
            s = summarize(evaluate(greedy, val_seeds, level=cfg.level))
            is_best = s["return"]["mean"] > best_val
            if is_best:
                best_val, best_step = s["return"]["mean"], step
                save_checkpoint(out / "best_model.pt", online, cfg, step, {"val": s})
            ev_log.writerow([step, episode, s["return"]["mean"], s["return"]["std"], s["score"]["mean"],
                             s["length"]["mean"], s["coins"]["mean"], s["success_rate"], int(is_best)])
            ev_file.flush()
            if verbose:
                print(f"[{cfg.algo}] walidacja @ {step}: zwrot {s['return']['mean']:.1f}  "
                      f"wynik {s['score']['mean']:.1f}  sukces {100 * s['success_rate']:.0f}%"
                      f"{'  *najlepszy*' if is_best else ''}", flush=True)

    save_checkpoint(out / "final_model.pt", online, cfg, cfg.total_steps)
    ep_file.close()
    ev_file.close()
    return TrainResult(
        best_val_return=best_val,
        best_step=best_step,
        episodes=episode,
        wall_time_s=round(time.perf_counter() - t0, 1),
        files={k: str(out / v) for k, v in {
            "config": "config.json", "train_log": "train_episodes.csv", "eval_log": "eval_log.csv",
            "best_model": "best_model.pt", "final_model": "final_model.pt"}.items()},
    )
