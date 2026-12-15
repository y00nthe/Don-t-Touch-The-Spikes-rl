from __future__ import annotations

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

from .env import OBS_DIM, REWARD_ALIVE, REWARD_COIN, REWARD_DEATH, DTTSEnv, relative_obs
from .demos import Demos, acceptable_actions
from .evaluation import eval_row, evaluate, summarize, write_json
from .seeds import TRAIN_SEED_OFFSET, VALIDATION_SEEDS


@dataclass
class DQNConfig:
    double: bool = False
    n_step: int = 1
    dueling: bool = False
    relative_spikes: bool = False
    action_repeat: int = 1
    prioritized: bool = False
    per_alpha: float = 0.6
    per_beta_start: float = 0.4
    coin_reward: float = REWARD_COIN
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
    demos: str = ""
    demo_ratio: float = 0.25
    demo_margin: float = 0.8
    demo_lambda: float = 1.0
    demo_delta: float = 20.0
    demo_pretrain_steps: int = 50_000

    def epsilon(self, step: int) -> float:
        frac = min(1.0, step / self.eps_decay_steps)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    @property
    def algo(self) -> str:
        return algo_name(self.double, self.n_step, self.dueling, self.relative_spikes, self.coin_reward,
                         self.prioritized, self.action_repeat, bool(self.demos))


def variant_label(algo: str) -> str:
    parts = algo.split("_")
    label = {"ddqn": "Double DQN", "ppo": "PPO"}.get(parts[0], "DQN")
    for part in parts[1:]:
        if part.startswith("n") and part[1:].isdigit():
            label += f" + n-step (n = {part[1:]})"
        elif part == "dueling":
            label += " + dueling"
        elif part == "per":
            label += " + prioritized replay"
        elif part == "rel":
            label += " + względne kolce"
        elif part.startswith("r") and part[1:].isdigit():
            label += f" + powtarzanie akcji (k = {part[1:]})"
        elif part == "dqfd":
            label += " + demonstracje (DQfD)"
        elif part.startswith("c") and part[1:].isdigit():
            label += f" + nagroda za monetę {part[1:]}"
    return label


def algo_name(double: bool, n_step: int = 1, dueling: bool = False, relative_spikes: bool = False,
              coin_reward: float = REWARD_COIN, prioritized: bool = False, action_repeat: int = 1, dqfd: bool = False) -> str:
    name = "ddqn" if double else "dqn"
    if n_step > 1:
        name += f"_n{n_step}"
    if dueling:
        name += "_dueling"
    if dqfd:
        name += "_dqfd"
    if prioritized:
        name += "_per"
    if relative_spikes:
        name += "_rel"
    if action_repeat > 1:
        name += f"_r{action_repeat}"
    if coin_reward != REWARD_COIN:
        name += f"_c{coin_reward:g}"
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


class PrioritizedReplayBuffer(ReplayBuffer):
    def __init__(self, capacity: int, alpha: float, obs_dim: int = OBS_DIM, seed: int | None = None) -> None:
        super().__init__(capacity, obs_dim, seed)
        self.alpha = alpha
        self.leaves = 1 << (capacity - 1).bit_length()
        self.tree = np.zeros(2 * self.leaves, dtype=np.float64)
        self.max_priority = 1.0

    def _set(self, idx: np.ndarray, values: np.ndarray) -> None:
        pos = np.asarray(idx) + self.leaves
        self.tree[pos] = values
        pos = np.unique(pos // 2)
        while pos[0] >= 1:
            self.tree[pos] = self.tree[2 * pos] + self.tree[2 * pos + 1]
            if pos[0] == 1:
                break
            pos = np.unique(pos // 2)

    def add(self, obs, action: int, reward: float, next_obs, terminated: bool, discount: float) -> None:
        i = self.pos
        super().add(obs, action, reward, next_obs, terminated, discount)
        self._set(np.array([i]), np.array([self.max_priority ** self.alpha]))

    def sample(self, batch_size: int, device: torch.device, beta: float = 1.0) -> tuple[torch.Tensor, ...]:
        total = self.tree[1]
        targets = (np.arange(batch_size) + self.rng.random(batch_size)) * total / batch_size
        pos = np.ones(batch_size, dtype=np.int64)
        while pos[0] < self.leaves:
            left = 2 * pos
            right = targets > self.tree[left]
            targets = np.where(right, targets - self.tree[left], targets)
            pos = np.where(right, left + 1, left)
        idx = np.minimum(pos - self.leaves, self.size - 1)
        probs = np.maximum(self.tree[idx + self.leaves], 1e-12) / total
        weights = (self.size * probs) ** (-beta)
        weights /= weights.max()

        def to(a: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(a[idx], device=device)

        return (to(self.obs), to(self.actions), to(self.rewards), to(self.next_obs), to(self.dones),
                to(self.discounts), idx, torch.as_tensor(weights, dtype=torch.float32, device=device))

    def update(self, idx: np.ndarray, errors: np.ndarray) -> None:
        priorities = np.abs(errors) + 1e-6
        self.max_priority = max(self.max_priority, float(priorities.max()))
        self._set(idx, priorities ** self.alpha)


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
    def __init__(self, network: QNetwork, name: str = "dqn", device: str = "cpu",
                 relative_spikes: bool = False, action_repeat: int = 1) -> None:
        self.q = network.to(device).eval()
        self.name = name
        self.device = torch.device(device)
        self.relative_spikes = relative_spikes
        self.action_repeat = action_repeat
        self.frame = 0

    def prep(self, obs: np.ndarray) -> np.ndarray:
        if self.relative_spikes:
            obs = relative_obs(obs)
        return obs

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "DQNAgent":
        ckpt = torch.load(path, map_location=device, weights_only=False)
        cfg = ckpt["config"]
        rel = cfg.get("relative_spikes", False)
        repeat = cfg.get("action_repeat", 1)
        net = QNetwork(obs_dim=OBS_DIM, hidden=cfg["hidden"], dueling=cfg["dueling"])
        net.load_state_dict(ckpt["state_dict"])
        name = algo_name(cfg["double"], cfg["n_step"], cfg["dueling"], rel, cfg.get("coin_reward", REWARD_COIN),
                         cfg.get("prioritized", False), repeat, bool(cfg.get("demos", "")))
        return cls(net, name=name, device=device, relative_spikes=rel, action_repeat=repeat)

    def reset(self, seed: int | None = None) -> None:
        self.frame = 0

    def act(self, obs: np.ndarray) -> int:
        decide = self.frame % self.action_repeat == 0
        self.frame += 1
        return self.greedy(obs) if decide else 0

    @torch.no_grad()
    def greedy(self, obs: np.ndarray) -> int:
        x = torch.as_tensor(self.prep(obs), dtype=torch.float32, device=self.device).unsqueeze(0)
        return int(self.q(x).argmax(dim=1).item())


def training_reward(cfg: DQNConfig, terminated: bool, coin: bool) -> float:
    return REWARD_DEATH if terminated else REWARD_ALIVE + cfg.coin_reward * coin


class DemoBuffer(ReplayBuffer):
    def __init__(self, demos: Demos, cfg: DQNConfig, prep, obs_dim: int) -> None:
        if cfg.action_repeat != 1:
            raise ValueError("demonstracje wymagają action_repeat = 1")
        super().__init__(len(demos), obs_dim=obs_dim, seed=cfg.seed + 7)
        nstep = NStepAccumulator(cfg.n_step, cfg.gamma)
        for i in range(len(demos)):
            o, o2 = demos.obs[i], demos.next_obs[i]
            r = training_reward(cfg, bool(demos.terminated[i]), bool(demos.coin[i]))
            # i-te przejście w buforze zaczyna się w i-tym kroku demonstracji
            for t in nstep.push(prep(o), int(demos.action[i]), r * cfg.reward_scale, prep(o2),
                                bool(demos.terminated[i]), bool(demos.truncated[i])):
                self.add(*t)
        assert self.size == len(demos)
        self.ok = acceptable_actions(demos.q, cfg.demo_delta)

    def sample(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, ...]:
        idx = self.rng.integers(0, self.size, size=batch_size)

        def to(a: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(a[idx], device=device)

        return (to(self.obs), to(self.actions), to(self.rewards), to(self.next_obs), to(self.dones),
                to(self.discounts), to(self.ok))


def margin_loss(q: torch.Tensor, ok: torch.Tensor, margin: float) -> torch.Tensor:
    best_ok = q.masked_fill(~ok, -torch.inf).max(dim=1).values
    augmented = (q + margin * (~ok).float()).max(dim=1).values
    return (augmented - best_ok).mean()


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

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = torch.device(cfg.device)

    dim = OBS_DIM
    online = QNetwork(obs_dim=dim, hidden=cfg.hidden, dueling=cfg.dueling).to(device)
    target = QNetwork(obs_dim=dim, hidden=cfg.hidden, dueling=cfg.dueling).to(device)
    target.load_state_dict(online.state_dict())
    target.eval()
    optimizer = torch.optim.Adam(online.parameters(), lr=cfg.lr)
    if cfg.prioritized:
        buffer = PrioritizedReplayBuffer(cfg.buffer_size, cfg.per_alpha, obs_dim=dim, seed=cfg.seed)
    else:
        buffer = ReplayBuffer(cfg.buffer_size, obs_dim=dim, seed=cfg.seed)
    nstep = NStepAccumulator(cfg.n_step, cfg.gamma)
    greedy = DQNAgent(online, name=cfg.algo, device=cfg.device, relative_spikes=cfg.relative_spikes,
                      action_repeat=cfg.action_repeat)
    prep = greedy.prep
    val_seeds = VALIDATION_SEEDS[: cfg.val_episodes]

    eval_log: list[dict] = []

    demo_buf = DemoBuffer(Demos.load(cfg.demos), cfg, prep, dim) if cfg.demos else None
    n_demo = int(round(cfg.batch_size * cfg.demo_ratio)) if demo_buf is not None else 0

    def learn_step(step: int) -> float:
        # step = 0: pretrening, minipaczka tylko z demonstracji
        online.train()
        n_agent = 0 if step == 0 else cfg.batch_size - n_demo
        parts, weights, per = [], [], None
        if n_agent:
            if cfg.prioritized:
                beta = cfg.per_beta_start + (1.0 - cfg.per_beta_start) * step / cfg.total_steps
                *batch, idx, w = buffer.sample(n_agent, device, beta)
                per = idx
            else:
                batch = buffer.sample(n_agent, device)
                w = torch.ones(n_agent, device=device)
            parts.append(batch)
            weights.append(w)
        nd = cfg.batch_size if step == 0 else n_demo
        ok = None
        if nd:
            *batch, ok = demo_buf.sample(nd, device)
            parts.append(batch)
            weights.append(torch.ones(nd, device=device))
        o, a, r, o2, d, disc = (torch.cat(x) for x in zip(*parts))
        q_all = online(o)
        q = q_all.gather(1, a.unsqueeze(1)).squeeze(1)
        y = td_targets(online, target, r, o2, d, disc, cfg.double)
        loss = (torch.cat(weights) * F.huber_loss(q, y, delta=cfg.huber_delta, reduction="none")).mean()
        if ok is not None:
            loss = loss + cfg.demo_lambda * margin_loss(q_all[-nd:], ok, cfg.demo_margin)
        if per is not None:
            buffer.update(per, (q[:n_agent] - y[:n_agent]).detach().cpu().numpy())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(online.parameters(), cfg.max_grad_norm)
        optimizer.step()
        return float(loss.item())

    if demo_buf is not None:
        target_every = max(1, cfg.target_update_interval // cfg.train_freq)
        for k in range(1, cfg.demo_pretrain_steps + 1):
            learn_step(0)
            if k % target_every == 0:
                target.load_state_dict(online.state_dict())
        target.load_state_dict(online.state_dict())
        online.eval()
        s0 = summarize(evaluate(greedy, val_seeds, level=cfg.level))
        eval_log.append(eval_row(0, 0, s0, False))
        write_json(out / "eval_log.json", eval_log)
        if verbose:
            print(f"[{cfg.algo}] po pretreningu na {len(demo_buf)} przejściach eksperta: "
                  f"zwrot {s0['return']['mean']:.1f}  wynik {s0['score']['mean']:.1f}", flush=True)

    env = DTTSEnv(level=cfg.level)
    episode = 0
    obs, _ = env.reset(seed=TRAIN_SEED_OFFSET + cfg.seed * 1_000_000 + episode)
    ep_ret = 0.0
    frame, block_obs, block_action, block_reward = 0, obs, 0, 0.0
    best_val, best_step = -math.inf, 0
    recent: list[tuple[float, int]] = []
    t0 = time.perf_counter()

    for step in range(1, cfg.total_steps + 1):
        eps = cfg.epsilon(step)
        if frame == 0:
            if rng.random() < eps:
                action = int(rng.random() < cfg.explore_jump_prob)
            else:
                online.eval()
                action = greedy.greedy(obs)
            block_obs, block_action, block_reward = obs, action, 0.0
        else:
            action = 0

        next_obs, reward, terminated, truncated, info = env.step(action)
        train_reward = training_reward(cfg, terminated, info["coin_collected"])
        block_reward += train_reward
        frame += 1
        if terminated or truncated or frame == cfg.action_repeat:
            for transition in nstep.push(prep(block_obs), block_action, block_reward * cfg.reward_scale,
                                         prep(next_obs), terminated, truncated):
                buffer.add(*transition)
            frame = 0
        ep_ret += reward
        obs = next_obs

        if step >= cfg.learning_starts and len(buffer) > 0 and step % cfg.train_freq == 0:
            learn_step(step)

        if step % cfg.target_update_interval == 0:
            target.load_state_dict(online.state_dict())

        if terminated or truncated:
            recent.append((ep_ret, info["score"]))
            episode += 1
            if verbose and episode % cfg.log_every_episodes == 0:
                r_mean = np.mean([x[0] for x in recent])
                s_mean = np.mean([x[1] for x in recent])
                print(f"[{cfg.algo}] krok {step:>8} ep {episode:>6}  eps={eps:.3f}  "
                      f"zwrot {r_mean:8.1f}  wynik {s_mean:5.1f}  ({time.perf_counter() - t0:.0f}s)", flush=True)
                recent.clear()
            obs, _ = env.reset(seed=TRAIN_SEED_OFFSET + cfg.seed * 1_000_000 + episode)
            ep_ret = 0.0

        if step % cfg.eval_interval == 0 or step == cfg.total_steps:
            online.eval()
            s = summarize(evaluate(greedy, val_seeds, level=cfg.level))
            is_best = s["return"]["mean"] > best_val
            if is_best:
                best_val, best_step = s["return"]["mean"], step
                save_checkpoint(out / "best_model.pt", online, cfg, step, {"val": s})
            eval_log.append(eval_row(step, episode, s, is_best))
            write_json(out / "eval_log.json", eval_log)
            if verbose:
                print(f"[{cfg.algo}] walidacja @ {step}: zwrot {s['return']['mean']:.1f}  "
                      f"wynik {s['score']['mean']:.1f}  sukces {100 * s['success_rate']:.0f}%"
                      f"{'  *najlepszy*' if is_best else ''}", flush=True)

    return TrainResult(
        best_val_return=best_val,
        best_step=best_step,
        episodes=episode,
        wall_time_s=round(time.perf_counter() - t0, 1),
        files={k: str(out / v) for k, v in {
            "eval_log": "eval_log.json", "best_model": "best_model.pt"}.items()},
    )
