from __future__ import annotations

import csv
import json

import numpy as np
import pytest
import torch
from torch import nn

from dtts_rl.dqn import DQNAgent, DQNConfig, QNetwork, ReplayBuffer, td_targets, train


class Fixed(nn.Module):
    def __init__(self, values: list[list[float]]) -> None:
        super().__init__()
        self.values = torch.tensor(values)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.values


def test_dqn_vs_double_dqn_targets() -> None:
    online = Fixed([[1.0, 5.0], [3.0, 2.0]])
    target = Fixed([[10.0, 20.0], [30.0, 40.0]])
    r = torch.tensor([1.0, 1.0])
    obs2 = torch.zeros(2, 19)
    alive = torch.tensor([0.0, 0.0])
    dead = torch.tensor([1.0, 0.0])

    dqn = td_targets(online, target, r, obs2, alive, gamma=0.5, double=False)
    ddqn = td_targets(online, target, r, obs2, alive, gamma=0.5, double=True)
    assert dqn.tolist() == [1 + 0.5 * 20, 1 + 0.5 * 40]
    assert ddqn.tolist() == [1 + 0.5 * 20, 1 + 0.5 * 30]
    assert td_targets(online, target, r, obs2, dead, 0.5, True).tolist() == [1.0, 1 + 0.5 * 30]


def test_network_shape() -> None:
    net = QNetwork()
    assert net(torch.zeros(7, 19)).shape == (7, 2)
    linears = [m for m in net.modules() if isinstance(m, nn.Linear)]
    assert [(m.in_features, m.out_features) for m in linears] == [(19, 128), (128, 128), (128, 2)]


def test_replay_buffer_wraps_and_samples() -> None:
    buf = ReplayBuffer(capacity=5, seed=0)
    for i in range(8):
        buf.add(np.full(19, i, np.float32), i % 2, float(i), np.full(19, i + 1, np.float32), i == 7)
    assert len(buf) == 5
    assert sorted(buf.rewards.tolist()) == [3, 4, 5, 6, 7]
    o, a, r, o2, d = buf.sample(64, torch.device("cpu"))
    assert o.shape == (64, 19) and a.dtype == torch.int64
    assert torch.all(o2[:, 0] == o[:, 0] + 1)
    assert torch.all(d == (r == 7).float())


def test_epsilon_schedule() -> None:
    cfg = DQNConfig(eps_start=1.0, eps_end=0.02, eps_decay_steps=100)
    assert cfg.epsilon(0) == 1.0
    assert cfg.epsilon(50) == pytest.approx(0.51)
    assert cfg.epsilon(100) == pytest.approx(0.02)
    assert cfg.epsilon(10_000) == pytest.approx(0.02)


@pytest.mark.parametrize("double", [False, True])
def test_short_training_run_writes_logs_and_checkpoints(tmp_path, double: bool) -> None:
    cfg = DQNConfig(double=double, total_steps=3_000, learning_starts=500, batch_size=32,
                    buffer_size=2_000, target_update_interval=500, eps_decay_steps=1_000,
                    eval_interval=1_500, val_episodes=2, log_every_episodes=10**9)
    result = train(cfg, tmp_path, verbose=False)
    for name in ("config.json", "train_episodes.csv", "eval_log.csv", "best_model.pt", "final_model.pt"):
        assert (tmp_path / name).exists(), name
    assert json.loads((tmp_path / "config.json").read_text())["double"] is double

    rows = list(csv.DictReader((tmp_path / "train_episodes.csv").open()))
    assert rows and set(rows[0]) == {"episode", "step", "seed", "return", "score", "length", "coins",
                                     "epsilon", "loss"}
    assert float(rows[0]["epsilon"]) > float(rows[-1]["epsilon"])
    assert any(r["loss"] != "nan" for r in rows)
    evals = list(csv.DictReader((tmp_path / "eval_log.csv").open()))
    assert [int(e["step"]) for e in evals] == [1_500, 3_000]
    assert result.best_step in (1_500, 3_000)

    agent = DQNAgent.load(tmp_path / "best_model.pt")
    assert agent.name == ("ddqn" if double else "dqn")
    assert agent.act(np.zeros(19, np.float32)) in (0, 1)
