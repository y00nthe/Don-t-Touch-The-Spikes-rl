from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from torch import nn

from dtts_rl.dqn import DQNAgent, DQNConfig, NStepAccumulator, QNetwork, ReplayBuffer, td_targets, train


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
        buf.add(np.full(19, i, np.float32), i % 2, float(i), np.full(19, i + 1, np.float32), i == 7, 0.5 ** i)
    assert len(buf) == 5
    assert sorted(buf.rewards.tolist()) == [3, 4, 5, 6, 7]
    o, a, r, o2, d, disc = buf.sample(64, torch.device("cpu"))
    assert o.shape == (64, 19) and a.dtype == torch.int64
    assert torch.all(o2[:, 0] == o[:, 0] + 1)
    assert torch.all(d == (r == 7).float())
    assert torch.allclose(disc, 0.5 ** r)


def test_td_targets_with_per_sample_discount() -> None:
    online = Fixed([[1.0, 5.0], [3.0, 2.0]])
    target = Fixed([[10.0, 20.0], [30.0, 40.0]])
    r = torch.tensor([1.0, 2.0])
    disc = torch.tensor([0.5, 0.25])
    y = td_targets(online, target, r, torch.zeros(2, 19), torch.zeros(2), disc, double=False)
    assert y.tolist() == [1 + 0.5 * 20, 2 + 0.25 * 40]


def collect(acc: NStepAccumulator, steps: list[tuple]) -> list[tuple]:
    out = []
    for t, (r, term, trunc) in enumerate(steps):
        out += acc.push(f"s{t}", t % 2, r, f"s{t + 1}", term, trunc)
    return out


def test_nstep_one_equals_plain_transitions() -> None:
    out = collect(NStepAccumulator(1, 0.9), [(1.0, False, False), (2.0, False, False), (3.0, True, False)])
    assert out == [("s0", 0, 1.0, "s1", False, 0.9), ("s1", 1, 2.0, "s2", False, 0.9),
                   ("s2", 0, 3.0, "s3", True, 0.9)]


def test_nstep_aggregates_rewards_and_bootstraps_after_n_steps() -> None:
    out = collect(NStepAccumulator(3, 0.5), [(1.0, False, False)] * 4)
    assert out == [("s0", 0, 1.0 + 0.5 + 0.25, "s3", False, 0.125),
                   ("s1", 1, 1.0 + 0.5 + 0.25, "s4", False, 0.125)]


def test_nstep_flushes_on_termination() -> None:
    out = collect(NStepAccumulator(3, 0.5), [(1.0, False, False), (1.0, False, False), (-100.0, True, False)])
    assert out == [("s0", 0, 1.0 + 0.5 - 25.0, "s3", True, 0.125),
                   ("s1", 1, 1.0 - 50.0, "s3", True, 0.25),
                   ("s2", 0, -100.0, "s3", True, 0.5)]


def test_nstep_truncation_is_not_terminal() -> None:
    out = collect(NStepAccumulator(5, 0.5), [(1.0, False, False), (1.0, False, True)])
    assert out == [("s0", 0, 1.5, "s2", False, 0.25), ("s1", 1, 1.0, "s2", False, 0.5)]
    with pytest.raises(ValueError):
        NStepAccumulator(0, 0.9)


def test_dueling_network() -> None:
    torch.manual_seed(0)
    net = QNetwork(dueling=True)
    x = torch.randn(5, 19)
    q = net(x)
    assert q.shape == (5, 2)
    h = net.net(x)
    a = net.advantage(h)
    assert torch.allclose(q.mean(dim=1, keepdim=True), net.value(h), atol=1e-6)
    assert torch.allclose(q[:, 1] - q[:, 0], a[:, 1] - a[:, 0], atol=1e-6)
    assert [(m.in_features, m.out_features) for m in net.net if isinstance(m, nn.Linear)] == [(19, 128)]


def test_epsilon_schedule() -> None:
    cfg = DQNConfig(eps_start=1.0, eps_end=0.02, eps_decay_steps=100)
    assert cfg.epsilon(0) == 1.0
    assert cfg.epsilon(50) == pytest.approx(0.51)
    assert cfg.epsilon(100) == pytest.approx(0.02)
    assert cfg.epsilon(10_000) == pytest.approx(0.02)


@pytest.mark.parametrize(
    "double,n_step,dueling,expected_name",
    [(False, 1, False, "dqn"), (True, 1, False, "ddqn"), (True, 5, True, "ddqn_n5_dueling")],
)
def test_short_training_run_writes_logs_and_checkpoints(tmp_path, double, n_step, dueling, expected_name) -> None:
    cfg = DQNConfig(double=double, n_step=n_step, dueling=dueling, total_steps=3_000, learning_starts=500, batch_size=32,
                    buffer_size=2_000, target_update_interval=500, eps_decay_steps=1_000,
                    eval_interval=1_500, val_episodes=2, log_every_episodes=10**9)
    result = train(cfg, tmp_path, verbose=False)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["best_model.pt", "eval_log.json"]

    evals = json.loads((tmp_path / "eval_log.json").read_text(encoding="utf-8"))
    assert [int(e["step"]) for e in evals] == [1_500, 3_000]
    assert result.best_step in (1_500, 3_000)

    agent = DQNAgent.load(tmp_path / "best_model.pt")
    assert agent.name == expected_name == cfg.algo
    assert agent.act(np.zeros(19, np.float32)) in (0, 1)


def test_variant_labels_match_algo_names() -> None:
    from dtts_rl.dqn import algo_name, variant_label

    assert variant_label(algo_name(False)) == "DQN"
    assert variant_label(algo_name(True)) == "Double DQN"
    assert variant_label(algo_name(True, 5, True)) == "Double DQN + n-step (n = 5) + dueling"
    assert variant_label(algo_name(True, 5, True, True)) == "Double DQN + n-step (n = 5) + dueling + względne kolce"


def test_relative_obs_centres_spikes_on_bird() -> None:
    from dtts_rl.config import BIRD_SIZE, SPIKE_HEIGHT, SPIKE_SLOTS, WALL_MARGIN
    from dtts_rl.env import IDX_Y, SLOTS, Y_SCALE, relative_obs

    obs = np.zeros(19, np.float32)
    obs[SLOTS.start + 3] = 1.0
    obs[IDX_Y] = (WALL_MARGIN + 3 * SPIKE_HEIGHT + SPIKE_HEIGHT / 2 - BIRD_SIZE / 2) / Y_SCALE
    rel = relative_obs(obs)
    half = SPIKE_SLOTS // 2
    assert rel[SLOTS.start + half] == 1.0
    assert list(rel[SLOTS][: half - 3]) == [1.0] * (half - 3)
    assert rel[SLOTS].sum() == half - 3 + 1
    assert np.array_equal(rel[: SLOTS.start], obs[: SLOTS.start])


def test_prioritized_buffer_samples_in_proportion_to_priority() -> None:
    from dtts_rl.dqn import PrioritizedReplayBuffer

    buf = PrioritizedReplayBuffer(8, alpha=1.0, obs_dim=2, seed=0)
    for i in range(5):
        buf.add(np.full(2, i, np.float32), 0, float(i), np.zeros(2, np.float32), False, 0.99)
    buf.update(np.arange(5), np.array([1.0, 1.0, 1.0, 1.0, 96.0]))
    assert buf.tree[1] == pytest.approx(100.0, rel=1e-6)
    counts = np.zeros(5)
    for _ in range(200):
        *_, idx, w = buf.sample(10, torch.device("cpu"))
        np.add.at(counts, idx, 1)
        assert float(w.max()) == pytest.approx(1.0)
    assert counts.sum() == 2000
    assert counts[4] / 2000 == pytest.approx(0.96, abs=0.02)


def test_action_repeat_agent_decides_every_k_frames() -> None:
    agent = DQNAgent(QNetwork(), action_repeat=4)
    agent.greedy = lambda obs: 1
    agent.reset()
    assert [agent.act(np.zeros(19, np.float32)) for _ in range(9)] == [1, 0, 0, 0, 1, 0, 0, 0, 1]
    agent.reset()
    assert agent.act(np.zeros(19, np.float32)) == 1


def test_margin_loss_zero_when_both_actions_acceptable() -> None:
    from dtts_rl.dqn import margin_loss

    q = torch.tensor([[1.0, 2.0], [1.0, 2.0], [5.0, 1.0]])
    ok = torch.tensor([[True, True], [True, False], [False, True]])
    per_row = [margin_loss(q[i:i + 1], ok[i:i + 1], 0.8).item() for i in range(3)]
    assert per_row == pytest.approx([0.0, 2.0 + 0.8 - 1.0, 5.0 + 0.8 - 1.0])


def test_dqfd_short_run(tmp_path) -> None:
    from dtts_rl.demos import Demos, collect_episode

    demos = Demos.concat([collect_episode(seed=930, max_steps=300), collect_episode(seed=931, max_steps=300)])
    assert len(demos) == 600 and not demos.terminated.any()
    demos.save(tmp_path / "d.npz")
    cfg = DQNConfig(double=True, n_step=5, dueling=True, relative_spikes=True, demos=str(tmp_path / "d.npz"),
                    demo_pretrain_steps=50, total_steps=600, learning_starts=200, eval_interval=600,
                    val_episodes=1, hidden=(16, 16), batch_size=32, eps_start=0.1)
    assert cfg.algo == "ddqn_n5_dueling_dqfd_rel"
    result = train(cfg, tmp_path / "run", verbose=False)
    rows = json.loads((tmp_path / "run" / "eval_log.json").read_text(encoding="utf-8"))
    assert [int(r["step"]) for r in rows] == [0, 600]
    assert (tmp_path / "run" / "best_model.pt").exists() and result.best_step == 600
