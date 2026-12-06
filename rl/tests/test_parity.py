from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from dtts_rl.env import DT, DTTSEnv
from dtts_rl.game import Game
from dtts_rl.rng import SeededRng

FIXTURE = Path(__file__).parent / "fixtures" / "parity_traces.json.gz"

with gzip.open(FIXTURE, "rt", encoding="utf-8") as fh:
    DATA = json.load(fh)

COLUMNS: list[str] = DATA["columns"]
TRACES: list[dict] = DATA["traces"]


def trace_id(trace: dict) -> str:
    return f"{trace['policy']}-seed{trace['seed']}-{len(trace['actions'])}steps"


def state_row(game: Game) -> list:
    s = game.snapshot()
    bx, by, bvx, bvy, facing = s["bird"]
    coin = s["coin"] or [None, None, None]
    return [
        bx, by, bvx, bvy, facing,
        s["score"], s["highScore"], s["coins"], s["gameOver"], s["started"],
        s["waitingForSpikes"], s["spikeDelayTimer"],
        *coin,
    ]


def spikes_at(trace: dict) -> dict[int, tuple[list, list]]:
    changes = {c["step"]: (c["left"], c["right"]) for c in trace["spikes"]}
    out, current = {}, None
    for t in range(len(trace["rows"])):
        current = changes.get(t, current)
        out[t] = current
    return out


def assert_row_equal(py_row: list, ts_row: list, step: int) -> None:
    for name, py_val, ts_val in zip(COLUMNS, py_row, ts_row):
        assert py_val == ts_val and (py_val is None) == (ts_val is None), (
            f"krok {step}: {name}: Python={py_val!r}, TS={ts_val!r}"
        )


def test_fixture_covers_key_mechanics() -> None:
    assert len(TRACES) >= 5
    assert COLUMNS[0] == "bird.x" and len(COLUMNS) == 15
    total_bounces = sum(sum(e[0] for e in t["events"]) for t in TRACES)
    total_coins = sum(sum(e[1] for e in t["events"]) for t in TRACES)
    assert total_bounces >= 20
    assert total_coins >= 3
    assert max(t["rows"][-1][5] for t in TRACES) >= 10


@pytest.mark.parametrize("trace", TRACES, ids=trace_id)
def test_rng_matches_typescript(trace: dict) -> None:
    rng = SeededRng(trace["seed"])
    assert [rng() for _ in trace["rngHead"]] == trace["rngHead"]


@pytest.mark.parametrize("trace", TRACES, ids=trace_id)
def test_game_matches_typescript_step_by_step(trace: dict) -> None:
    assert trace["dt"] == DT
    game = Game(trace["level"], rng=SeededRng(trace["seed"]))
    game.start()
    spikes = spikes_at(trace)

    def check(step: int) -> None:
        assert_row_equal(state_row(game), trace["rows"][step], step)
        left, right = spikes[step]
        assert [s.y for s in game.spikes_left] == left, f"krok {step}: kolce lewe"
        assert [s.y for s in game.spikes_right] == right, f"krok {step}: kolce prawe"

    check(0)
    for t, (action, ts_events) in enumerate(zip(trace["actions"], trace["events"]), start=1):
        if action == 1:
            game.jump()
        ev = game.update(DT)
        assert [int(ev.bounced), int(ev.coin_collected), int(ev.died)] == ts_events, f"krok {t}: zdarzenia"
        check(t)


@pytest.mark.parametrize("trace", TRACES, ids=trace_id)
def test_env_reproduces_typescript_trace(trace: dict) -> None:
    env = DTTSEnv(level=trace["level"])
    env.reset(seed=trace["seed"])
    assert state_row(env.game) == trace["rows"][0]

    n = len(trace["actions"])
    for t, (action, (_, coin, died)) in enumerate(zip(trace["actions"], trace["events"]), start=1):
        _, reward, terminated, truncated, info = env.step(action)
        assert state_row(env.game) == trace["rows"][t], f"krok {t}"
        assert reward == (-100.0 if died else 0.1 + 10.0 * coin)
        assert terminated == bool(died)
        if died:
            y = trace["rows"][t][1]
            expected = "ceiling" if y < 40 else "floor" if y + 20 > 560 else "side_spike"
            assert info["death_cause"] == expected
        assert not truncated
    assert terminated == trace["rows"][n][8]
