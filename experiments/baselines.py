from __future__ import annotations

import argparse
import sys
import platform
import time
from pathlib import Path

import gymnasium
import numpy as np

from dtts_rl.agents import HeuristicAgent, RandomAgent
from dtts_rl.config import GAP_SLOTS
from dtts_rl.env import MAX_EPISODE_STEPS
from dtts_rl.evaluation import death_causes_cell, evaluate, summarize, to_rows, write_json
from dtts_rl.seeds import TEST_SEEDS, TUNE_SEEDS, VALIDATION_SEEDS

ROOT = Path(__file__).resolve().parents[1]
LEVEL = 2
P_GRID = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30]


def fmt(s: dict, key: str, digits: int = 1) -> str:
    return f"{s[key]['mean']:.{digits}f} ± {s[key]['std']:.{digits}f}"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "baselines")
    args = parser.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    assert not set(TUNE_SEEDS) & set(TEST_SEEDS)

    tuning = []
    for p in P_GRID:
        s = summarize(evaluate(RandomAgent(p), TUNE_SEEDS, level=LEVEL))
        tuning.append({"p": p, **s})
        print(f"[tuning] p={p:.2f}  zwrot {fmt(s, 'return')}  wynik {fmt(s, 'score', 2)}  długość {fmt(s, 'length')}")
    best = max(tuning, key=lambda r: r["return"]["mean"])
    best_p = best["p"]
    print(f"[tuning] najlepsze p = {best_p}")

    results = {}
    test_episodes = {}
    for name, agent in (("random", RandomAgent(best_p)), ("heuristic", HeuristicAgent(LEVEL))):
        t0 = time.perf_counter()
        episodes = evaluate(agent, TEST_SEEDS, level=LEVEL)
        results[name] = summarize(episodes)
        results[name]["wall_time_s"] = round(time.perf_counter() - t0, 1)
        test_episodes[name] = to_rows(episodes)
        s = results[name]
        print(
            f"[test] {name:9s} zwrot {fmt(s, 'return')}  wynik {fmt(s, 'score', 2)}  "
            f"długość {fmt(s, 'length')}  sukces {100 * s['success_rate']:.1f}%"
        )

    summary = {
        "env": {
            "level": LEVEL,
            "gap_slots": GAP_SLOTS,
            "dt": "1/60",
            "max_episode_steps": MAX_EPISODE_STEPS,
            "reward": {"death": -100, "alive": 0.1, "coin": 10},
        },
        "protocol": {
            "tune_seeds": [TUNE_SEEDS.start, TUNE_SEEDS.stop - 1],
            "test_seeds": [TEST_SEEDS.start, TEST_SEEDS.stop - 1],
            "random_p_grid": P_GRID,
            "selection_metric": "średni zwrot na seedach strojenia",
            "success": "epizod obcięty po 10 000 krokach (przetrwanie)",
        },
        "random_best_p": best_p,
        "random_tuning": tuning,
        "test": results,
        "test_episodes": test_episodes,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "gymnasium": gymnasium.__version__,
        },
    }
    write_json(out / "summary.json", summary)

    # poziomy odniesienia do krzywych uczenia (te same ziarna co walidacja agentów uczących się)
    val_seeds = VALIDATION_SEEDS[:20]
    validation = {"episodes": len(val_seeds), "seeds": [val_seeds.start, val_seeds.stop - 1], "random_p": best_p}
    for name, agent in (("random", RandomAgent(best_p)), ("heuristic", HeuristicAgent(LEVEL))):
        s = summarize(evaluate(agent, val_seeds, level=LEVEL))
        validation[name] = {k: s[k] for k in ("return", "score", "length")}
    write_json(out / "validation.json", validation)

    lines = [
        "# Agenci bazowi — wyniki na seedach testowych",
        "",
        f"Poziom Medium, {len(TEST_SEEDS)} epizodów testowych (seedy {TEST_SEEDS.start}–{TEST_SEEDS.stop - 1}), "
        f"limit {MAX_EPISODE_STEPS} kroków. Wartości: średnia ± odchylenie standardowe.",
        "",
        "| Agent | Średni zwrot | Wynik (odbicia) | Mediana wyniku | Monety | Długość epizodu | Skuteczność* | Śmierć: kolce boczne / sufit / podłoga |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, label in (("random", f"Losowy (p = {best_p})"), ("heuristic", "Heurystyczny")):
        s = results[name]
        lines.append(
            f"| {label} | {fmt(s, 'return')} | {fmt(s, 'score', 2)} | {s['score']['median']:.0f} | "
            f"{fmt(s, 'coins', 2)} | {fmt(s, 'length')} | {100 * s['success_rate']:.1f}% | {death_causes_cell(s)} |"
        )
    lines += [
        "",
        "\\* odsetek epizodów, które przetrwały do obcięcia po 10 000 krokach.",
        "",
        f"## Strojenie agenta losowego ({len(TUNE_SEEDS)} epizodów na wartość p, "
        f"seedy {TUNE_SEEDS.start}–{TUNE_SEEDS.stop - 1})",
        "",
        "| p | Średni zwrot | Wynik (odbicia) | Długość epizodu |",
        "|---|---|---|---|",
    ]
    for r in tuning:
        mark = " **(wybrane)**" if r["p"] == best_p else ""
        lines.append(f"| {r['p']:.2f}{mark} | {fmt(r, 'return')} | {fmt(r, 'score', 2)} | {fmt(r, 'length')} |")
    print("\n".join(lines))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
