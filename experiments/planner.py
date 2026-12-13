from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

from dtts_rl.env import MAX_EPISODE_STEPS, DTTSEnv
from dtts_rl.evaluation import death_causes_cell, run_episode, summarize, to_rows, write_json
from dtts_rl.planner import ValuePlannerAgent
from dtts_rl.seeds import TEST_SEEDS

ROOT = Path(__file__).resolve().parents[1]
LEVEL = 2


def run_seed(args: tuple[int, int]):
    seed, max_steps = args
    return run_episode(DTTSEnv(level=LEVEL, max_episode_steps=max_steps), ValuePlannerAgent(LEVEL), seed)


def fmt(s: dict, key: str, digits: int = 1) -> str:
    return f"{s[key]['mean']:.{digits}f} ± {s[key]['std']:.{digits}f}"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "results" / "planner")
    p.add_argument("--episodes", type=int, default=len(TEST_SEEDS))
    p.add_argument("--max-steps", type=int, default=MAX_EPISODE_STEPS)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    seeds = TEST_SEEDS[: args.episodes]
    t0 = time.perf_counter()
    with Pool(args.workers) as pool:
        episodes = pool.map(run_seed, [(s, args.max_steps) for s in seeds])
    s = summarize(episodes)
    s["wall_time_s"] = round(time.perf_counter() - t0, 1)

    suffix = "" if args.max_steps == MAX_EPISODE_STEPS else f"_{args.max_steps}"
    write_json(args.out / f"summary{suffix}.json", {"level": LEVEL, "max_episode_steps": args.max_steps,
                                                    "test_seeds": [seeds.start, seeds.stop - 1], "test": s,
                                                    "test_episodes": to_rows(episodes)})
    lines = [
        "# Planer — wyniki na seedach testowych",
        "",
        f"{len(seeds)} epizodów (seedy {seeds.start}–{seeds.stop - 1}), limit {args.max_steps} kroków.",
        "",
        "| Agent | Średni zwrot | Wynik (odbicia) | Mediana wyniku | Monety | Długość epizodu | Przetrwanie do limitu | Śmierć: kolce boczne / sufit / podłoga |",
        "|---|---|---|---|---|---|---|---|",
        f"| Planer | {fmt(s, 'return')} | {fmt(s, 'score', 2)} | {s['score']['median']:.0f} | {fmt(s, 'coins', 2)} | "
        f"{fmt(s, 'length')} | {100 * s['success_rate']:.1f}% | {death_causes_cell(s)} |",
    ]
    print("\n".join(lines))
    print(f"({s['wall_time_s']:.0f}s) -> {args.out}")


if __name__ == "__main__":
    main()
