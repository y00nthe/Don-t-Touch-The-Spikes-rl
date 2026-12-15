from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from dtts_rl.demos import Demos, collect_episode
from dtts_rl.env import MAX_EPISODE_STEPS
from dtts_rl.seeds import TRAIN_SEED_OFFSET

ROOT = Path(__file__).resolve().parents[1]
DEMO_SEED_OFFSET = TRAIN_SEED_OFFSET + 70_000_000


def job(args: tuple[int, int]) -> Demos:
    seed, max_steps = args
    return collect_episode(seed, max_steps)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--max-steps", type=int, default=MAX_EPISODE_STEPS)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, default=ROOT / "data" / "demos_heurystyka.npz")
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    seeds = range(DEMO_SEED_OFFSET, DEMO_SEED_OFFSET + args.episodes)
    with Pool(args.workers) as pool:
        parts = pool.map(job, [(s, args.max_steps) for s in seeds])
    demos = Demos.concat(parts)
    demos.save(args.out)
    scores = [int(d.bounced.sum()) for d in parts]
    print(f"{len(demos)} przejść z {args.episodes} epizodów, wynik eksperta {np.mean(scores):.1f}, "
          f"śmierci {int(demos.terminated.sum())}, skoki {demos.action.mean():.3f} "
          f"({time.perf_counter() - t0:.0f}s) -> {args.out}")


if __name__ == "__main__":
    main()
