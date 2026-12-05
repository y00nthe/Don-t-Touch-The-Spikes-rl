from __future__ import annotations

import argparse
import sys
import csv
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from dtts_rl.dqn import DQNAgent, DQNConfig, train
from dtts_rl.evaluation import evaluate, summarize, to_rows
from dtts_rl.seeds import TEST_SEEDS, VALIDATION_SEEDS

ROOT = Path(__file__).resolve().parents[1]


def fmt(s: dict, key: str, digits: int = 1) -> str:
    return f"{s[key]['mean']:.{digits}f} ± {s[key]['std']:.{digits}f}"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    defaults = DQNConfig()
    p = argparse.ArgumentParser()
    p.add_argument("--double", action="store_true", help="Double DQN")
    p.add_argument("--total-steps", type=int, default=defaults.total_steps)
    p.add_argument("--seed", type=int, default=defaults.seed)
    p.add_argument("--lr", type=float, default=defaults.lr)
    p.add_argument("--eps-decay-steps", type=int, default=defaults.eps_decay_steps)
    p.add_argument("--explore-jump-prob", type=float, default=defaults.explore_jump_prob)
    p.add_argument("--eval-interval", type=int, default=defaults.eval_interval)
    p.add_argument("--learning-starts", type=int, default=defaults.learning_starts)
    p.add_argument("--gamma", type=float, default=defaults.gamma)
    p.add_argument("--train-freq", type=int, default=defaults.train_freq)
    p.add_argument("--target-update-interval", type=int, default=defaults.target_update_interval)
    p.add_argument("--batch-size", type=int, default=defaults.batch_size)
    p.add_argument("--reward-scale", type=float, default=defaults.reward_scale)
    p.add_argument("--device", default=defaults.device)
    p.add_argument("--threads", type=int, default=1, help="wątki PyTorcha (dla małej sieci 1 jest najszybsze)")
    p.add_argument("--run-name", default=None)
    p.add_argument("--out", type=Path, default=ROOT / "results" / "dqn")
    p.add_argument("--test-episodes", type=int, default=len(TEST_SEEDS))
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    cfg = DQNConfig(
        double=args.double,
        total_steps=args.total_steps,
        seed=args.seed,
        lr=args.lr,
        eps_decay_steps=args.eps_decay_steps,
        explore_jump_prob=args.explore_jump_prob,
        eval_interval=args.eval_interval,
        learning_starts=args.learning_starts,
        device=args.device,
        gamma=args.gamma,
        train_freq=args.train_freq,
        target_update_interval=args.target_update_interval,
        batch_size=args.batch_size,
        reward_scale=args.reward_scale,
    )
    run_dir = args.out / (args.run_name or f"{cfg.algo}_seed{cfg.seed}")
    print(f"-> {run_dir}")

    result = train(cfg, run_dir)
    print(f"[{cfg.algo}] koniec uczenia: {result.episodes} epizodów, {result.wall_time_s:.0f}s, "
          f"najlepsza walidacja {result.best_val_return:.1f} @ krok {result.best_step}")

    agent = DQNAgent.load(run_dir / "best_model.pt", device=cfg.device)
    test_seeds = TEST_SEEDS[: args.test_episodes]
    t0 = time.perf_counter()
    episodes = evaluate(agent, test_seeds, level=cfg.level)
    test = summarize(episodes)
    test["wall_time_s"] = round(time.perf_counter() - t0, 1)
    rows = to_rows(episodes)
    with (run_dir / "test_episodes.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = {
        "algo": cfg.algo,
        "config": asdict(cfg),
        "training": {
            "episodes": result.episodes,
            "wall_time_s": result.wall_time_s,
            "best_val_return": result.best_val_return,
            "best_step": result.best_step,
            "validation_seeds": [VALIDATION_SEEDS.start, VALIDATION_SEEDS.start + cfg.val_episodes - 1],
        },
        "test_seeds": [test_seeds.start, test_seeds.stop - 1],
        "test": test,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    rows_md = []
    baselines = ROOT / "results" / "baselines" / "summary.json"
    if baselines.exists():
        b = json.loads(baselines.read_text(encoding="utf-8"))
        if b["protocol"]["test_seeds"] == summary["test_seeds"]:
            rows_md += [(f"Losowy (p = {b['random_best_p']})", b["test"]["random"]),
                        ("Heurystyczny", b["test"]["heuristic"])]
    label = "Double DQN" if cfg.double else "DQN"
    rows_md.append((f"{label} (najlepszy checkpoint, krok {result.best_step})", test))
    lines = [
        f"# {label} — wyniki na seedach testowych",
        "",
        f"{len(test_seeds)} epizodów testowych (seedy {test_seeds.start}–{test_seeds.stop - 1}), ε = 0, "
        f"uczenie: {cfg.total_steps} kroków, seed {cfg.seed}.",
        "",
        "| Agent | Średni zwrot | Wynik (odbicia) | Mediana wyniku | Monety | Długość epizodu | Przetrwanie 10 000 kroków |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, s in rows_md:
        lines.append(f"| {name} | {fmt(s, 'return')} | {fmt(s, 'score', 2)} | {s['score']['median']:.0f} | "
                     f"{fmt(s, 'coins', 2)} | {fmt(s, 'length')} | {100 * s['success_rate']:.1f}% |")
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
