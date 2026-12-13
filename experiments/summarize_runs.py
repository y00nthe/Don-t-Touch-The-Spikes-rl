from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

from dtts_rl.dqn import DQNConfig, variant_label
from dtts_rl.evaluation import death_causes_cell, write_json

ROOT = Path(__file__).resolve().parents[1]



def label_for(s: dict) -> str:
    c, d = s["config"], asdict(DQNConfig())
    label = variant_label(s["algo"])
    if c.get("lr", d["lr"]) != d["lr"]:
        label += f" + lr {c['lr']:g}"
    if list(c.get("hidden", d["hidden"])) != list(d["hidden"]):
        label += " + sieć " + "×".join(map(str, c["hidden"]))
    if c.get("gamma", d["gamma"]) != d["gamma"]:
        label += f" + γ = {c['gamma']:g}"
    if c.get("eps_decay_steps", d["eps_decay_steps"]) != d["eps_decay_steps"]:
        label += f" + spadek ε w {c['eps_decay_steps']} kroków"
    return label


def fmt(s: dict, key: str, digits: int = 1) -> str:
    return f"{s[key]['mean']:.{digits}f} ± {s[key]['std']:.{digits}f}"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser()
    p.add_argument("experiment", type=Path, help="katalog z przebiegami, np. results/e1")
    p.add_argument("--title", default=None)
    p.add_argument("--pack", action="store_true",
                   help="zapisz wszystko (z krzywą walidacji) w summary.json i usuń katalogi przebiegów")
    args = p.parse_args()
    exp: Path = args.experiment

    runs = []
    for summary_path in sorted(exp.glob("*/summary.json")):
        s = json.loads(summary_path.read_text(encoding="utf-8"))
        s["run"] = summary_path.parent.name
        runs.append((label_for(s), s, s["algo"]))
    if not runs:
        sys.exit(f"brak przebiegów w {exp} (może już spakowane?)")

    order = ["dqn", "ddqn", "ddqn_n5", "ddqn_dueling", "ddqn_n5_dueling"]
    runs.sort(key=lambda r: (order.index(r[2]) if r[2] in order else len(order), r[0],
                             r[1]["config"]["total_steps"], r[1]["config"]["seed"]))

    lines = [
        f"# {args.title or exp.name.upper()} — wyniki na seedach testowych",
        "",
        "| Wariant | Kroki uczenia | Ziarno | Najlepszy krok | Walidacja (zwrot) | Średni zwrot | Wynik (odbicia) | Mediana | Długość epizodu | Śmierć: kolce boczne / sufit / podłoga | Czas uczenia [s] |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    rows = []
    for label, s, _ in runs:
        t, tr = s["test"], s["training"]
        rows.append({"run": s.get("run", ""), "label": label, "algo": s["algo"],
                     "total_steps": s["config"]["total_steps"], "seed": s["config"]["seed"],
                     "best_step": tr["best_step"], "best_val_return": tr["best_val_return"],
                     "wall_time_s": tr["wall_time_s"], "test": t})
        if args.pack:
            run_dir = exp / s["run"]
            rows[-1].update(config=s["config"], training=tr, test_seeds=s["test_seeds"],
                            eval_log=json.loads((run_dir / "eval_log.json").read_text(encoding="utf-8")))
        lines.append(
            f"| {label} | {s['config']['total_steps']} | {s['config']['seed']} | {tr['best_step']} | {tr['best_val_return']:.1f} | {fmt(t, 'return')} | "
            f"{fmt(t, 'score', 2)} | {t['score']['median']:.0f} | {fmt(t, 'length')} | {death_causes_cell(t)} | "
            f"{tr['wall_time_s']:.0f} |"
        )
    write_json(exp / "summary.json", rows)
    if args.pack:
        for row in rows:
            shutil.rmtree(exp / row["run"])
    print("\n".join(lines))


if __name__ == "__main__":
    main()
