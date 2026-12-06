from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from dtts_rl.dqn import variant_label
from dtts_rl.evaluation import death_causes_cell

ROOT = Path(__file__).resolve().parents[1]



def fmt(s: dict, key: str, digits: int = 1) -> str:
    return f"{s[key]['mean']:.{digits}f} ± {s[key]['std']:.{digits}f}"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser()
    p.add_argument("experiment", type=Path, help="katalog z przebiegami, np. results/e1")
    p.add_argument("--title", default=None)
    args = p.parse_args()
    exp: Path = args.experiment

    runs = []
    for summary_path in sorted(exp.glob("*/summary.json")):
        s = json.loads(summary_path.read_text(encoding="utf-8"))
        name = summary_path.parent.name
        algo = name.rsplit("_seed", 1)[0]
        runs.append((variant_label(algo), s, algo))

    order = ["dqn", "ddqn", "ddqn_n5", "ddqn_dueling", "ddqn_n5_dueling"]
    runs.sort(key=lambda r: (order.index(r[2]) if r[2] in order else len(order), r[1]["config"]["seed"]))

    rows = []
    lines = [
        f"# {args.title or exp.name.upper()} — wyniki na seedach testowych",
        "",
        "| Wariant | Ziarno | Najlepszy krok | Walidacja (zwrot) | Średni zwrot | Wynik (odbicia) | Mediana | Długość epizodu | Śmierć: kolce boczne / sufit / podłoga | Czas uczenia [s] |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for label, s, _ in runs:
        t, tr = s["test"], s["training"]
        lines.append(
            f"| {label} | {s['config']['seed']} | {tr['best_step']} | {tr['best_val_return']:.1f} | {fmt(t, 'return')} | "
            f"{fmt(t, 'score', 2)} | {t['score']['median']:.0f} | {fmt(t, 'length')} | {death_causes_cell(t)} | "
            f"{tr['wall_time_s']:.0f} |"
        )
        rows.append({
            "variant": label,
            "seed": s["config"]["seed"],
            "best_step": tr["best_step"],
            "val_return": tr["best_val_return"],
            "test_return_mean": t["return"]["mean"],
            "test_return_std": t["return"]["std"],
            "test_score_mean": t["score"]["mean"],
            "test_score_std": t["score"]["std"],
            "test_score_median": t["score"]["median"],
            "test_length_mean": t["length"]["mean"],
            "test_coins_mean": t["coins"]["mean"],
            "wall_time_s": tr["wall_time_s"],
        })
    (exp / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (exp / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
