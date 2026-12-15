"""Wykresy do raportu (p. 6): krzywe uczenia E1–E3, wyniki testowe i przyczyny śmierci.

Czyta spakowane wyniki z results/*/summary.json i zapisuje PDF (oraz PNG) w results/plots/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#9a9a9a", "axes.labelcolor": "#333333",
                     "xtick.color": "#555555", "ytick.color": "#555555", "pdf.fonttype": 42})
# kolejność kategoryczna (stała, nie cykliczna)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
STYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1)), (0, (1, 1))]
TEXT, MUTED, GRID = "#333333", "#707070", "#e6e6e6"

# (eksperyment, przebieg bez "_seedN", etykieta)
E1 = [("e1", "dqn", "DQN"), ("e1", "ddqn", "Double DQN"),
      ("e1", "ddqn_n5_dueling", "Double DQN + n-step + dueling")]
E2A = [("e2_reprezentacja", "kolce_wzgledne", "kolce względne"),
       ("e2_reprezentacja", "bez_monet", "+ brak nagrody za monetę"),
       ("e2_reprezentacja", "per", "+ prioritized replay"),
       ("e2_reprezentacja", "powtarzanie2", "+ powtarzanie akcji (k = 2)")]
E2B = [("e2_hiperparametry", "baza", "konfiguracja końcowa"),
       ("e2_hiperparametry", "gamma0995", "+ γ = 0,995"),
       ("e2_hiperparametry", "per_alfa04", "+ α = 0,4"),
       ("e2_hiperparametry", "skala01", "+ skala nagrody 0,1")]
E3 = [("e3_dlugosc", "dqn_koncowy", "DQN końcowy (E3)"),
      ("e3_dqfd", "dqfd", "DQfD (E3)"),
      ("e3_dlugosc", "ppo_rel_bez_monet", "PPO, nagroda za monetę 0")]
ALL = [("e1", "dqn", "DQN (E1)"),
       ("e1", "ddqn_n5_dueling", "Double + n-step + dueling (E1)"),
       ("e2_reprezentacja", "kolce_wzgledne", "+ kolce względne (E2(a))"),
       ("e2_reprezentacja", "per", "+ kolce względne + PER (E2(a))"),
       ("e2_hiperparametry", "baza", "DQN końcowy, 2 mln kroków (E2(b))"),
       ("e2_hiperparametry", "skala01", "+ skala nagrody 0,1 (E2(b))"),
       ("e3_dlugosc", "dqn_koncowy", "DQN końcowy, 5 mln kroków (E3)"),
       ("e3_dqfd", "dqfd", "DQfD (E3)"),
       ("e3_dlugosc", "ppo_rel", "PPO, nagroda za monetę 10"),
       ("e3_dlugosc", "ppo_rel_bez_monet", "PPO, nagroda za monetę 0")]


def load(exp: str, name: str) -> list[dict]:
    rows = json.loads((RESULTS / exp / "summary.json").read_text(encoding="utf-8"))
    runs = [r for r in rows if r["run"].rsplit("_seed", 1)[0] == name]
    if not runs:
        raise SystemExit(f"brak przebiegów {name} w results/{exp}")
    return runs


def smooth(y: np.ndarray, window: int) -> np.ndarray:
    return np.array([y[max(0, i - window + 1): i + 1].mean() for i in range(len(y))])


def curves(runs: list[dict], window: int) -> tuple[np.ndarray, np.ndarray]:
    n = min(len(r["eval_log"]) for r in runs)
    step = np.array([r["step"] for r in runs[0]["eval_log"][:n]], dtype=float)
    ys = np.array([smooth(np.array([e["score_mean"] for e in r["eval_log"][:n]], dtype=float), window)
                   for r in runs])
    return step, ys


def style(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def level(ax, value: float, label: str, ymax: float) -> None:
    if value <= ymax:
        ax.axhline(value, color=MUTED, linewidth=0.9, linestyle=(0, (2, 2)))
        ax.annotate(label, xy=(1.0, value), xycoords=("axes fraction", "data"), xytext=(-3, 2),
                    textcoords="offset points", ha="right", va="bottom", fontsize=6.5, color=MUTED)
    else:
        ax.annotate(f"↑ {label}", xy=(0.99, 0.98), xycoords="axes fraction", ha="right", va="top",
                    fontsize=6.5, color=MUTED)


def learning_curves(out: Path, window: int) -> None:
    val = json.loads((RESULTS / "baselines" / "validation.json").read_text(encoding="utf-8"))
    panels = [("E1: warianty algorytmu", E1), ("E2(a): kolce względne i zmiany", E2A),
              ("E2(b): hiperparametry", E2B), ("E3: konfiguracja końcowa", E3)]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), sharey=True,
                             gridspec_kw={"width_ratios": [1, 1.5]})
    axes = axes.ravel()
    ymax = 35.0
    for ax, (title, items) in zip(axes, panels):
        for i, (exp, name, label) in enumerate(items):
            step, ys = curves(load(exp, name), window)
            x = step / 1e6
            ax.fill_between(x, ys.min(0), ys.max(0), color=COLORS[i], alpha=0.15, linewidth=0)
            ax.plot(x, ys.mean(0), color=COLORS[i], linestyle=STYLES[i], linewidth=1.4, label=label)
        ax.set_ylim(0, ymax)
        level(ax, val["random"]["score"]["mean"], "agent losowy", ymax)
        level(ax, val["heuristic"]["score"]["mean"],
              f"heurystyka: {val['heuristic']['score']['mean']:.1f}".replace(".", ","), ymax)
        ax.set_title(title, fontsize=8.5, color=TEXT)
        ax.set_xlabel("krok uczenia [mln]")
        ax.tick_params(labelleft=True)
        ax.legend(fontsize=6.2, frameon=False, loc="upper left", bbox_to_anchor=(0, 0.93))
        style(ax)
    axes[0].set_ylabel("wynik walidacyjny [odbicia]")
    axes[2].set_ylabel("wynik walidacyjny [odbicia]")
    fig.tight_layout()
    save(fig, out)


def test_bars(out: Path) -> None:
    base = json.loads((RESULTS / "baselines" / "summary.json").read_text(encoding="utf-8"))["test"]
    labels, means, stds = [], [], []
    for exp, name, label in ALL:
        s = np.array([r["test"]["score"]["mean"] for r in load(exp, name)])
        labels.append(label)
        means.append(s.mean())
        stds.append(s.std(ddof=1))
    y = np.arange(len(labels))[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    colors = [COLORS[0] if "PPO" not in lab else COLORS[1] for lab in labels]
    ax.barh(y, means, xerr=stds, color=colors, height=0.62, edgecolor="white", linewidth=1.0,
            error_kw={"elinewidth": 0.8, "capsize": 2, "ecolor": TEXT})
    for yi, m, sd in zip(y, means, stds):
        ax.annotate(f"{m:.1f}".replace(".", ","), xy=(m + sd, yi), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=6.8, color=TEXT)
    for value, label in ((base["random"]["score"]["mean"], "agent losowy"),
                         (base["heuristic"]["score"]["mean"], "heurystyka")):
        ax.axvline(value, color=MUTED, linewidth=0.9, linestyle=(0, (2, 2)))
        ax.annotate(label, xy=(value, 1.0), xycoords=("data", "axes fraction"), xytext=(3, -2),
                    textcoords="offset points", ha="left", va="top", fontsize=6.5, color=MUTED)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 80)
    ax.set_xlabel("średni wynik testowy [odbicia]")
    style(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, out)


def deaths(out: Path) -> None:
    base = json.loads((RESULTS / "baselines" / "summary.json").read_text(encoding="utf-8"))["test"]
    rows = [("agent losowy", base["random"]["death_causes"]),
            ("heurystyka", base["heuristic"]["death_causes"])]
    for exp, name, label in ALL:
        runs = load(exp, name)
        rows.append((label, {c: sum(r["test"]["death_causes"][c] for r in runs)
                             for c in ("side_spike", "ceiling", "floor")}))
    causes = [("side_spike", "kolce boczne"), ("ceiling", "sufit"), ("floor", "podłoga")]
    y = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    left = np.zeros(len(rows))
    for i, (key, name) in enumerate(causes):
        share = np.array([100 * d[key] / max(1, sum(d.values())) for _, d in rows])
        ax.barh(y, share, left=left, color=COLORS[[0, 3, 1][i]], height=0.62, edgecolor="white",
                linewidth=1.0, label=name)
        for yi, l, w in zip(y, left, share):
            if w >= 9:
                ax.text(l + w / 2, yi, f"{w:.0f}%", ha="center", va="center", fontsize=6.3,
                        color=TEXT if key == "ceiling" else "white")
        left += share
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 100)
    ax.set_xlabel("udział przyczyn śmierci w epizodach testowych [%]")
    ax.legend(ncol=3, fontsize=6.8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    style(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, out)


def save(fig, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    plt.close(fig)
    print(f"-> {out}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=RESULTS / "plots")
    p.add_argument("--window", type=int, default=8, help="średnia krocząca z tylu walidacji")
    args = p.parse_args()
    learning_curves(args.out / "krzywe_uczenia.pdf", args.window)
    test_bars(args.out / "wyniki_testowe.pdf")
    deaths(args.out / "przyczyny_smierci.pdf")


if __name__ == "__main__":
    main()
