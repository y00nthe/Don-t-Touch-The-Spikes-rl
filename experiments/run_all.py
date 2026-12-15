"""Wszystkie eksperymenty z raportu po kolei, z regułami wyboru z p. 5.

Etap 1: agenci bazowi + E1. Wybór: wariant algorytmu z najwyższym średnim (po ziarnach)
zwrotem walidacyjnym najlepszego checkpointu.
Etap 2: E2(a) - wariant z E1 + kolce względne i po jednej zmianie. Zmiana trafia do
konfiguracji końcowej, jeśli podnosi średni zwrot walidacyjny o co najmniej 20.
Etap 3: E2(b) (konfiguracja końcowa + jedna zmiana hiperparametru, 2M kroków), E3 (konfiguracja
końcowa 5M kroków, bez i z demonstracjami heurystyki) i PPO jako odniesienie.
W E2(b) i E3 agent decyduje w każdej klatce (bez powtarzania akcji).

Decyzje są zapisywane w results/decyzje.json, logi w logi/. Etap już spakowany
(jest results/<eksperyment>/summary.json) jest pomijany, więc skrypt można wznowić.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
LOGS = ROOT / "logi"
PY = sys.executable
THRESHOLD = 20.0


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOGS / "run_all.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_parallel(jobs: list[tuple[str, list[str]]], workers: int) -> None:
    """jobs: (nazwa logu, argumenty skryptu); najdłuższe zadania powinny być pierwsze."""
    pending = list(jobs)
    running: list[tuple[str, subprocess.Popen]] = []
    failed = []
    while pending or running:
        while pending and len(running) < workers:
            name, args = pending.pop(0)
            out = open(LOGS / f"{name}.log", "w", encoding="utf-8")
            err = open(LOGS / f"{name}.err", "w", encoding="utf-8")
            running.append((name, subprocess.Popen([PY, *args], cwd=ROOT, stdout=out, stderr=err)))
            log(f"start {name}")
        time.sleep(10)
        for item in list(running):
            name, proc = item
            if proc.poll() is not None:
                running.remove(item)
                log(f"koniec {name} (kod {proc.returncode})")
                if proc.returncode != 0:
                    failed.append(name)
    if failed:
        log(f"BŁĄD: nie powiodły się {failed}; szczegóły w logi/<nazwa>.err")
        sys.exit(1)


def pack(exp: str) -> None:
    subprocess.run([PY, "experiments/summarize_runs.py", f"results/{exp}", "--pack"], cwd=ROOT, check=True,
                   stdout=subprocess.DEVNULL)


def packed(exp: str) -> bool:
    return (RESULTS / exp / "summary.json").exists()


def val_means(exp: str) -> dict[str, float]:
    rows = json.loads((RESULTS / exp / "summary.json").read_text(encoding="utf-8"))
    by_name: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by_name[r["run"].rsplit("_seed", 1)[0]].append(r["best_val_return"])
    return {k: sum(v) / len(v) for k, v in by_name.items()}


def dqn(*flags: str) -> list[str]:
    return ["experiments/train_dqn.py", *flags]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = p.parse_args()
    LOGS.mkdir(exist_ok=True)
    seeds = args.seeds
    decisions_path = RESULTS / "decyzje.json"
    decisions = json.loads(decisions_path.read_text(encoding="utf-8")) if decisions_path.exists() else {}

    def save() -> None:
        decisions_path.write_text(json.dumps(decisions, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- etap 1: agenci bazowi + E1 ---
    e1_variants = {"dqn": [], "ddqn": ["--double"], "ddqn_n5_dueling": ["--double", "--n-step", "5", "--dueling"]}
    if not packed("e1"):
        log("etap 1: agenci bazowi + E1")
        jobs = [(f"e1_{v}_{s}", dqn(*f, "--out", "results/e1", "--seed", str(s),
                                    "--run-name", f"{v}_seed{s}"))
                for s in seeds for v, f in e1_variants.items()]
        if not (RESULTS / "baselines" / "summary.json").exists():
            jobs.insert(0, ("bazowi", ["experiments/baselines.py"]))
        run_parallel(jobs, args.workers)
        pack("e1")
    e1 = val_means("e1")
    best_algo = max(e1_variants, key=lambda v: e1[v])
    decisions["E1"] = {"walidacja": e1, "wybrany": best_algo}
    save()
    log(f"E1: {e1} -> {best_algo}")
    algo = e1_variants[best_algo]

    # --- etap 2: E2(a) ---
    base = [*algo, "--relative-spikes"]
    e2a_changes = {"bez_monet": ["--coin-reward", "0"], "per": ["--prioritized"],
                   "powtarzanie2": ["--action-repeat", "2"]}
    if not packed("e2_reprezentacja"):
        log("etap 2: E2(a)")
        variants = {"kolce_wzgledne": [], **e2a_changes}
        jobs = [(f"e2a_{v}_{s}", dqn(*base, *f, "--out", "results/e2_reprezentacja", "--seed", str(s),
                                     "--run-name", f"{v}_seed{s}"))
                for s in seeds for v, f in variants.items()]
        run_parallel(jobs, args.workers)
        pack("e2_reprezentacja")
    e2a = val_means("e2_reprezentacja")
    accepted = [c for c in e2a_changes if e2a[c] >= e2a["kolce_wzgledne"] + THRESHOLD]
    decisions["E2a"] = {"walidacja": e2a, "prog": THRESHOLD, "przyjete": accepted,
                        "uwaga": "powtarzanie akcji nie trafia do E2(b)/E3: tam decyzja w każdej klatce"}
    save()
    log(f"E2(a): {e2a} -> przyjęte {accepted}")
    final = list(base)
    for c in accepted:
        if c != "powtarzanie2":
            final += e2a_changes[c]
    decisions["konfiguracja_koncowa"] = final
    save()

    # --- etap 3: E2(b), E3, PPO ---
    demos = ROOT / "data" / "demos_heurystyka.npz"
    if not demos.exists():
        log("etap 3: demonstracje heurystyki")
        subprocess.run([PY, "experiments/collect_demos.py",
                        "--out", str(demos)], cwd=ROOT, check=True)
    hyper = {"baza": [], "gamma0995": ["--gamma", "0.995"], "skala01": ["--reward-scale", "0.1"]}
    if "--prioritized" in final:
        hyper["per_alfa04"] = ["--per-alpha", "0.4"]
    long_jobs, short_jobs = [], []
    if not packed("e3_dlugosc"):
        for s in seeds:
            long_jobs += [
                (f"e3_dqn_{s}", dqn(*final, "--total-steps", "5000000", "--out", "results/e3_dlugosc",
                                    "--seed", str(s), "--run-name", f"dqn_koncowy_seed{s}")),
                (f"e3_ppo_{s}", ["experiments/train_sb3.py", "--relative-spikes", "--total-steps", "5000000",
                                 "--out", "results/e3_dlugosc", "--seed", str(s), "--run-name", f"ppo_rel_seed{s}"]),
                (f"e3_ppo_bez_monet_{s}", ["experiments/train_sb3.py", "--relative-spikes", "--coin-reward",
                                           "0", "--total-steps", "5000000", "--out", "results/e3_dlugosc",
                                           "--seed", str(s), "--run-name", f"ppo_rel_bez_monet_seed{s}"]),
            ]
    if not packed("e3_dqfd"):
        long_jobs += [(f"e3_dqfd_{s}", dqn(*final, "--total-steps", "5000000", "--demos", str(demos),
                                           "--eps-start", "0.1", "--out", "results/e3_dqfd", "--seed", str(s),
                                           "--run-name", f"dqfd_seed{s}")) for s in seeds]
    if not packed("e2_hiperparametry"):
        short_jobs = [(f"e2b_{v}_{s}", dqn(*final, *f, "--total-steps", "2000000", "--out",
                                           "results/e2_hiperparametry", "--seed", str(s),
                                           "--run-name", f"{v}_seed{s}"))
                      for s in seeds for v, f in hyper.items()]
    if long_jobs or short_jobs:
        log("etap 3: E2(b), E3, PPO")
        run_parallel(long_jobs + short_jobs, args.workers)
        for exp in ("e3_dlugosc", "e3_dqfd", "e2_hiperparametry"):
            if not packed(exp):
                pack(exp)
    e2b = val_means("e2_hiperparametry")
    decisions["E2b"] = {"walidacja": e2b, "prog": THRESHOLD,
                        "powyzej_progu": [v for v in e2b if v != "baza" and e2b[v] >= e2b["baza"] + THRESHOLD]}
    save()
    log(f"E2(b): {e2b}")
    log("koniec wszystkich etapów")


if __name__ == "__main__":
    main()
