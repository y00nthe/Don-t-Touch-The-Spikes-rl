# Don't Touch The Spikes – RL

Agent uczenia ze wzmocnieniem uczący się grać w grę 2D wzorowaną na „Don’t Touch the Spikes”. Projekt z przedmiotu Uczenie się ze wzmocnieniem.

## Zasady gry

- Ptak leci w poziomie ze stałą prędkością i odbija się od lewej i prawej ściany.
- Każde odbicie od ściany to 1 punkt.
- Po odbiciu na ścianie, do której leci ptak, pojawiają się kolce w losowych miejscach.
- Na każdej ścianie zawsze zostaje wolna luka z 3 sąsiednich miejsc.
- Sufit i podłoga są pokryte kolcami. Dotknięcie dowolnego kolca kończy grę.
- Co 5 punktów kolców jest więcej, ale zawsze zostają co najmniej 4 wolne miejsca.
- Monety zwiększają licznik monet i nie wpływają na rozgrywkę.

| Poziom | Prędkość [px/s] | Kolce na starcie |
|--------|-----------------|------------------|
| Easy   | 150             | 2                |
| Medium | 200             | 3                |
| Hard   | 250             | 4                |
| Expert | 300             | 5                |

## Sterowanie

- **Klik** – wybór poziomu w menu
- **Spacja** – skok, a po przegranej restart
- **Esc** – powrót do menu

## Wymagania

- [Node.js](https://nodejs.org/) w wersji 20 lub nowszej
- Python 3.10+ (środowisko RL i agenci)

## Uruchomienie

```bash
npm install
npm run dev
```

## Środowisko RL (Python)

```bash
python -m venv .venv
.venv/Scripts/activate            # Linux/macOS: source .venv/bin/activate
pip install -e ".[test,plot,ppo]"

pytest                                         # testy (w tym zgodność portu gry z wersją w TS)
python experiments/baselines.py                # agenci bazowi -> results/baselines/
```

`train_dqn.py` uczy agenta DQN i testuje najlepszy model; warianty i zmiany włącza się flagami (lista: `--help`). Eksperymenty z raportu (każde polecenie dla `--seed 0`, `1` i `2`):

```bash
DQN="python experiments/train_dqn.py --double --n-step 5 --dueling"
FINAL="--relative-spikes --prioritized --coin-reward 0"

# E1: warianty algorytmu (1M kroków)
python experiments/train_dqn.py --out results/e1 --seed 0     # oraz: --double
$DQN --out results/e1 --seed 0

# E2(a): kolce względne i pojedyncze zmiany (1M kroków)
$DQN --out results/e2_reprezentacja --relative-spikes --seed 0
$DQN --out results/e2_reprezentacja --relative-spikes --prioritized --seed 0 --run-name per_seed0
#   analogicznie: --coin-reward 0, --action-repeat 2

# E2(b): konfiguracja końcowa i jedna zmiana hiperparametru (2M kroków)
$DQN $FINAL --total-steps 2000000 --out results/e2_hiperparametry --seed 0 --run-name baza_seed0
#   analogicznie: --gamma 0.995, --per-alpha 0.4, --reward-scale 0.1

# E3: konfiguracja końcowa bez i z demonstracjami heurystyki (DQfD), 5M kroków
python experiments/collect_demos.py --out data/demos_heurystyka.npz
$DQN $FINAL --total-steps 5000000 --out results/e3_dlugosc --seed 0 --run-name dqn_koncowy_seed0
$DQN $FINAL --total-steps 5000000 --demos data/demos_heurystyka.npz --eps-start 0.1 --out results/e3_dqfd --seed 0 --run-name dqfd_seed0

# Punkt odniesienia: PPO (oraz z --coin-reward 0)
python experiments/train_sb3.py --relative-spikes --total-steps 5000000 --out results/e3_dlugosc --seed 0 --run-name ppo_rel_seed0

python experiments/summarize_runs.py results/e1 --pack   # wszystkie przebiegi w jednym results/e1/summary.json
```

Wyniki są zapisywane w JSON, po jednym `summary.json` na eksperyment. Wszyscy agenci są testowani na tych samych seedach (`rl/dtts_rl/seeds.py`). Zgodność portu gry (`rl/dtts_rl/game.py`) z wersją w TS sprawdza `rl/tests/test_parity.py` na przebiegach z `npm run parity:traces`.

## Struktura repozytorium

```
repozytorium/
|-- src/                 gra w TypeScript (logika: gamepanel.ts)
|-- scripts/             generateParityTraces.ts - przebiegi referencyjne
|-- rl/
|   |-- dtts_rl/
|   |   |-- game.py      port logiki gry do Pythona
|   |   |-- env.py       środowisko DTTSEnv (gymnasium)
|   |   |-- agents.py    agent losowy i heurystyczny
|   |   |-- dqn.py       DQN i warianty (Double, n-step, dueling, PER)
|   |   |-- demos.py     demonstracje eksperta (DQfD)
|   |   |-- evaluation.py, seeds.py
|   `-- tests/           testy Pythona (zgodność z TS, env, agenci, DQN)
|-- experiments/         run_all.py (wszystkie eksperymenty),
|                        baselines.py, train_dqn.py, train_sb3.py,
|                        collect_demos.py, summarize_runs.py,
|                        plot_learning.py
|-- results/             wyniki w JSON (summary.json na eksperyment)
|-- public/              zasoby gry (grafika monety)
|-- pyproject.toml       zależności Pythona
|-- report/              raport (LaTeX)
`-- README.md            instrukcja uruchomienia
```
