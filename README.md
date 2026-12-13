# Don't Touch The Spikes – RL

Agent uczenia ze wzmocnieniem uczący się grać w grę 2D wzorowaną na „Don’t Touch the Spikes”. Projekt z przedmiotu Uczenie się ze wzmocnieniem.

## Zasady gry

- Ptak leci w poziomie ze stałą prędkością i odbija się od lewej i prawej ściany.
- Każde odbicie od ściany to 1 punkt.
- Po odbiciu na ścianie, do której leci ptak, pojawiają się kolce w losowych miejscach.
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
pip install -e ".[test]"

pytest                                # testy (w tym zgodność portu gry z wersją w TS)
python experiments/baselines.py       # agenci bazowi -> results/baselines/
python experiments/planner.py         # planer (górna granica) -> results/planner/
```

`train_dqn.py` uczy agenta DQN i testuje najlepszy model; warianty i zmiany włącza się flagami (lista: `--help`). Eksperymenty z raportu (każde polecenie dla `--seed 0`, `1` i `2`):

```bash
DQN="python experiments/train_dqn.py --double --n-step 5 --dueling"
FINAL="--relative-spikes --prioritized --coin-reward 0 --total-steps 5000000"

# E1: warianty algorytmu (1M kroków)
python experiments/train_dqn.py --out results/e1 --seed 0     # oraz: --double
$DQN --out results/e1 --seed 0

# E2(a): kolce względne i pojedyncze zmiany (1M kroków)
$DQN --out results/e2_reprezentacja --relative-spikes --seed 0
$DQN --out results/e2_reprezentacja --relative-spikes --prioritized --seed 0 --run-name per_seed0
#   analogicznie: --coin-reward 0, --action-repeat 2

# E2(b): konfiguracja końcowa (5M kroków)
$DQN --out results/e3_dlugosc $FINAL --action-repeat 2 --seed 0 --run-name dqn_koncowa_seed0

# E3: konfiguracja końcowa z decyzją w każdej klatce (punkt odniesienia dla DQfD)
$DQN --out results/e3_dlugosc $FINAL --seed 0 --run-name dqn_najlepszy_seed0

python experiments/summarize_runs.py results/e1 --pack   # wszystkie przebiegi w jednym results/e1/summary.json
```

Wyniki są zapisywane w JSON, po jednym `summary.json` na eksperyment. Wszyscy agenci są testowani na tych samych seedach (`rl/dtts_rl/seeds.py`). Zgodność portu gry (`rl/dtts_rl/game.py`) z wersją w TS sprawdza `rl/tests/test_parity.py` na przebiegach z `npm run parity:traces`.

## Struktura repozytorium

```
src/          kod gry
scripts/      generator przebiegów referencyjnych do testu zgodności (i jego RNG)
rl/dtts_rl/   pakiet Pythona: port gry, środowisko DTTSEnv, agenci bazowi, planer, DQN
rl/tests/     testy Pythona (zgodność z TS, środowisko, agenci, DQN)
experiments/  skrypty eksperymentów RL
results/      wyniki eksperymentów (po jednym summary.json na eksperyment)
report/       raport projektowy (LaTeX + PDF)
public/       zasoby gry (grafika monety)
```
