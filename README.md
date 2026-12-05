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

pytest                            # testy środowiska, agentów i zgodności z grą w TS
python experiments/baselines.py   # strojenie i ewaluacja agentów bazowych -> results/baselines/
python experiments/train_dqn.py           # uczenie DQN + test najlepszego modelu (katalog wyników: --out)
python experiments/train_dqn.py --double  # to samo dla Double DQN
```

Wszyscy agenci są testowani na tych samych seedach (`rl/dtts_rl/seeds.py`).

Port logiki gry (`rl/dtts_rl/game.py`) jest sprawdzany testem zgodności z wersją
w TypeScript: `npm run parity:traces` generuje referencyjne przebiegi
(`rl/tests/fixtures/parity_traces.json.gz`), a `rl/tests/test_parity.py`
porównuje z nimi stan gry po każdym kroku (dokładna równość liczb).

## Struktura repozytorium

```
src/          kod gry
tests/        testy logiki gry
scripts/      generator przebiegów referencyjnych do testu zgodności
rl/dtts_rl/   środowisko DTTSEnv (port gry do Pythona) i agenci bazowi
rl/tests/     testy Pythona (zgodność z TS, środowisko, agenci)
experiments/  skrypty eksperymentów RL
results/      wyniki, wykresy i logi z uczenia
report/       raport projektowy (LaTeX + PDF)
public/       zasoby gry (grafika monety)
```
