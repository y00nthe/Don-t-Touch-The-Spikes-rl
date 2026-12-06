# Agenci bazowi — wyniki na seedach testowych

Poziom Medium, 200 epizodów testowych (seedy 20000–20199), limit 10000 kroków. Wartości: średnia ± odchylenie standardowe.

| Agent | Średni zwrot | Wynik (odbicia) | Mediana wyniku | Monety | Długość epizodu | Skuteczność* | Śmierć: kolce boczne / sufit / podłoga |
|---|---|---|---|---|---|---|---|
| Losowy (p = 0.04) | -90.8 ± 7.2 | 0.45 ± 0.60 | 0 | 0.18 ± 0.39 | 74.7 ± 52.2 | 0.0% | 58 / 54 / 88 |
| Heurystyczny | 494.4 ± 217.9 | 44.34 ± 15.88 | 42 | 7.62 ± 3.66 | 5153.6 ± 1821.0 | 3.0% | 194 / 0 / 0 |

\* odsetek epizodów, które przetrwały do obcięcia po 10 000 krokach.

## Strojenie agenta losowego (200 epizodów na wartość p, seedy 10000–10199)

| p | Średni zwrot | Wynik (odbicia) | Długość epizodu |
|---|---|---|---|
| 0.01 | -95.2 ± 3.5 | 0.15 ± 0.36 | 41.4 ± 19.4 |
| 0.02 | -93.3 ± 5.4 | 0.31 ± 0.48 | 56.4 ± 34.6 |
| 0.03 | -93.3 ± 5.4 | 0.34 ± 0.53 | 59.8 ± 37.3 |
| 0.04 **(wybrane)** | -92.1 ± 5.7 | 0.39 ± 0.54 | 67.1 ± 40.2 |
| 0.05 | -92.2 ± 5.5 | 0.40 ± 0.57 | 68.6 ± 42.4 |
| 0.06 | -92.5 ± 5.4 | 0.34 ± 0.53 | 65.8 ± 38.7 |
| 0.07 | -92.5 ± 5.7 | 0.28 ± 0.51 | 62.9 ± 36.5 |
| 0.08 | -92.7 ± 5.4 | 0.23 ± 0.49 | 60.3 ± 35.3 |
| 0.10 | -93.6 ± 3.8 | 0.14 ± 0.36 | 51.3 ± 20.1 |
| 0.12 | -94.0 ± 3.6 | 0.07 ± 0.26 | 46.7 ± 13.3 |
| 0.15 | -94.3 ± 3.6 | 0.04 ± 0.21 | 42.2 ± 10.6 |
| 0.20 | -94.8 ± 3.7 | 0.01 ± 0.10 | 36.9 ± 7.1 |
| 0.30 | -95.4 ± 3.7 | 0.00 ± 0.00 | 31.5 ± 3.9 |
