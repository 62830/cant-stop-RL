# Step 4: exploitability and paranoid gap of π (3-player)

π = SolverAgent on `runs/td3/main/ckpt/it0240.pt` (beats Solver+VH3 35.0% [34.1, 35.9], fair 1/3).
All numbers are luck-adjusted (`evaluate3_paired_detail`, ref = π), 1200 games per gate, 95% CI, in points of win rate.
π self-play win rate by seat: 37.9 / 33.6 / 28.5.

## Exploitability (`br_main`, 2 h, learner warm-started from π)
One seat plays a trained best response, the other two play π. Gain = learner win rate − 1/3 (seat-averaged).

| iter | gain | CI | by seat (0 / 1 / 2) |
|---|---|---|---|
| 50 | +0.14 | [−0.04, +0.32] | +0.35 / +0.01 / +0.06 |
| 100 | +0.05 | [−0.12, +0.23] | +0.38 / −0.12 / −0.10 |
| 150 | +0.02 | [−0.17, +0.21] | +0.32 / +0.02 / −0.27 |
| 187 | +0.03 | [−0.17, +0.23] | +0.13 / −0.11 / +0.06 |

No measurable exploit, no trend: π is a max^n equilibrium up to ~0.2 pt, against one-turn-solver deviations (a lower bound).

## Paranoid gap (`coal_main`, 3 h)
π in one seat; the other two jointly minimise π's win probability. Gap = 1/3 − π's win rate.

| iter | gap | CI | by π's seat (0 / 1 / 2) |
|---|---|---|---|
| 0 (untrained: π's net, flipped objective) | 0.97 | [0.72, 1.23] | 0.71 / 1.25 / 0.96 |
| 50 | 0.87 | [0.60, 1.14] | 0.45 / 1.17 / 0.99 |
| 100 | 0.91 | [0.65, 1.17] | 0.58 / 1.39 / 0.76 |
| 150 | 0.98 | [0.70, 1.25] | 0.69 / 1.18 / 1.05 |
| 200 | 1.15 | [0.88, 1.42] | 0.78 / 1.52 / 1.14 |
| 250 | 1.01 | [0.76, 1.27] | 0.47 / 1.41 / 1.17 |
| 298 | 0.99 | [0.66, 1.33] | 0.12 / 1.59 / 1.28 |

A coordinated pair costs π ~1 pt (33.3% → 32.3%), all of it from flipping the objective; coalition training adds nothing.
π is hurt least when it moves first. Kingmaking is a small effect, so the max^n definition of "optimal" is robust.

Pilots: `br_pilot`, `coalition_pilot` (12 min, 300-game gates). Dashboards: `<run>/dashboard.html`.
