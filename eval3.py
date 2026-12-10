import os, random
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
from itertools import permutations
from multiprocessing import Pool
import numpy as np
from game import Game
from eval import wilson

def _play3(args):
    makes, orders, seeds = args
    agents = [m() for m in makes]
    out = []
    for s in seeds:
        for o in orders:
            random.seed(s)
            for a in agents:
                a.reset()
            score = Game([agents[i] for i in o]).play()
            out.append((s, o, o[score.index(max(score))]))
    return out

def evaluate3(makes, n=600, workers=8, seed=0):
    # makes: 3 agent factories (repeat the same object for identical agents). Each dice seed is played in every distinct
    # seat order (6, or 3 for [X, B, B]); n games in total. Returns win rate + 95% Wilson CI per entry of makes, and
    # win rate by seat for each entry and overall (fair: 1/3). CIs: Wilson at the effective n of a cluster SE over seeds
    # (a seed's games in all its seat orders are one cluster)
    label = [next(j for j in range(3) if makes[j] is m) for m in makes]
    orders = list({tuple(label[i] for i in o): o for o in reversed(list(permutations(range(3))))}.values())
    seeds = [seed * 1000003 + g for g in range(max(1, n // len(orders)))]
    with Pool(workers) as pool:
        games = sum(pool.map(_play3, [(makes, orders, seeds[i::2 * workers]) for i in range(2 * workers)]), [])
    wins = np.zeros((3, 3))  # [entry, seat]
    plays = np.zeros((3, 3))
    per_seed = {}
    for s, o, w in games:
        per_seed.setdefault(s, np.zeros(3))[w] += 1
        for seat, i in enumerate(o):
            plays[i, seat] += 1
        wins[w, o.index(w)] += 1
    n = len(games)
    p = wins.sum(1) / n
    by_seat = [[w / q if q else None for w, q in zip(*r)] for r in zip(wins, plays)]  # None: entry never in that seat
    var = np.array(list(per_seed.values())).var(0, ddof=1) / len(orders) ** 2 / len(per_seed)  # cluster variance of p
    n_eff = np.where(var > 0, p * (1 - p) / np.where(var > 0, var, 1), n)
    return {'n': n, 'orders': len(orders), 'p': p.tolist(), 'ci': [wilson(q * m, m) for q, m in zip(p, n_eff)],
            'n_eff': n_eff.tolist(), 'by_seat': by_seat, 'seat': (wins.sum(0) / n).tolist()}
