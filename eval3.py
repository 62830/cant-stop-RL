import os, math, random
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
from itertools import permutations
from multiprocessing import Pool
import numpy as np
import fastrules as fr
from game import State
from eval import wilson, roll_luck, _ci, _sd
from heuristics import BEST_VH3

def luck3(ref, s):
    # per-seat luck L [N] at a chance event (see roll_luck; None: no event): the mover m gets A_t - E_t, each other seat j
    # -(A_t - E_t) w_j with w_j = V_j / (1 - V_m), V = R's value vector at the current stop board with m + 1 to move
    # (the bust board at turn start). Pre-roll weights keep E[L] = 0 and sum(L) = 0. For a softmax R (VH3) whose others'
    # scores the turn leaves alone (no claim reset) this is R's exact vector change
    r = roll_luck(ref, s)
    if r is None:
        return None
    prog, m, tmp = fr.from_state(s)
    v = ref.value_fn(fr.apply_stop(prog, m, tmp)[None], (m + 1) % len(prog))[0]
    w = -v / (1 - v[m]) if v[m] < 1 - 1e-12 else np.full(len(v), -1 / (len(v) - 1))
    w[m] = 1
    return (r[0] - r[1]) * w

def _game3(agents, seed, refs=None):
    # (winning seat, per-seat luck sum, number of chance events) of the game with dice seed `seed`; refs: per-seat R
    random.seed(seed)
    for a in agents + list(refs or ()):
        a.reset()
    for a in agents:
        if hasattr(a, 'sit'):
            a.sit(agents)
    s, luck, n = State(len(agents)), np.zeros(len(agents)), 0
    while not s.is_terminal():
        act = agents[s.cur_agent_idx].act(s)
        if refs and not s.wait_for_go and not s.end_turn:
            x = luck3(refs[s.cur_agent_idx], s)
            if x is not None:
                luck += x
                n += 1
        s, _ = s.update(act)
    return s.get_winner(), luck, n

def _play3(args):
    # an agent built around the very ref object (pickled in the same job, so identity survives) doubles as R
    makes, orders, seeds, ref = args
    agents, refs = [m() for m in makes], None
    if ref is not None:
        from solver_agent import SolverAgent
        r = SolverAgent(ref)
        refs = [x if type(x) is SolverAgent and x.value_fn is ref and x.depth is None and not (x.v2_picks or x.v2_gostop)
                else r for x in agents]
    out = []
    for s in seeds:
        for o in orders:
            w, luck, n = _game3([agents[i] for i in o], s, refs and [refs[i] for i in o])
            out.append((s, o, o[w], luck[np.argsort(o)], n))  # luck by entry
    return out

def _run3(makes, n, workers, seed, ref=None):
    label = [next(j for j in range(3) if makes[j] is m) for m in makes]
    orders = list({tuple(label[i] for i in o): o for o in reversed(list(permutations(range(3))))}.values())
    seeds = [seed * 1000003 + g for g in range(max(1, n // len(orders)))]
    with Pool(workers) as pool:
        return orders, sum(pool.map(_play3, [(makes, orders, seeds[i::2 * workers], ref) for i in range(2 * workers)]), [])

def evaluate3(makes, n=600, workers=8, seed=0):
    # makes: 3 agent factories (repeat the same object for identical agents). Each dice seed is played in every distinct
    # seat order (6, or 3 for [X, B, B]); n games in total. Returns win rate + 95% Wilson CI per entry of makes, and
    # win rate by seat for each entry and overall (fair: 1/3). CIs: Wilson at the effective n of a cluster SE over seeds
    # (a seed's games in all its seat orders are one cluster)
    orders, games = _run3(makes, n, workers, seed)
    wins = np.zeros((3, 3))  # [entry, seat]
    plays = np.zeros((3, 3))
    per_seed = {}
    for s, o, w, _, _ in games:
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

def evaluate3_paired(makes, n=600, workers=8, seed=0, ref=BEST_VH3):
    # luck-adjusted win rate (mean, 95% CI) per entry of makes; see evaluate3_paired_detail
    return evaluate3_paired_detail(makes, n, workers, seed, ref)['adj']

def evaluate3_paired_detail(makes, n=600, workers=8, seed=0, ref=BEST_VH3, boot=2000):
    # games as evaluate3; each also scores Y_i = 1[entry i wins] - sum_t L_t,i over chance events (luck3, reference solver
    # R = solve_turn(., ., ref)), an unbiased control variate. Per entry over seed clusters (mean of a seed's seat orders):
    # raw / adj (mean, 95% normal CI), their SDs, var_ratio raw/adj (estimate, bootstrap 95% CI over seeds); arrays
    # result, luck [seeds, orders, 3] (by entry) and n_events [seeds, orders]; perms: the seat orders (entry per seat)
    orders, games = _run3(makes, n, workers, seed, ref)
    k = len(orders)
    games.sort(key=lambda g: (g[0], orders.index(g[1])))
    res = np.array([np.eye(3)[g[2]] for g in games]).reshape(-1, k, 3)
    luck = np.array([g[3] for g in games]).reshape(-1, k, 3)
    events = np.array([g[4] for g in games], float).reshape(-1, k)
    raw, adj = res.mean(1), (res - luck).mean(1)
    idx = np.random.default_rng(0).integers(0, len(raw), (boot, len(raw)))
    ratio = raw[idx].var(1, ddof=1) / np.maximum(adj[idx].var(1, ddof=1), 1e-300)  # [boot, 3]
    return dict(n=len(games), orders=k, perms=orders, seeds=len(raw), raw=[_ci(x) for x in raw.T], adj=[_ci(x) for x in adj.T],
                sd_raw=[_sd(x) for x in raw.T], sd_adj=[_sd(x) for x in adj.T],
                var_ratio=[(_sd(r) ** 2 / max(_sd(a) ** 2, 1e-300), tuple(np.percentile(q, [2.5, 97.5])))
                           for r, a, q in zip(raw.T, adj.T, ratio.T)],
                events=float(events.mean()), result=res, luck=luck, n_events=events)
