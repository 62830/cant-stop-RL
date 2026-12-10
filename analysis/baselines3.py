import os, sys, json, time, random, hashlib
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
from functools import partial
from multiprocessing import Pool
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'analysis')]
import fastrules as fr
from game import State
from baselines import RandomAgent, V2, v2tuned
from eval3 import evaluate3
from heuristics import VH3, design3, fit3
from solver_agent import SolverAgent
from phase3_vh import test_mask, ece

PILOT = '--pilot' in sys.argv
OUT = os.path.join(ROOT, 'runs', 'baselines3', *(['pilot'] if PILOT else []))
CACHE = os.path.join(OUT, 'cache')
RES = os.path.join(OUT, 'results.json')
GUESS = VH3((0.64, 0.66), (0.0, 0.0))
N_FIT, N_HOLD, N_SWEEP, N_RR = (200, 100, 300, 300) if PILOT else (1500, 300, 600, 1500)
GRID = [round(0.6 + 0.2 * i, 1) for i in range(8)] if PILOT else [round(0.6 + 0.1 * i, 1) for i in range(15)]
WORKERS = 8

def load():
    return json.load(open(RES)) if os.path.exists(RES) else {}

def stage(res, name, f):
    if name not in res:
        t = time.time()
        res[name] = f()
        res[name + '_seconds'] = round(time.time() - t, 1)
        json.dump(res, open(RES, 'w'), indent=1)
        print(name, json.dumps(res[name])[:600], flush=True)
    return res[name]

def _selfplay(args):
    make, n, seed, g0 = args
    random.seed(seed)
    agents = [make() for _ in range(3)]
    progs, ms, ws, gs = [], [], [], []
    for g in range(n):
        for a in agents:
            a.reset()
        s, starts = State(3), []
        while not s.is_terminal():
            if not s.tmp_track and not s.wait_for_go and not s.end_turn:
                starts.append(fr.from_state(s)[:2])
            s, _ = s.update(agents[s.cur_agent_idx].act(s))
        for prog, p in starts:
            progs.append(prog), ms.append(p), ws.append(s.get_winner()), gs.append(g0 + g)
    return np.array(progs), np.array(ms), np.array(ws), np.array(gs)

def selfplay(v, n, seed):
    key = json.dumps([v.theta.tolist(), v.bias.tolist(), n, seed])
    path = os.path.join(CACHE, hashlib.sha1(key.encode()).hexdigest()[:16] + '.npz')
    if not os.path.exists(path):
        chunks = 2 * WORKERS
        jobs = [(partial(SolverAgent, v), n // chunks + (i < n % chunks), seed * 1000 + i, i * 100000) for i in range(chunks)]
        with Pool(WORKERS) as pool:
            parts = pool.map(_selfplay, jobs)
        np.savez(path, **{k: np.concatenate([q[i] for q in parts]) for i, k in enumerate(('progs', 'm', 'w', 'g'))})
    d = np.load(path)
    return d['progs'], d['m'], d['w'], d['g']

def scores(P, m, w):
    # P [n, 3] by absolute seat -> test log-loss and per-relative-seat ECE (mover, next, last)
    rel = P[np.arange(len(m))[:, None], (m[:, None] + np.arange(3)) % 3]
    k = (w - m) % 3
    return {'logloss': float(-np.log(np.clip(P[np.arange(len(w)), w], 1e-12, 1)).mean()),
            'ece': [ece(rel[:, j], (k == j).astype(float)) for j in range(3)]}

def fit_round(data, policy):
    progs, m, w, g = data
    te = test_mask(g)
    theta, bias, iters = fit3(design3(progs[~te], m[~te]), w[~te])
    v = VH3(theta, bias)
    prior = np.bincount((w[~te] - m[~te]) % 3, minlength=3) / (~te).sum()
    return {'n_games': int(len(np.unique(g))), 'n_train': int((~te).sum()), 'n_test': int(te.sum()),
            'theta': theta.tolist(), 'bias': bias.tolist(), 'newton_iters': iters, 'prior_by_offset': prior.tolist(),
            'prior_logloss': float(-np.log(prior[(w[te] - m[te]) % 3]).mean()),
            'test': scores(v.mixed(progs[te], m[te]), m[te], w[te]),
            'policy_test': scores(policy.mixed(progs[te], m[te]), m[te], w[te])}

def fit_stage(policy, seed):
    t = time.time()
    data = selfplay(policy, N_FIT, seed)
    sp = time.time() - t
    out = fit_round(data, policy)
    out['selfplay_games_per_s'] = round(N_FIT / sp, 3) if sp > 1 else None
    return out

def main():
    os.makedirs(CACHE, exist_ok=True)
    res = load()
    if res.get('config', {}).get('grid') != GRID:
        res.pop('sweep', None)
    res['config'] = {'pilot': PILOT, 'n_fit': N_FIT, 'n_hold': N_HOLD, 'n_sweep': N_SWEEP, 'grid': GRID, 'n_rr': N_RR,
                     'guess': {'theta': GUESS.theta.tolist(), 'bias': GUESS.bias.tolist()}}
    r0 = stage(res, 'fit0', lambda: fit_stage(GUESS, 1))
    v0 = VH3(r0['theta'], r0['bias'])
    r1 = stage(res, 'fit1', lambda: fit_stage(v0, 2))
    v1 = VH3(r1['theta'], r1['bias'])

    def holdout():
        # fresh games of the round-0 fit (as fit1's data; seed disjoint from both rounds): fit0 vs fit1 log-loss
        progs, m, w, _ = selfplay(v0, N_HOLD, 5)
        return {'n_games': N_HOLD, 'n_rows': len(m), 'fit0': scores(v0.mixed(progs, m), m, w), 'fit1': scores(v1.mixed(progs, m), m, w)}
    hold = stage(res, 'holdout', holdout)
    keep = hold['fit1']['logloss'] <= hold['fit0']['logloss']
    best = v1 if keep else v0
    res['vh3'] = {'theta': best.theta.tolist(), 'bias': best.bias.tolist(), 'from': 'fit1' if keep else 'fit0'}
    sweep = stage(res, 'sweep', lambda: {str(th): evaluate3([partial(v2tuned, th), V2, V2], N_SWEEP, WORKERS, 3) for th in GRID})
    th = max(GRID, key=lambda x: sweep[str(x)]['p'][0])
    res['v2tuned3_threshold'] = th
    setup = {'threshold': th, 'vh3': res['vh3']}
    if res.get('rr_setup') != setup:
        for k in [k for k in res if k.startswith('rr ')]:
            del res[k]
    res['rr_setup'] = setup
    agents = {'Random': RandomAgent, 'V2': V2, 'V2Tuned3': partial(v2tuned, th), 'Solver+VH3': partial(SolverAgent, best)}
    for x in agents:
        for b in agents:
            if x != b:
                stage(res, f'rr {x} vs {b}', lambda: evaluate3([agents[x], agents[b], agents[b]], N_RR, WORKERS, 4))
    gps = lambda xs, bs: sum(res[f'rr {x} vs {b}']['n'] for x in xs for b in bs if x != b) / \
        sum(res[f'rr {x} vs {b}_seconds'] for x in xs for b in bs if x != b)
    rules, S = ('Random', 'V2', 'V2Tuned3'), 'Solver+VH3'
    res['throughput'] = {'solver_selfplay_3_solvers': [r0['selfplay_games_per_s'], r1['selfplay_games_per_s']],
                         'rule_agents_only': gps(rules, rules), 'solver_as_X_1_solver': gps([S], rules),
                         'solver_as_B_2_solvers': gps(rules, [S])}
    json.dump(res, open(RES, 'w'), indent=1)
    report(res)

def report(res):
    for r in ('fit0', 'fit1'):
        f = res[r]
        print(f"{r}: theta={np.round(f['theta'], 4).tolist()} bias={np.round(f['bias'], 4).tolist()} iters={f['newton_iters']} "
              f"test ll={f['test']['logloss']:.4f} (prior {f['prior_logloss']:.4f}, policy {f['policy_test']['logloss']:.4f}) "
              f"ECE={np.round(f['test']['ece'], 4).tolist()}")
    h = res['holdout']
    print(f"holdout ({h['n_games']} games): fit0 ll={h['fit0']['logloss']:.4f} ECE={np.round(h['fit0']['ece'], 4).tolist()}, "
          f"fit1 ll={h['fit1']['logloss']:.4f} ECE={np.round(h['fit1']['ece'], 4).tolist()}")
    print('VH3:', res['vh3'])
    print('V2Tuned3 sweep [X, V2, V2]:', {k: round(v['p'][0], 3) for k, v in res['sweep'].items()}, '-> threshold', res['v2tuned3_threshold'])
    names = ['Random', 'V2', 'V2Tuned3', 'Solver+VH3']
    print('round robin: X win rate in [X, B, B] (fair 1/3), 95% CI; rows X, columns B')
    print(' ' * 12 + ''.join(f'{b:>22s}' for b in names))
    for x in names:
        r = [res.get(f'rr {x} vs {b}') for b in names]
        print(f'{x:12s}' + ''.join(f"{q['p'][0]:.3f} [{q['ci'][0][0]:.3f},{q['ci'][0][1]:.3f}]".rjust(22) if q else ' ' * 21 + '-' for q in r))
    print('throughput:', json.dumps(res['throughput']))

if __name__ == '__main__':
    if 'report' in sys.argv:
        report(load())
    else:
        main()
