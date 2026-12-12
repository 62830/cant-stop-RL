import os, sys, json, time
from functools import partial
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from baselines import v2tuned
from eval import n_needed, _ci
from eval3 import evaluate3, evaluate3_paired_detail
from heuristics import VH3, BEST_VH3
from solver_agent import SolverAgent

N, N_RAW, W = 600, 300, 8
OUT = os.path.join(ROOT, 'runs', 'eval3_paired', 'pilot.json')
S, S2 = partial(SolverAgent, BEST_VH3), partial(SolverAgent, VH3(BEST_VH3.theta * 1.08, BEST_VH3.bias))
MATCHES = {'S vs V2Tuned3': [S, partial(v2tuned, 1.4)], "S vs S'": [S, S2]}

def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for name, (x, b) in MATCHES.items():
        if name in res:
            continue
        t = time.time()
        d = evaluate3_paired_detail([x, b, b], N, W, seed=7)
        tp = time.time() - t
        t = time.time()
        evaluate3([x, b, b], N_RAW, W, seed=7)
        tr = time.time() - t
        k = d['orders']
        res[name] = {k_: d[k_] for k_ in ('n', 'orders', 'seeds', 'raw', 'adj', 'sd_raw', 'sd_adj', 'var_ratio', 'events')}
        res[name].update(sec_per_game_paired=tp / d['n'], sec_per_game_raw=tr / N_RAW, overhead=tp / d['n'] / (tr / N_RAW),
                         games_for_mde={f'{m}pt': {'raw': k * n_needed(d['sd_raw'][0], m / 100), 'adj': k * n_needed(d['sd_adj'][0], m / 100)}
                                        for m in (1, 0.5)})
        json.dump(res, open(OUT, 'w'), indent=1)
        print(name, json.dumps(res[name]), flush=True)
    rep = 'S vs V2Tuned3, seed 8 (paired only)'  # replicate: raw moved 0.603 -> 0.553 between seeds, adj 0.565 -> 0.567
    if rep not in res:
        b = MATCHES['S vs V2Tuned3'][1]
        d = evaluate3_paired_detail([S, b, b], N, W, seed=8)
        res[rep] = {k: d[k] for k in ('raw', 'adj', 'sd_raw', 'sd_adj', 'var_ratio')}
        res[rep]['mean_luck'] = [_ci(x) for x in d['luck'].mean(1).T]
        json.dump(res, open(OUT, 'w'), indent=1)
        print(rep, json.dumps(res[rep]), flush=True)

if __name__ == '__main__':
    main()
