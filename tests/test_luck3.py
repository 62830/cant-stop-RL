import os, sys, copy, random
from collections import Counter
from functools import partial
from itertools import product
import numpy as np
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fastrules as fr
from game import Game
from baselines import V2
from heuristics import BEST_VH3
from solver_agent import SolverAgent
from eval3 import luck3, _game3, evaluate3, evaluate3_paired_detail

DICE = Counter(tuple(sorted(d)) for d in product(range(1, 7), repeat=4))  # all 1296 outcomes, by multiset
W = np.array(list(DICE.values())) / 1296

def test_luck3_unbiased():
    # mean luck vector over all 1296 dice is 0 (and each outcome's sums to 0): turn starts, mid-turn (with a claim) states
    random.seed(0)
    sts = [s for g in range(3) for s, _ in Game([SolverAgent(BEST_VH3), V2(), V2()][g:] + [V2()] * g).play(record=True)[:-1]
           if not s.wait_for_go and not s.end_turn]
    rng = random.Random(1)
    start, mid = [s for s in sts if not s.tmp_track], [s for s in sts if s.tmp_track]
    claim = fr.to_state(np.array([[0] * 7 + [5] + [0] * 5, [0] * 4 + [6] + [0] * 8, [0] * 13], np.int8), 1,
                        np.array([0] * 7 + [13] + [0, 0, 0, 0, 2], np.int8))  # seat 1 holds 7 at the top: seat 0 reset
    ref, dev = SolverAgent(BEST_VH3), []
    for s in rng.sample(start, 4) + rng.sample(mid, 6) + [claim]:
        s = copy.deepcopy(s)
        ls = []
        for d in DICE:
            s.dice = list(d)
            ls.append(luck3(ref, s))
        ls = np.array(ls)
        assert np.abs(ls.sum(1)).max() < 1e-12 and np.abs(ls).max() > 1e-3
        dev.append(np.abs(W @ ls).max())
    print(f'max |mean L| = {max(dev):.2e}')
    assert max(dev) < 1e-12

@pytest.mark.slow
def test_paired_matches_raw():
    # adjustment leaves the games (winners) unchanged; adjusted rates sum to 1 per seed
    mk = [partial(SolverAgent, BEST_VH3), V2, V2]
    raw = evaluate3(mk, 12, workers=2, seed=1)
    d = evaluate3_paired_detail(mk, 12, workers=2, seed=1)
    assert np.allclose([m for m, _ in d['raw']], raw['p']) and d['result'].shape == (4, 3, 3)
    assert abs(sum(m for m, _ in d['adj']) - 1) < 1e-12 and (d['n_events'] > 0).all()
