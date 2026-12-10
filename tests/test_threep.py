import os, sys, random
from functools import partial
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fastrules as fr
from game import Game, State, Action
from baselines import V2, RandomAgent
from heuristics import VH, VH3, design3, fit3
from solver_agent import SolverAgent
import pytest
from turn_solver import stop_values, solve_turn
from eval3 import evaluate3
from test_fastrules import _tmp

def _states(n_games=60, seed=0):
    random.seed(seed)
    out = []
    for g in range(n_games):
        agents = [V2(), RandomAgent(), RandomAgent()]
        out += [s for s, _ in Game(agents[g % 3:] + agents[:g % 3]).play(record=True)[:-1] if not s.end_turn]
    return random.Random(seed).sample(out, 1500)

def test_rules_match_state():
    out = np.empty((fr.MAX_PICKS, 13), np.int8)
    n_stop = n_pick = 0
    for s in _states():
        prog, p, tmp = fr.from_state(s)
        assert prog.shape == (3, 13)
        t = fr.to_state(prog, p, tmp, wait_for_go=s.wait_for_go)
        assert t.num_agents == 3 and t.track_state == s.track_state and t.score == s.score
        if s.wait_for_go:
            s.update(Action('stop'))
            assert np.array_equal(fr.from_state(s)[0], fr.apply_stop(prog, p, tmp))
            n_stop += 1
        else:
            legal = s.get_legal_actions()
            ref = set() if legal[0].is_null() else {_tmp(*s.unsafe_pick(a)) for a in legal}
            n = fr.picks(prog, p, tmp, fr.roll_index(s.dice), out)
            assert {tuple(o) for o in out[:n]} == ref
            n_pick += 1
    assert n_stop > 100 and n_pick > 100

def test_claim_resets_both_opponents():
    s = State(3)
    s.cur_agent_idx = 1
    for q, h in enumerate((4, 9, 6)):
        s.track_state[7][q] = h
    s.track_state[5][2] = 9  # column 5 blocked by seat 2
    s.tmp_track, s.tmp_progress, s.wait_for_go = [7], [13], True
    prog, p, tmp = fr.from_state(s)
    assert fr.blocked(prog, 5) and not fr.blocked(prog, 7)
    s.update(Action('stop'))
    new = fr.apply_stop(prog, p, tmp)
    assert np.array_equal(fr.from_state(s)[0], new) and new[:, 7].tolist() == [0, 13, 0]

def _boards(n=200, players=3, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, fr.LEN + 1, (n, players, 13)).astype(np.int8)

def test_vh3_softmax_and_two_player_reduction():
    v = VH3((0.7, 0.5), (0.2, -0.1))
    P = v(_boards(), 1)
    assert P.shape == (200, 3) and np.allclose(P.sum(1), 1)
    b2 = _boards(players=2)
    vh = VH('claim_top3', [0.6431, 0.6591], 0.2690)
    for m in (0, 1):
        assert np.allclose(VH3(vh.theta, (-vh.bias,))(b2, m)[:, m], vh(b2, m))

def test_fit3_recovers_parameters():
    rng = np.random.default_rng(0)
    progs, ms = _boards(20000), rng.integers(0, 3, 20000)
    true = VH3((1.2, 0.8), (-0.3, -0.5))
    P = true.mixed(progs, ms)
    y = (P.cumsum(1) < rng.random((len(P), 1))).sum(1)
    theta, bias, it = fit3(design3(progs, ms), y)
    assert it < 20 and np.allclose(np.r_[theta, bias], [1.2, 0.8, -0.3, -0.5], atol=0.15)

def test_stop_values_three_player():
    prog = np.minimum(_boards(1, seed=3)[0], np.maximum(fr.LEN - 1, 0)).astype(np.int8)  # no claims
    v = VH3()
    keys = np.array([0, fr.key(fr.apply_move(prog, 2, np.zeros(13, np.int8), 6, 8))])
    stop, bust = stop_values(prog, 2, v, keys)
    assert stop[0] == -np.inf and np.isclose(bust, v(prog[None], 0)[0, 2])
    assert np.isclose(stop[1], v(fr.apply_stop(prog, 2, fr.decode(keys[1]))[None], 0)[0, 2])

def test_vh3_two_player_solve_matches_vh():
    vh = VH('claim_top3', [0.6431, 0.6591], 0.2690)
    prog = np.minimum(_boards(1, players=2, seed=4)[0], np.maximum(fr.LEN - 1, 0)).astype(np.int8)
    for p in (0, 1):
        a, b = solve_turn(prog, p, vh), solve_turn(prog, p, VH3(vh.theta, (-vh.bias,)))
        assert np.allclose(a.best, b.best) and np.allclose(a.bust_val, b.bust_val)

def test_two_player_value_fn_rejected_in_three_player():
    with pytest.raises(ValueError, match='2-player value function'):
        solve_turn(np.zeros((3, 13), np.int8), 0, VH('claim_top3', [0.6, 0.6], 0.2))

def test_solver_agent_games():
    random.seed(1)
    for g in range(2):
        agents = [SolverAgent(VH3()), V2(), RandomAgent()]
        s = State(3)
        while not s.is_terminal():
            a = agents[s.cur_agent_idx].act(s)
            assert a in s.get_legal_actions()
            s, _ = s.update(a)
        assert s.get_winner() >= 0

def test_evaluate3_identical_agents():
    # deterministic identical agents: every seed's winning seat is filled by each entry in 2 of the 6 orders
    r = evaluate3([V2, partial(V2), partial(V2)], n=60, workers=2)
    assert r['orders'] == 6 and r['n'] == 60 and np.allclose(r['p'], 1 / 3) and np.isclose(sum(r['seat']), 1)
