import os, sys, json, random
import numpy as np
import pytest
import torch
from numba import njit
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import fastrules as fr
import turn_solver as ts
from game import State
from heuristics import VH3
from solver_agent import SolverAgent
from value_net import NetV, FusedNet, make_net, features
from heuristics import BEST_VH3
from td3_train import rot, rel

def boards(n, seed=0, players=3):
    rng = np.random.default_rng(seed)
    progs = np.zeros((n, players, 13), np.int8)
    for c in range(2, 13):
        progs[:, :, c] = rng.integers(0, fr.LEN[c], (n, players))
        claim = rng.random(n) < 0.15
        progs[claim, rng.integers(0, players), c] = fr.LEN[c]
        progs[claim, :, c] = np.where(progs[claim, :, c] == fr.LEN[c], fr.LEN[c], 0)
    return progs

def net3(seed=0):
    torch.manual_seed(seed)
    return NetV(make_net((64, 32), 3))

@njit(cache=True)
def _all_vecs(depth, child, stop, go, best, S, bust_vec, limit, order):
    # reference: every row's vector, children first (independent of _start_vec's forward pass)
    ptr, cmv, crow = child
    vec = S.copy()
    for i in order:
        if depth[i] == limit or stop[i] >= 1.0 or not go[i] > stop[i]:
            continue
        acc = np.zeros(S.shape[1])
        for r in range(fr.N_ROLLS):
            v, k = -1.0, -1
            for j in range(fr.ROLL_NPAIRS[r]):
                u = fr.ROLL_UPAIR[r, j]
                a, b = fr.UPAIRS[u]
                pair = False
                for e in range(ptr[i], ptr[i + 1]):
                    if cmv[e] == 11 + u:  # both sums placeable: the pair move is forced
                        pair = True
                        if best[crow[e]] > v:
                            v, k = best[crow[e]], crow[e]
                for e in range(ptr[i], ptr[i + 1]):
                    if not pair and cmv[e] < 11 and (cmv[e] + 2 == a or cmv[e] + 2 == b) and best[crow[e]] > v:
                        v, k = best[crow[e]], crow[e]
            acc += fr.ROLL_PROB[r] * (bust_vec if k < 0 else vec[k])
        vec[i] = acc
    return vec

def test_vector_propagation():
    n = 0
    for vf in (BEST_VH3, net3().fused()):
        for prog, p in zip(boards(3, 1), (0, 1, 2)):
            sol = ts.solve_turn(prog, p, vf, vec=True)
            assert np.isclose(sol.vec[p], sol.value(np.zeros(13, np.int8)), atol=1e-12) and np.isclose(sol.vec.sum(), 1, atol=1e-9)
            stop, _, S, bv = ts.stop_values(prog, p, vf, sol.keys, True)
            assert np.array_equal(stop, sol.stop) and np.allclose(S[sol.stop == 1], np.eye(3)[p]) and np.isclose(bv[p], sol.bust_val)
            ref = _all_vecs(sol.depth, sol.child, sol.stop, sol.go, sol.best, S, bv, sol.limit, sol.order)
            np.testing.assert_allclose(sol.vec, ref[0], atol=1e-12)
            fin = ~np.isnan(ref[:, 0])
            np.testing.assert_allclose(ref[fin, p], sol.best[fin], atol=1e-12)
            n += 1
    # 2 players: (P(0 wins), P(1 wins)) with the mover's component the solver value
    sol = ts.solve_turn(boards(1, 2, 2)[0], 1, VH3(BEST_VH3.theta, (-0.27,)), vec=True)
    assert np.isclose(sol.vec[1], sol.best[0]) and np.isclose(sol.vec.sum(), 1)

def test_fused_matches_generic():
    v = net3(1)
    f = v.fused()
    assert isinstance(f, FusedNet) and f.players == 3
    for prog, p in zip(boards(5, 3), (0, 1, 2, 0, 2)):
        keys = fr.enumerate_turn(prog, p)[0]
        a, b = ts.stop_values(prog, p, v, keys, True), ts.stop_values(prog, p, f, keys, True)
        fin = np.isfinite(a[0])
        np.testing.assert_allclose(b[0][fin], a[0][fin], atol=1e-6)
        np.testing.assert_allclose(b[2][fin], a[2][fin], atol=1e-6)
        np.testing.assert_allclose(b[3], a[3], atol=1e-6)
        np.testing.assert_allclose(ts.solve_turn(prog, p, f, vec=True).vec, ts.solve_turn(prog, p, v, vec=True).vec, atol=1e-6)
    # self-play (the first 80 actions of a game): identical actions
    trace = []
    for vf in (v, f):
        random.seed(0)
        agent, s, acts = SolverAgent(vf), State(3), []
        while not s.is_terminal() and len(acts) < 80:
            act = agent.act(s)
            acts.append(str(act))
            s, _ = s.update(act)
        trace.append(acts)
    assert trace[0] == trace[1] and len(trace[0]) == 80

def test_seat_rotation_symmetry():
    v, progs = net3(2), boards(300, 4)
    f0 = features(progs, 0)
    assert f0.shape == (300, 3 * 83) and (f0[:, :72].sum(1) == np.minimum(progs[:, 0, 2:], fr.LEN[2:] - 1).sum(1)).all()
    P = v(progs, 1)
    assert P.shape == (300, 3) and np.allclose(P.sum(1), 1)
    for k in (1, 2):
        rp = np.roll(progs, k, 1)  # seat i -> seat i + k
        assert (features(rp, (1 + k) % 3) == features(progs, 1)).all()
        np.testing.assert_allclose(v(rp, (1 + k) % 3), np.roll(P, k, 1), atol=1e-6)
    ms = np.arange(300) % 3
    for m in range(3):
        assert (features(rot(progs, ms)[ms == m], 0) == features(progs[ms == m], m)).all()
    np.testing.assert_allclose(rel(v(progs, 1), np.ones(300, int)), v(rot(progs, np.ones(300, int)), 0), atol=1e-6)

@pytest.mark.slow
def test_tiny_run_and_resume(tmp_path, run_main, monkeypatch):
    import td3_train, types
    sys.path.insert(0, os.path.join(ROOT, 'analysis'))
    import dash3
    fit = td3_train.fit  # the warm start's 7000 fit steps -> 50 each phase (TD updates take ~1 step)
    monkeypatch.setattr(td3_train, 'fit', lambda net, X, Y, steps, *a: fit(net, X, Y, min(steps, 50), *a))
    gates = []  # the gate subprocess, in-process
    monkeypatch.setattr(td3_train, 'subprocess', types.SimpleNamespace(run=lambda cmd, check: gates.append(run_main(td3_train, *cmd[2:]))))
    run = lambda *extra: run_main(td3_train, '--run', 'test', '--workers', '2', '--warm_games', '3', '--games', '2', '--iters', '1',
                                  '--n_resid', '4', '--calib_every', '1', '--resid_every', '1', '--hidden', '16,8', '--gate_n', '3',
                                  '--threads', '1', *extra)
    d = tmp_path / 'runs' / 'td3' / 'test'
    run()
    run('--resume')
    assert len(gates) == 2 and (d / 'DONE').exists()
    recs = [json.loads(l) for l in open(d / 'metrics.jsonl')]
    assert {'config', 'warm', 'update', 'iter', 'calib', 'gate', 'resume'} <= {r['kind'] for r in recs}
    it = [r for r in recs if r['kind'] == 'iter']
    assert [r['iter'] for r in it] == [1, 2] and it[0]['residual'] >= 0 and len(it[0]['v_mean']) == 3
    assert [r['iter'] for r in recs if r['kind'] == 'gate'] == [1, 2]
    assert NetV.load(str(d / 'ckpt' / 'it0002.pt'))(boards(5), 0).shape == (5, 3)
    run_main(dash3, 'test')
    assert 'base64' in open(d / 'dashboard.html').read()
