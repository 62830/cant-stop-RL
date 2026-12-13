import os, sys, json
import numpy as np
import pytest
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import fastrules as fr
from turn_solver import solve_turn, plan_vec
from solver_agent import SolverAgent, LearnerAgent, Target
from br3_train import target, fit
from value_net import NetV
from test_td3 import boards, net3

def test_target_wrapper():
    f = net3(5).fused()
    for prog, p in zip(boards(2, 6), (0, 1)):
        keys = fr.enumerate_turn(prog, p)[0]
        B = np.r_[[fr.apply_stop(prog, p, fr.decode(k)) for k in keys[1:]], prog[None]]
        for T in range(3):
            tv = Target(f, T)
            W = tv(prog[None], p)
            assert np.allclose(np.delete(W, T, 1), 1 - W[:, [T]]) and np.allclose(W[:, T], f(prog[None], p)[:, T])
            np.testing.assert_allclose(tv.banked(prog, p, keys[1:]), Target(f.v, T)(B, (p + 1) % 3), atol=1e-6)
            sol = solve_turn(prog, p, tv, vec=True)
            q = sol.vec[T]
            assert np.isclose(sol.value(np.zeros(13, np.int8)), q if p == T else 1 - q, atol=1e-12)

def test_target_consistency():
    # V_L = pi: the learner's target (p == T) and the frozen plan's forward pass both equal pi's own vec target at T;
    # a coalition mover (p != T) does at least as well at minimizing P(T wins) as pi's plan
    pi = net3(7).fused()
    for prog, p in zip(boards(2, 8), (0, 2)):
        own = solve_turn(prog, p, pi, vec=True)
        np.testing.assert_allclose(plan_vec(own, pi), own.vec, atol=1e-12)
        for T in range(3):
            frozen = target(solve_turn(prog, p, pi), False, pi, T)
            assert np.isclose(frozen, own.vec[T], atol=1e-12)
            learn = target(solve_turn(prog, p, Target(pi, T), vec=True), True, pi, T)
            assert np.isclose(learn, own.vec[T], atol=1e-12) if p == T else learn <= frozen + 1e-12

def test_learner_sit():
    f = net3().fused()
    br, P = LearnerAgent(f, 'br'), SolverAgent(f)
    for agents, T in (([P, br, P], 1), ([br, P, P], 0)):
        br.sit(agents)
        assert br.value_fn.T == T
    c1, c2 = LearnerAgent(f, 'coalition'), LearnerAgent(f, 'coalition')
    for agents, T in (([c1, P, c2], 1), ([c2, c1, P], 2)):
        for c in (c1, c2):
            c.sit(agents)
            assert c.value_fn.T == T

def test_fit_only_target_component():
    torch.manual_seed(0)
    v = net3(3)
    X = np.random.default_rng(0).random((64, v.net[0].in_features)).round()
    Y = np.stack([np.arange(64) % 3, np.full(64, 0.9)], 1)
    fit(v.net, X, Y, 60, 64, torch.optim.Adam(v.net.parameters(), 3e-2))
    with torch.no_grad():
        P = torch.softmax(v.net(torch.as_tensor(X, dtype=torch.float32)), 1).numpy()
    assert np.abs(P[np.arange(64), np.arange(64) % 3] - 0.9).max() < 0.05

@pytest.mark.slow
@pytest.mark.parametrize('mode', ['br', 'coalition'])
def test_tiny_run_and_resume(tmp_path, train, run_main, mode):
    sys.path.insert(0, os.path.join(ROOT, 'analysis'))
    import dash_br3
    NetV(net3(9).net).save(str(tmp_path / 'pi.pt'))
    run = lambda *extra: train('br3_train', '--mode', mode, '--run', 'test', '--pi', tmp_path / 'pi.pt', '--workers', '2', '--games', '3',
                               '--iters', '1', '--held_games', '2', '--n_resid', '4', '--resid_every', '1', '--gate_n', '6', '--threads', '1', *extra)
    d = tmp_path / 'runs' / 'br3' / 'test'
    r = run()
    assert r.returncode == 0, r.stderr[-2000:]
    r = run('--resume')
    assert r.returncode == 0 and (d / 'DONE').exists(), r.stderr[-2000:]
    recs = [json.loads(l) for l in open(d / 'metrics.jsonl')]
    assert {'config', 'update', 'iter', 'gate', 'baseline', 'resume'} <= {x['kind'] for x in recs}
    it = [x for x in recs if x['kind'] == 'iter']
    assert [x['iter'] for x in it] == [1, 2] and it[0]['residual'] >= 0 and 0 <= it[0]['v_mean'] <= 1
    g = [x for x in recs if x['kind'] == 'gate']
    assert [x['iter'] for x in g] == [1, 2] and len(g[0]['seat_gain']) == 3 and g[0]['lo'] <= g[0]['gain'] <= g[0]['hi']
    assert sum(x['kind'] == 'baseline' for x in recs) == 1
    run_main(dash_br3, 'test')
    assert 'base64' in open(d / 'dashboard.html').read()
