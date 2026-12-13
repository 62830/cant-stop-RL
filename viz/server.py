import os, sys, time, random, argparse, threading
from itertools import product
import numpy as np
from numba import njit
from flask import Flask, request, jsonify, send_file, abort
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fastrules as fr
from fastrules import LEN
from value_net import NetV, Ensemble
from solver_agent import SolverAgent
from turn_solver import Solution, turn_graph, stop_values, _order, _fill
from heuristics import BEST_VH3

# stateless JSON API; a state is {prog: [N][13], p, tmp: [13], dice: [4] | null, wait_for_go, winner?} (N from the net)
# scalars are P(p wins) for the mover p; *_vec [N] = P(seat i wins) by absolute seat
app = Flask(__name__)
agent, agents, info, N, cache, lock = None, None, None, 2, None, threading.Lock()

def init(ckpts):
    # one checkpoint path, or several for an Ensemble (sigmoid of the members' mean logit). agents: 'pi' = solver on the
    # net, 'vh' = solver on the heuristic value (V_h for 2 players, VH3 for 3)
    global agent, agents, info, N, cache
    ckpts = [ckpts] if isinstance(ckpts, str) else list(ckpts)
    agent = SolverAgent(NetV.load(ckpts[0]).fused() if len(ckpts) == 1 else Ensemble(ckpts))
    N, cache = getattr(agent.value_fn, 'players', 2), None
    agents = dict(pi=agent)
    if N == 2:
        from td_train import BEST_VH
        agents['vh'] = SolverAgent(BEST_VH)
    elif N == 3:
        agents['vh'] = SolverAgent(BEST_VH3)
    info = dict(model='single' if len(ckpts) == 1 else 'ensemble', n=len(ckpts), ckpts=ckpts, players=N,
                agents=[dict(name=k, label=dict(pi=None, vh='Solver+V_h' if N == 2 else 'Solver+VH3')[k]) for k in agents])
    t = time.time()
    evaluate(np.zeros((N, 13), np.int8), 0, np.zeros(13, np.int8), [1, 2, 3, 4], False)  # warm numba + the solver
    print(f'warm-up solve {time.time() - t:.1f}s')

def vecs(progs, m):
    # value_fn as P(seat i wins) [n, N] at the start of m's turn
    V = agent.value_fn(progs, m)
    return V if V.ndim == 2 else np.stack([V, 1 - V] if m == 0 else [1 - V, V], 1)

@njit(cache=True)
def _row_vecs(depth, child, stop, go, best, S, bust_vec, limit, order):
    # turn_solver._start_vec for every row, children first: V [n, N] under the plan of _fill, G [n, N] its go branch
    ptr, cmv, crow = child
    V, G = S.copy(), np.full(S.shape, np.nan)
    srow, urow = np.empty(13, np.int64), np.empty(len(fr.UPAIRS), np.int64)
    sv, uv = np.empty(13), np.empty(len(fr.UPAIRS))
    for i in order:
        if depth[i] == limit or stop[i] >= 1.0:
            continue
        sv[:] = -1.0
        for e in range(ptr[i], ptr[i + 1]):
            if cmv[e] < 11:
                sv[cmv[e] + 2], srow[cmv[e] + 2] = best[crow[e]], crow[e]
        for u in range(len(uv)):
            a, b = fr.UPAIRS[u, 0], fr.UPAIRS[u, 1]
            uv[u], urow[u] = (sv[a], srow[a]) if sv[a] >= sv[b] else (sv[b], srow[b])
        for e in range(ptr[i], ptr[i + 1]):
            if cmv[e] >= 11:
                uv[cmv[e] - 11], urow[cmv[e] - 11] = best[crow[e]], crow[e]
        G[i] = 0.0
        for r in range(fr.N_ROLLS):
            v, k = -1.0, -1
            for j in range(fr.ROLL_NPAIRS[r]):
                u = fr.ROLL_UPAIR[r, j]
                if uv[u] > v:
                    v, k = uv[u], urow[u]
            for q in range(S.shape[1]):
                G[i, q] += fr.ROLL_PROB[r] * (bust_vec[q] if k < 0 else V[k, q])
        if go[i] > stop[i]:
            V[i] = G[i]
    return V, G

def solve(prog, p, tmp):
    # turn_solver.solve_turn from tmp (reused while tmp is expanded in the last solve) plus per-row value vectors
    global cache
    k, b = fr.key(tmp), (prog.tobytes(), p)
    s = cache
    if s is None or s.board != b or k not in s.index or np.isnan(s.go[s.index[k]]):
        keys, dep, index, child = turn_graph(prog, p, -1, k)
        stop, bv, S, bvec = stop_values(prog, p, agent.value_fn, keys, True)
        order = _order(prog, p, keys)
        best, go, pbust = _fill(prog, p, keys, dep, child, stop, bv, -1, order)
        s = cache = Solution(prog, p, -1, keys, dep, index, best, stop, go, pbust, bv, child, order)
        s.board, s.S, s.bust_vec = b, S, bvec
        s.V, s.G = _row_vecs(dep, child, stop, go, best, S, bvec, -1, order)
    return s

class Bad(Exception):
    pass

def ints(x):
    # nested JSON int lists -> int8 array (no bools, floats or out-of-range values)
    a = np.array(x)
    if a.dtype.kind != 'i' or (np.abs(a) > 100).any():
        raise Bad('expected small integers')
    return a.astype(np.int8)

def check_dice(d):
    if d is not None and not (isinstance(d, list) and len(d) == 4 and all(type(x) is int and 1 <= x <= 6 for x in d)):
        raise Bad('dice: 4 integers in 1..6 (or null)')
    return d

def parse(s):
    # JSON state -> (prog, p, tmp, dice, wait_for_go); Bad(reason) if impossible
    if not isinstance(s, dict):
        raise Bad('state must be an object')
    try:
        prog, tmp = ints(s['prog']), ints(s.get('tmp') or [0] * 13)
        p, dice, wfg = s['p'], check_dice(s.get('dice')), bool(s.get('wait_for_go'))
    except (KeyError, TypeError, ValueError) as e:
        raise Bad(f'malformed state: {e}')
    if prog.shape != (N, 13) or tmp.shape != (13,) or type(p) is not int or not 0 <= p < N:
        raise Bad(f'shape: prog [{N}][13], tmp [13], p in 0..{N - 1}')
    if prog[:, :2].any() or tmp[:2].any():
        raise Bad('columns 0 and 1 do not exist (must be 0)')
    if (prog < 0).any() or (prog > LEN).any():
        raise Bad('progress outside 0..LEN')
    for c in range(2, 13):
        q, nz = int(prog[:, c].argmax()), np.flatnonzero(prog[:, c])
        if prog[q, c] == LEN[c] and len(nz) > 1:
            raise Bad(f'column {c} is claimed by P{q} but P{next(x for x in nz if x != q)} has progress there')
    w, sc = s.get('winner'), [fr.score(prog, q) for q in range(N)]
    if w is None and max(sc) >= 3:
        raise Bad('a player already has 3 columns')
    if w is not None and (type(w) is not int or not 0 <= w < N or sc[w] < 3 or sum(x >= 3 for x in sc) > 1):
        raise Bad('winner must be the only player with 3 columns')
    if fr.n_markers(tmp) > 3:
        raise Bad('more than 3 temp markers')
    for c in range(2, 13):
        if tmp[c] and fr.blocked(prog, c):
            raise Bad(f'temp marker on blocked column {c}')
        if tmp[c] and not prog[p, c] < tmp[c] <= LEN[c]:
            raise Bad(f'temp marker on column {c} must be above P{p} progress and <= {LEN[c]}')
    if dice is not None and wfg:
        raise Bad('dice are rolled only after go')
    if wfg and not tmp.any():
        raise Bad('go/stop phase needs temp markers')
    if not wfg and dice is None and tmp.any():
        raise Bad('temp markers need dice to pick from, or the go/stop phase')
    return prog, p, tmp, dice, wfg

def state(prog, p, tmp=None, dice=None, wfg=False, **kw):
    return dict(prog=prog.tolist(), p=int(p), tmp=(np.zeros(13, int) if tmp is None else tmp).tolist(), dice=dice,
                wait_for_go=wfg, **kw)

num = lambda x: None if x is None or not np.isfinite(x) else float(x)
vl = lambda v: None if v is None or not np.isfinite(v).all() else [float(x) for x in v]

def picks(prog, p, tmp, dice):
    # [((a, b), new tmp)] in fastrules order
    mv = np.empty((fr.MAX_PICKS, 2), np.int8)
    n = fr.roll_moves(fr.legal_moves(prog, p, tmp), fr.roll_index(dice), mv)
    return [((int(a), int(b)), fr.apply_move(prog, p, tmp, a, b)) for a, b in mv[:n]]

def won_go(prog, p, tmp, bv):
    # (go, pbust) when banking tmp already wins: going on keeps the win unless the roll busts to bv
    pb = float(sum(fr.ROLL_PROB[r] for r in range(fr.N_ROLLS) if fr.bust(prog, p, tmp, r)))
    return 1 - pb * (1 - bv), pb

def evaluate(prog, p, tmp, dice, wfg):
    nv = vecs(prog[None], p)[0]
    out = dict(p=p, v_net=float(nv[p]), v_net_vec=vl(nv))
    win = lambda t: fr.stop_wins(prog, p, t)
    one = np.eye(N)[p]
    if win(tmp):
        sol, bvec = None, vecs(prog[None], (p + 1) % N)[0]
        go, pb = won_go(prog, p, tmp, bvec[p])
        out.update(v_solved=1.0, stop=1.0, go=go, pbust=pb, bust_val=float(bvec[p]), v_solved_vec=vl(one), stop_vec=vl(one),
                   go_vec=vl((1 - pb) * one + pb * bvec), bust_vec=vl(bvec))
    else:
        sol = solve(prog, p, tmp)
        i = sol.row(tmp)
        out.update(v_solved=num(sol.best[i]), stop=num(sol.stop[i]), go=num(sol.go[i]), pbust=num(sol.pbust[i]),
                   bust_val=num(sol.bust_val), v_solved_vec=vl(sol.V[i]), stop_vec=vl(sol.S[i]), go_vec=vl(sol.G[i]),
                   bust_vec=vl(sol.bust_vec))
    if wfg:
        out['decision'] = 'go' if out['go'] is not None and out['go'] > out['stop'] else 'stop'
    if dice is not None:
        ps = [dict(move=m, tmp=t.tolist(), value=1.0, vec=vl(one)) if sol is None or win(t) else
              dict(move=m, tmp=t.tolist(), value=float(sol.value(t)), vec=vl(sol.V[sol.row(t)]))
              for m, t in picks(prog, p, tmp, dice)]
        ps.sort(key=lambda d: -d['value'])  # stable: ties keep fastrules order
        out.update(picks=ps, bust=not ps, best=0 if ps else None)
        out['v_roll'], out['v_roll_vec'] = (ps[0]['value'], ps[0]['vec']) if ps else (out['bust_val'], out['bust_vec'])
    return out

def roll(dice=None):
    return list(dice) if dice else [random.randint(1, 6) for _ in range(4)]

def new_turn(prog, p, dice, events):
    # p's turn starts with a roll; a roll with no legal pick busts straight to the other player
    while True:
        dice = roll(dice)
        if picks(prog, p, np.zeros(13, np.int8), dice):
            return state(prog, p, dice=dice)
        events.append(dict(type='bust', p=p, dice=dice))
        p, dice = (p + 1) % N, None

def step(prog, p, tmp, dice, wfg, action, next_dice=None):
    events = []
    if wfg:
        if action == 'go':
            d = roll(next_dice)
            if picks(prog, p, tmp, d):
                return state(prog, p, tmp, d), events
            events.append(dict(type='bust', p=p, dice=d))
            return new_turn(prog, (p + 1) % N, None, events), events
        if action != 'stop':
            raise Bad('expected go or stop')
        new = fr.apply_stop(prog, p, tmp)
        if fr.score(new, p) >= 3:
            events.append(dict(type='win', p=p))
            return state(new, p, winner=p), events
        events.append(dict(type='banked', p=p, tmp=tmp.tolist()))
        return new_turn(new, (p + 1) % N, next_dice, events), events
    if dice is None:
        return new_turn(prog, p, next_dice, events), events
    ps = picks(prog, p, tmp, dice)
    if not ps:  # an edited bust roll: any action ends the turn
        events.append(dict(type='bust', p=p, dice=dice))
        return new_turn(prog, (p + 1) % N, next_dice, events), events
    m = action.get('pick') if isinstance(action, dict) else None
    if not (isinstance(m, list) and len(m) == 2 and all(type(x) is int for x in m)):
        raise Bad('expected {pick: [a, b]}')
    m = tuple(m)
    for mv, t in ps:
        if mv == m:
            return state(prog, p, t, wfg=True), events
    raise Bad(f'illegal pick {list(m)} for dice {dice}')

def best_action(ag, prog, p, tmp, dice, wfg):
    # ag's action: go/stop, or its first best pick (fastrules order on ties, like evaluate)
    ps = None if wfg else picks(prog, p, tmp, dice)
    if fr.stop_wins(prog, p, tmp):
        return 'stop' if wfg else dict(pick=list(ps[0][0]))
    sol = ag.solution(prog, p, tmp)
    if wfg:
        return 'go' if sol.should_go(tmp) else 'stop'
    return dict(pick=list(max(ps, key=lambda x: 1.0 if fr.stop_wins(prog, p, x[1]) else sol.value(x[1]))[0]))

def api(f):
    def h():
        try:
            with lock:
                return jsonify(f())
        except Bad as e:
            return jsonify(error=str(e)), 400
    h.__name__ = f.__name__
    return h

def live(s):
    st = parse(s)
    if s.get('winner') is not None:
        raise Bad('game is over')
    return st

@app.post('/eval')
@api
def eval_():
    return evaluate(*live(body_state()))

@app.post('/validate')
@api
def validate():
    parse(body_state())
    return dict(ok=True)

@app.post('/act')
@api
def act():
    st, name = live(body_state()), request.get_json(force=True).get('agent', 'pi')
    if name not in agents:
        raise Bad(f'agent: one of {list(agents)}')
    if st[3] is None and not st[4]:
        return dict(action='roll')
    if st[3] is not None and not picks(*st[:4]):
        return dict(action='null')  # bust
    return dict(action=best_action(agents[name], *st))

@app.post('/step')
@api
def step_():
    b = request.get_json(force=True)
    s, events = step(*live(body_state()), b.get('action'), check_dice(b.get('next_dice')))
    return dict(state=s, events=events)

def boundary(prog, p, cols):
    # stop/go/pbust for every tmp with markers on exactly cols, read from one turn-start solve; win cells (unexpanded
    # leaves there) get evaluate's won-stop values, whose bust odds depend only on which of the 3 columns are topped
    if not (isinstance(cols, list) and len(cols) == 3 and all(type(c) is int and 2 <= c <= 12 for c in cols)) \
            or len(set(cols)) < 3:
        raise Bad('cols: 3 distinct integers in 2..12')
    for c in cols:
        if fr.blocked(prog, c):
            raise Bad(f'column {c} is blocked')
    lo, hi = [int(prog[p, c]) + 1 for c in cols], [int(LEN[c]) for c in cols]  # lo <= hi: a full column is blocked
    sol = solve(prog, p, np.zeros(13, np.int8))
    hs = np.meshgrid(*[np.arange(l, h + 1) for l, h in zip(lo, hi)], indexing='ij')
    o, mul, slot = np.argsort(cols), 1, fr.SIT_OFF[tuple(sorted(cols))]  # fr.slot, vectorised
    for a in o:
        slot, mul = slot + mul * (hs[a] - 1), mul * int(LEN[cols[a]])
    rows = sol.index.rows[slot]
    g = {k: np.where(rows >= 0, getattr(sol, k)[rows], np.nan) for k in ('stop', 'go', 'pbust')}
    win = sum(h == x for h, x in zip(hs, hi)) + fr.score(prog, p) >= 3  # fr.stop_wins; may be unreachable (no row)
    g['stop'][win] = 1
    bv, t = vecs(prog[None], (p + 1) % N)[0, p], np.zeros(13, np.int8)
    for top in product((0, 1), repeat=3):
        m = win & np.logical_and.reduce([(hs[a] == hi[a]) == top[a] for a in range(3)])
        if m.any():
            t[cols] = [h if q else l for l, h, q in zip(lo, hi, top)]
            g['go'][m], g['pbust'][m] = won_go(prog, p, t, bv)
    nul = lambda x: np.where(np.isnan(x), None, x).tolist()
    return dict(cols=cols, lo=lo, hi=hi, win=win.tolist(), v_net=float(vecs(prog[None], p)[0, p]),
                **{k: nul(v) for k, v in g.items()})

@app.post('/boundary')
@api
def boundary_():
    prog, p = live(body_state())[:2]
    return boundary(prog, p, request.get_json(force=True).get('cols'))

def body_state():
    b = request.get_json(force=True)
    if not isinstance(b, dict):
        raise Bad('body must be an object')
    return b.get('state', b)

@app.get('/info')
def info_():
    return jsonify(info)

@app.get('/')
def index():
    return send_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'index.html'))

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', nargs='+', default=['runs/td30/it0082.pt'],
                    help='one net, or several for an ensemble (2 players); the player count comes from the net, e.g. runs/td3/it0240.pt')
    ap.add_argument('--port', type=int, default=5000)
    a = ap.parse_args()
    init(a.ckpt)
    app.run(port=a.port, threaded=True)
