import numpy as np
from numba import njit
import fastrules as fr

# value_fn(progs int8[n, 2, 13], to_move) -> float64[n]: P(to_move wins) at the start of to_move's turn
# N > 2 players: value_fn(progs int8[n, N, 13], to_move) -> float64[n, N]: P(seat i wins)

class Solution:
    def __init__(self, prog, p, limit, keys, depth, index, best, stop, go, pbust, bust_val, child=None, order=None):
        self.prog, self.p, self.limit, self.keys, self.depth, self.index = prog, p, limit, keys, depth, index
        self.best, self.stop, self.go, self.pbust, self.bust_val = best, stop, go, pbust, bust_val
        self.child, self.order = child, order  # the turn graph's child lists; rows children-first (see _order)

    def row(self, tmp):
        k = fr.key(tmp)
        if k not in self.index:
            raise ValueError(f'situation {tmp.tolist()} is outside the solved turn (horizon {self.limit}); re-solve with tmp=')
        return self.index[k]

    def value(self, tmp):
        return self.best[self.row(tmp)]

    def should_go(self, tmp):
        i = self.row(tmp)
        return self.go[i] > self.stop[i]

@njit(cache=True)
def _stop_boards(prog, p, keys):
    n = len(keys)
    boards = np.empty((n, prog.shape[0], 13), np.int8)
    win = np.zeros(n, np.bool_)
    tmp = np.zeros(13, np.int8)
    for i in range(n):
        fr.decode_into(keys[i], tmp)
        boards[i] = fr.apply_stop(prog, p, tmp)
        win[i] = fr.stop_wins(prog, p, tmp)
    return boards, win

@njit(cache=True)
def _wins(prog, p, keys):
    win = np.zeros(len(keys), np.bool_)
    tmp = np.zeros(13, np.int8)
    for i in range(len(keys)):
        win[i] = fr.stop_wins(prog, p, fr.decode_into(keys[i], tmp))
    return win

def stop_values(prog, p, value_fn, keys, full=False):
    # stop[i] = P(p wins) after banking keys[i] (1 on a win, -inf for the empty tmp); bust_val = P(p wins) after a bust.
    # value_fns with a banked method (value_net.FusedNet) evaluate the banked boards from the keys directly.
    # full: also the value vectors by absolute seat, S [n, N] (one-hot p on a win, nan for the empty tmp) and after a bust
    N = len(prog)
    if hasattr(value_fn, 'banked') and getattr(value_fn, 'players', 2) == N:
        win = _wins(prog, p, keys)
        ask = ~win & (keys != 0)
        V = value_fn.banked(prog, p, keys[ask])
    else:
        boards, win = _stop_boards(prog, p, keys)
        ask = ~win & (keys != 0)
        V = value_fn(np.concatenate([boards[ask], prog[None]]), (p + 1) % N)
    if V.ndim == 2:
        v = V[:, p]
    elif N == 2:
        v = 1 - V
    else:
        raise ValueError(f'2-player value function (1-D output) used in a {N}-player game')
    stop = np.where(win, 1.0, -np.inf)
    stop[ask] = v[:-1]
    if not full:
        return stop, v[-1]
    if V.ndim == 1:
        V = np.stack([v, V] if p == 0 else [V, v], 1)
    S = np.full((len(keys), N), np.nan)
    S[win] = np.eye(N)[p]
    S[ask] = V[:-1]
    return stop, v[-1], S, V[-1]

@njit(cache=True)
def _order(prog, p, keys):
    # rows by decreasing total advance: children advance >= 1, so each comes before its parents (reversed: parents first)
    n = len(keys)
    adv = np.zeros(n, np.int64)
    t = np.zeros(13, np.int8)
    for i in range(n):
        fr.decode_into(keys[i], t)
        for c in range(2, 13):
            if t[c] > 0:
                adv[i] += t[c] - prog[p, c]
    rank = adv.max() - adv
    start = np.zeros(rank.max() + 2, np.int64)
    for i in range(n):
        start[rank[i] + 1] += 1
    start = np.cumsum(start)
    order = np.empty(n, np.int64)
    for i in range(n):
        order[start[rank[i]]] = i
        start[rank[i]] += 1
    return order

@njit(cache=True)
def _fill(prog, p, keys, depth, child, stop, bust_val, limit, order):
    # visiting rows children-first finalizes them before their parents
    n = len(keys)
    ptr, cmv, crow = child
    best, go, pbust = stop.copy(), np.full(n, np.nan), np.full(n, np.nan)
    sv, uv = np.empty(13), np.empty(len(fr.UPAIRS))
    for i in order:
        if depth[i] == limit or stop[i] >= 1.0:
            continue
        sv[:] = -1.0
        for e in range(ptr[i], ptr[i + 1]):
            if cmv[e] < 11:
                sv[cmv[e] + 2] = best[crow[e]]
        for u in range(len(uv)):
            uv[u] = max(sv[fr.UPAIRS[u, 0]], sv[fr.UPAIRS[u, 1]])
        for e in range(ptr[i], ptr[i + 1]):
            if cmv[e] >= 11:
                uv[cmv[e] - 11] = best[crow[e]]
        g = pb = 0.0
        for r in range(fr.N_ROLLS):
            v = -1.0
            for j in range(fr.ROLL_NPAIRS[r]):
                v = max(v, uv[fr.ROLL_UPAIR[r, j]])
            if v < 0:
                pb += fr.ROLL_PROB[r]
                v = bust_val
            g += fr.ROLL_PROB[r] * v
        go[i], pbust[i] = g, pb
        best[i] = max(stop[i], g)
    return best, go, pbust

@njit(cache=True)
def _start_vec(depth, child, stop, go, best, S, bust_vec, limit, order):
    # value vector of row 0 under the mover's policy of _fill (stop unless go > stop; per roll the first best pick):
    # pushes reach probability forward (parents first) and sums the stop vectors and the bust vector it ends on
    ptr, cmv, crow = child
    mass, vec = np.zeros(len(stop)), np.zeros(S.shape[1])
    mass[0] = 1.0
    srow, urow = np.empty(13, np.int64), np.empty(len(fr.UPAIRS), np.int64)
    sv, uv = np.empty(13), np.empty(len(fr.UPAIRS))
    pb = 0.0
    for i in order[::-1]:
        w = mass[i]
        if w == 0.0:
            continue
        if depth[i] == limit or stop[i] >= 1.0 or not go[i] > stop[i]:
            vec += w * S[i]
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
        for r in range(fr.N_ROLLS):
            v, k = -1.0, -1
            for j in range(fr.ROLL_NPAIRS[r]):
                u = fr.ROLL_UPAIR[r, j]
                if uv[u] > v:
                    v, k = uv[u], urow[u]
            if k < 0:
                pb += w * fr.ROLL_PROB[r]
            else:
                mass[k] += w * fr.ROLL_PROB[r]
    return vec + pb * bust_vec

_graphs = {}  # (p, from turn start) -> (graph key, graph) of p's last such solve; a turn after a bust reuses it

def turn_graph(prog, p, limit, k0):
    # fr.enumerate_turn(..., children=True) (read-only), which depends on the board only via p's row and the blocked columns
    gk = (prog[p].tobytes(), (prog.max(0) == fr.LEN).tobytes(), limit, k0)
    hit = _graphs.get((p, k0 == 0))
    if hit is None or hit[0] != gk:
        keys, depth, index, child = fr.enumerate_turn(prog, p, limit, k0, children=True)
        for a in (keys, depth, index.rows) + child:
            a.flags.writeable = False
        hit = _graphs[(p, k0 == 0)] = (gk, (keys, depth, index, child))
    return hit[1]

def solve_turn(prog, p, value_fn, depth=None, tmp=None, vec=False):
    # solves the rest of the turn from tmp (default: turn start); winning stops are not expanded. vec: also .vec [N],
    # P(seat i wins) by absolute seat from tmp under the mover's policy
    # depth k: min-roll-distance horizon, situations first reachable in k rolls must stop (a realizable policy, so a
    # lower bound, monotone in k; exact once k > max distance). From the empty tmp k is raised to 1 (it can't stop).
    k0 = 0 if tmp is None else fr.key(tmp)
    limit = -1 if depth is None else max(depth, int(k0 == 0))
    keys, dep, index, child = turn_graph(prog, p, limit, k0)
    stop, bust_val, *full = stop_values(prog, p, value_fn, keys, vec)
    order = _order(prog, p, keys)
    best, go, pbust = _fill(prog, p, keys, dep, child, stop, bust_val, limit, order)
    sol = Solution(prog, p, limit, keys, dep, index, best, stop, go, pbust, bust_val, child, order)
    if vec:
        sol.vec = _start_vec(dep, child, stop, go, best, *full, limit, order)
    return sol

def plan_vec(sol, value_fn):
    # value vector [N] at sol's turn start (sol solved from it) when the mover follows sol's plan, value_fn at the leaves
    _, _, S, bv = stop_values(sol.prog, sol.p, value_fn, sol.keys, True)
    return _start_vec(sol.depth, sol.child, sol.stop, sol.go, sol.best, S, bv, sol.limit, sol.order)

def best_move(sol, tmp, roll):
    # roll: 4 dice or a roll index; returns (move (a, b), new tmp) maximizing best, or None on a bust
    if sol.depth[sol.row(tmp)] == sol.limit:
        raise ValueError(f'situation {tmp.tolist()} is on the depth-{sol.limit} horizon (forced stop); re-solve with tmp=')
    r = roll if np.isscalar(roll) else fr.roll_index(roll)
    mv = np.empty((fr.MAX_PICKS, 2), np.int8)
    n = fr.roll_moves(fr.legal_moves(sol.prog, sol.p, tmp), r, mv)
    if n == 0:
        return None
    outs = [((int(a), int(b)), fr.apply_move(sol.prog, sol.p, tmp, a, b)) for a, b in mv[:n]]
    return max(outs, key=lambda o: sol.value(o[1]))
