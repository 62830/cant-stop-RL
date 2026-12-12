import numpy as np
import fastrules as fr
from game import Action
from turn_solver import solve_turn
from baselines import V2

def tmp_of(track, progress):
    t = np.zeros(13, np.int8)
    t[track] = progress
    return t

class SolverAgent:
    # solves each turn once, re-solving from the current tmp when its row wasn't expanded (missing, horizon, win leaf);
    # depth k makes it a receding-horizon agent: picks are scored against horizon stop values, then it re-solves there.
    # v2_picks / v2_gostop delegate that decision to v2 (ablations); vec: solutions carry value vectors (solve_turn)
    def __init__(self, value_fn, depth=None, v2_picks=False, v2_gostop=False, vec=False):
        self.value_fn, self.depth, self.v2_picks, self.v2_gostop, self.vec = value_fn, depth, v2_picks, v2_gostop, vec
        self.v2 = V2()
        self.reset()

    def reset(self):
        self.sol, self.board, self.n_solves = None, None, 0

    def solution(self, prog, p, tmp):
        # a solution in which tmp is expandable (its go value is computed)
        board = (prog.tobytes(), p)
        k = fr.key(tmp)
        s = self.sol
        if s is None or board != self.board or k not in s.index or np.isnan(s.go[s.index[k]]):
            self.sol = solve_turn(prog, p, self.value_fn, self.depth, tmp if k else None, self.vec)
            self.board = board
            self.n_solves += 1
        return self.sol

    def act(self, state):
        legal = state.get_legal_actions()
        if len(legal) == 1:
            return legal[0]
        go = state.is_wait_for_go()
        if (self.v2_gostop if go else self.v2_picks):
            return self.v2.act(state)
        prog, p, tmp = fr.from_state(state)
        sol = self.solution(prog, p, tmp)
        if go:
            return Action('go') if sol.should_go(tmp) else Action('stop')
        if np.isnan(sol.go[sol.row(tmp)]):
            return legal[0]  # going on from a winning stop (delegated go): every pick still wins
        return max(legal, key=lambda a: sol.value(tmp_of(*state.unsafe_pick(a))))

class Target:
    # value_fn [n, N]: q = vf's P(T wins) at seat T, 1 - q elsewhere (not a distribution): a solver on it maximizes q when
    # T moves and minimizes it for any other mover, a win by the mover is 1 to both objectives
    def __init__(self, vf, T):
        self.vf, self.T, self.players = vf, T, getattr(vf, 'players', 3)
        if hasattr(vf, 'banked'):
            self.banked = lambda prog, p, keys: self.split(vf.banked(prog, p, keys))

    def split(self, V):
        q = V[:, self.T]
        W = np.repeat((1 - q)[:, None], self.players, 1)
        W[:, self.T] = q
        return W

    def __call__(self, progs, m):
        return self.split(self.vf(progs, m))

class LearnerAgent(SolverAgent):
    # solver on Target(vf, T); per game (sit) T = its own seat (mode 'br') or the one seat not played by a LearnerAgent
    # ('coalition'). eval3 calls sit(agents in seat order) after reset
    def __init__(self, vf, mode, vec=False):
        super().__init__(Target(vf, None), vec=vec)
        self.mode = mode

    def sit(self, agents):
        self.value_fn.T = agents.index(self) if self.mode == 'br' else \
            next(i for i, x in enumerate(agents) if not isinstance(x, LearnerAgent))
        self.reset()
