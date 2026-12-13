import os, sys, copy, json, time, random, argparse, subprocess
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
from collections import deque
from functools import partial
from multiprocessing import Pool
import numpy as np
import fastrules as fr
from game import State, Action
from heuristics import BEST_VH3
from solver_agent import SolverAgent
from turn_solver import solve_turn, _stop_boards
from td_train import log, bins, ckpt, _vfn
from eval3 import evaluate3_paired_detail

# 3-player TD self-play: V(board, m) = P(seat wins) for every seat, trained on the solver's exact expected vector at
# each turn start (solve_turn(vec=True): the mover maximizes its own component, the others follow its policy)
N = 3
ZERO = np.zeros(13, np.int8)
GATE = evaluate3_paired_detail  # luck-adjusted (ref Solver+BEST_VH3); (makes, n, workers, seed) -> {'adj', 'raw', ...}

def rot(progs, ms):
    # boards with the seats rotated so the mover is row 0
    progs, ms = np.asarray(progs), np.asarray(ms)
    return progs[np.arange(len(ms))[:, None], (ms[:, None] + np.arange(N)) % N]

def rel(P, ms):
    # absolute-seat vectors -> by seat offset from the mover
    return P[np.arange(len(ms))[:, None], (np.asarray(ms)[:, None] + np.arange(N)) % N]

def play(args):
    # one greedy self-play game; records (board, to_move, y = solver vector at the turn start, V(s), winner) per turn start.
    # eps: forced-stop warmup, stop instead of a chosen go w.p. eps (targets stay greedy)
    src, seed, eps = args
    v = _vfn(src)
    random.seed(seed)
    erng = np.random.default_rng((seed, 1))
    agent, s, rec, t = SolverAgent(v, vec=True), State(N), [], 0.0
    while not s.is_terminal():
        if not s.tmp_track and not s.wait_for_go and not s.end_turn:
            prog, p, _ = fr.from_state(s)
            t0 = time.time()
            sol = agent.solution(prog, p, ZERO)
            t += time.time() - t0
            rec.append((prog, p, sol.vec, v(prog[None], p)[0]))
        act = agent.act(s)
        if eps and s.wait_for_go and act.is_go() and erng.random() < eps:
            act = Action('stop')
        s, _ = s.update(act)
    return [r + (s.get_winner(),) for r in rec], t

def residual_job(args):
    src, progs, ps = args
    v = _vfn(src)
    return [(solve_turn(b, int(p), v, vec=True).vec, v(b[None], int(p))[0]) for b, p in zip(progs, ps)]

def stop_sample(args):
    # stop boards a turn from (prog, p) can bank, subsampled, for the next seat; plus prog itself for p
    prog, p, k, seed = args
    keys, _, _ = fr.enumerate_turn(prog, p)
    boards, win = _stop_boards(prog, p, keys)
    boards = boards[~win]
    sel = np.random.default_rng(seed).choice(len(boards), min(k, len(boards)), replace=False)
    return np.concatenate([boards[sel], prog[None]]), np.r_[np.full(len(sel), (p + 1) % N), p]

def fit(net, X, Y, steps, batch, opt):
    # cross-entropy to target distributions Y [n, N] (seat offsets); returns the per-step losses
    import torch
    X, Y = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(Y, dtype=torch.float32)
    net.train()
    losses = []
    for _ in range(steps):
        i = torch.randint(len(X), (batch,))
        loss = -(Y[i] * torch.log_softmax(net(X[i]), 1)).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(round(loss.item(), 5))
    net.eval()
    return losses

def gate(a, mf):
    # [Solver+net, Solver+VH3, Solver+VH3]; runs in its own process (forked after no torch work)
    from value_net import NetV
    t = time.time()
    me = partial(SolverAgent, NetV.load(ckpt(os.path.join('runs', 'td3', a.run, 'ckpt'), a.gate_it)).fused())
    vh = partial(SolverAgent, BEST_VH3)
    r = GATE([me, vh, vh], a.gate_n, a.workers, 777)
    (p, (lo, hi)), (raw, (rlo, rhi)) = r['adj'][0], r['raw'][0]
    print(log(mf, kind='gate', iter=a.gate_it, opp='Solver+VH3', eval=GATE.__name__, p=p, lo=lo, hi=hi, raw=raw, raw_lo=rlo, raw_hi=rhi,
              n=r['n'], var_ratio=r['var_ratio'][0][0], wall_s=round(time.time() - t, 1)), flush=True)

def heldout(pool, a, n_games):
    # held-out residual boards: turn starts of the first third of the Solver+VH3 warm-up games (deterministic in seed);
    # the remaining games' turn starts are returned for the warm start
    games = pool.map(play, [(BEST_VH3, a.seed * 10 ** 6 + i, 0) for i in range(n_games)], chunksize=1)
    held = [r for g in games[:a.warm_games // 3] for r in g[0]]
    held = [held[i] for i in np.random.default_rng(a.seed).choice(len(held), min(a.n_resid, len(held)), replace=False)]
    return np.array([r[0] for r in held]), np.array([r[1] for r in held]), [r for g in games[a.warm_games // 3:] for r in g[0]]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='main')
    ap.add_argument('--pilot', action='store_true', help='12 minutes, 48 warm games, one 300-game gate at the end')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--minutes', type=float, default=180)
    ap.add_argument('--iters', type=int, default=10 ** 9)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--games', type=int, default=96)
    ap.add_argument('--hidden', default='128,64')
    ap.add_argument('--buffer', type=int, default=20000)
    ap.add_argument('--replay', type=float, default=8)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--stop_eps', type=float, default=0.1, help='forced-stop warmup: P(stop | solver goes), linear to 0 at --stop_eps_iters')
    ap.add_argument('--stop_eps_iters', type=int, default=15)
    ap.add_argument('--threads', type=int, default=4, help='learner torch threads')
    ap.add_argument('--warm_games', type=int, default=96)
    ap.add_argument('--n_resid', type=int, default=200)
    ap.add_argument('--resid_every', type=int, default=2)
    ap.add_argument('--calib_every', type=int, default=5)
    ap.add_argument('--gate_every', type=int, default=20, help='gate every this many iterations (0: only at the end)')
    ap.add_argument('--gate_n', type=int, default=600)
    ap.add_argument('--gate_it', type=int, default=None, help='only gate this snapshot of --run, then exit')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no_warm', action='store_true', help='skip the VH3 distillation: snapshot 0 is the random (seeded) net')
    a = ap.parse_args()
    if a.pilot:
        a.minutes, a.warm_games, a.gate_every, a.gate_n = min(a.minutes, 12), 48, 0, 300
        a.run = 'pilot' if a.run == 'main' else a.run
    out = os.path.join('runs', 'td3', a.run)
    ckdir, mf = os.path.join(out, 'ckpt'), os.path.join(out, 'metrics.jsonl')
    if a.gate_it is not None:
        return gate(a, mf)
    prior = sorted(f for f in os.listdir(ckdir) if f.startswith('it') and f.endswith('.pt')) if os.path.isdir(ckdir) else []
    if os.path.exists(mf) and not a.resume:
        raise SystemExit(f'{out} already has a run; pass --resume to continue it or choose another --run')
    if a.resume and not prior:
        raise SystemExit(f'--resume: no checkpoints in {ckdir}')
    os.makedirs(ckdir, exist_ok=True)
    if os.path.exists(os.path.join(out, 'DONE')):
        os.remove(os.path.join(out, 'DONE'))
    pidf = os.path.join(out, 'train.pid')
    open(pidf, 'w').write(str(os.getpid()))
    pool = Pool(a.workers)  # before any torch work in this process (fork safety)
    import torch
    from value_net import NetV, make_net, features
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    X = lambda progs, ms: features(rot(progs, ms), 0)
    run_gate = lambda it: subprocess.run([sys.executable, os.path.abspath(__file__), '--run', a.run, '--gate_it', str(it),
                                          '--gate_n', str(a.gate_n), '--workers', str(a.workers)], check=True)
    log(mf, kind='config', **vars(a), t=time.time())
    t0 = time.time()
    H_progs, H_p, starts = heldout(pool, a, a.warm_games // 3 if a.resume or a.no_warm else a.warm_games)
    if a.resume:
        it = int(prior[-1][2:6])
        net = NetV.load(ckpt(ckdir, it), threads=a.threads).net
        warm = NetV.load(ckpt(ckdir, 0), threads=a.threads)
        last_t = max((json.loads(l).get('t', 0) for l in open(mf) if '"kind": "iter"' in l), default=0)
        log(mf, kind='resume', iter=it, t=last_t, note='fresh buffer and optimizer')
    else:
        net = make_net(tuple(int(h) for h in a.hidden.split(',')), N)
        info = dict(init='random')
        if not a.no_warm:
            # warm start: distill VH3 on stop boards (for the next seat) + turn starts of the Solver+VH3 games
            parts = pool.map(stop_sample, [(r[0], r[1], 150, i) for i, r in enumerate(starts)])
            wb, wm = np.concatenate([q[0] for q in parts]), np.concatenate([q[1] for q in parts])
            wy = rel(BEST_VH3.mixed(wb, wm), wm)
            opt = torch.optim.Adam(net.parameters())
            WX = X(wb, wm)
            for lr, steps in ((3e-3, 3000), (1e-3, 2000), (3e-4, 2000)):
                for g in opt.param_groups:
                    g['lr'] = lr
                fit(net, WX, wy, steps, 1024, opt)
            info = dict(init='vh3_fit', n_boards=len(wb), n_starts=len(starts),
                        mae_stop=float(np.abs(NetV(net)(rot(wb, wm), 0) - wy).mean()))
        warm = NetV(copy.deepcopy(net))
        hp = rel(np.concatenate([warm(H_progs[H_p == q], q) for q in range(N)]), np.concatenate([H_p[H_p == q] for q in range(N)]))
        hv = rel(np.concatenate([BEST_VH3(H_progs[H_p == q], q) for q in range(N)]), np.concatenate([H_p[H_p == q] for q in range(N)]))
        print(log(mf, kind='warm', **info, mae_held=float(np.abs(hp - hv).mean()), seconds=round(time.time() - t0, 1)), flush=True)
        it, last_t = 0, 0
        warm.save(ckpt(ckdir, 0))

    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    buf = deque(maxlen=a.buffer)
    calib, eps_ended = [], False
    t_start = time.time() - last_t
    t_end = time.time() + a.minutes * 60
    chunks = np.array_split(np.arange(len(H_p)), 2 * a.workers)
    for _ in range(a.iters):
        if time.time() >= t_end:
            break
        t0 = time.time()
        src = ckpt(ckdir, it)
        do_resid = it % a.resid_every == 0
        eps = a.stop_eps * max(0.0, 1 - it / a.stop_eps_iters) if a.stop_eps and a.stop_eps_iters else 0.0
        if a.stop_eps and not eps and not eps_ended:
            eps_ended = log(mf, kind='stop_eps_end', iter=it)
        pjobs = pool.map_async(play, [(src, (a.seed + 1) * 10 ** 7 + it * 1000 + i, eps) for i in range(a.games)], chunksize=1)
        rjobs = pool.map_async(residual_job, [(src, H_progs[c], H_p[c]) for c in chunks] if do_resid else [])
        res = pjobs.get()
        wall = time.time() - t0
        resid = [r for part in rjobs.get() for r in part]
        recs = [r for g in res for r in g[0]]
        buf.extend(recs)
        calib += recs
        bp, bm, by = np.array([r[0] for r in buf]), np.array([r[1] for r in buf]), np.array([r[2] for r in buf])
        steps = max(1, int(a.replay * len(recs) / a.batch))
        losses = fit(net, X(bp, bm), rel(by, bm), steps, a.batch, opt)
        it += 1
        NetV(net).save(ckpt(ckdir, it))
        ms = np.array([r[1] for r in recs])
        vp, yp = rel(np.array([r[3] for r in recs]), ms), rel(np.array([r[2] for r in recs]), ms)
        if do_resid:
            ry, rv = rel(np.array([r[0] for r in resid]), H_p), rel(np.array([r[1] for r in resid]), H_p)
        winners = [g[0][0][4] for g in res]
        lines = [json.dumps(dict(kind='update', iter=it - 1, loss=losses)),
                 json.dumps(dict(kind='iter', iter=it, t=round(time.time() - t_start, 1), loss=float(np.mean(losses)),
                                 residual=float(np.abs(rv[:, 0] - ry[:, 0]).mean()) if do_resid else None,
                                 resid_tv=float(np.abs(rv - ry).sum(1).mean() / 2) if do_resid else None,
                                 resid_signed=float((rv[:, 0] - ry[:, 0]).mean()) if do_resid else None,
                                 v_mean=vp.mean(0).tolist(), v_std=float(vp[:, 0].std()), y_mean=yp.mean(0).tolist(),
                                 seat_wins=np.bincount(winners, minlength=N).tolist(),
                                 games_per_s=a.games / wall, solve_s=sum(g[1] for g in res) / len(recs), turns_per_game=len(recs) / a.games,
                                 stop_eps=eps, buffer=len(buf), pairs=len(recs), steps=steps, iter_s=round(time.time() - t0, 1)))]
        if it % a.calib_every == 0:
            cm = np.array([r[1] for r in calib])
            cv = rel(np.array([r[3] for r in calib]), cm)
            cw = warm(rot([r[0] for r in calib], cm), 0)
            co = (np.array([r[4] for r in calib]) - cm) % N == np.arange(N)[:, None]  # [offset, n] won
            nb, wb_ = zip(*[(bins(cv[:, k], co[k]), bins(cw[:, k], co[k])) for k in range(N)])
            lines.append(json.dumps(dict(kind='calib', iter=it, n=len(cm), net=[b[0] for b in nb], ece_net=[b[1] for b in nb],
                                         warm=[b[0] for b in wb_], ece_warm=[b[1] for b in wb_])))
            calib = []
        with open(mf, 'a') as f:
            f.write('\n'.join(lines) + '\n')
        print(lines[1][:400], flush=True)
        if a.gate_every and it % a.gate_every == 0:
            run_gate(it)
    pool.close()
    pool.join()
    if not (a.gate_every and it % a.gate_every == 0):
        run_gate(it)
    open(os.path.join(out, 'DONE'), 'w').close()
    os.remove(pidf)

if __name__ == '__main__':
    main()
