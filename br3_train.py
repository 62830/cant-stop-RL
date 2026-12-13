import os, sys, json, time, random, shutil, argparse, subprocess
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
from collections import deque
from functools import partial
from multiprocessing import Pool
import numpy as np
import fastrules as fr
from game import State
from solver_agent import SolverAgent, LearnerAgent, Target
from turn_solver import solve_turn, plan_vec
from td_train import log, ckpt
from td3_train import rot
from eval3 import evaluate3_paired_detail

# 3-player exploitability (mode br) / paranoid gap (mode coalition) of pi = Solver on a td3 net. Each game has a target
# seat T (T = game index % 3); learner seats (br: T; coalition: the other two) play LearnerAgent on V_L (maximize / minimize
# V_L's P(T wins)), the others play pi. V_L is a 3p net warm-started from pi's; only the component at seat T is trained,
# by cross-entropy on y = P(T wins) at every turn start under the mover's plan, with V_L at the leaves
N = 3
ZERO = np.zeros(13, np.int8)
_nets = {}

def load(*srcs):
    # FusedNets of checkpoint paths, cached per worker (only the last requested set is kept)
    global _nets
    if any(s not in _nets for s in srcs):
        from value_net import NetV
        _nets = {s: _nets.get(s) or NetV.load(s).fused() for s in srcs}
    return [_nets[s] for s in srcs]

def is_learner(mode, seat, T):
    return (seat == T) == (mode == 'br')

def target(sol, learner, vl, T):
    # P(T wins) at sol's turn start: the learner's own vec solve, or the frozen plan pushed forward with V_L at the leaves
    return sol.vec[T] if learner else plan_vec(sol, Target(vl, T))[T]

def play(args):
    # one game -> (records (board, to_move, y, V_L(s)[T]), T, winner, solve seconds)
    pi_src, vl_src, mode, T, seed = args
    pi, vl = load(pi_src, vl_src)
    random.seed(seed)
    agents = [LearnerAgent(vl, mode, vec=True) if is_learner(mode, k, T) else SolverAgent(pi) for k in range(N)]
    for a in agents:
        if isinstance(a, LearnerAgent):
            a.sit(agents)
    s, rec, t = State(N), [], 0.0
    while not s.is_terminal():
        if not s.tmp_track and not s.wait_for_go and not s.end_turn:
            prog, p, _ = fr.from_state(s)
            t0 = time.time()
            y = target(agents[p].solution(prog, p, ZERO), is_learner(mode, p, T), vl, T)
            t += time.time() - t0
            rec.append((prog, p, y, vl(prog[None], p)[0, T]))
        s, _ = s.update(agents[s.cur_agent_idx].act(s))
    return rec, T, s.get_winner(), t

def residual_job(args):
    pi_src, vl_src, mode, progs, ps, Ts = args
    pi, vl = load(pi_src, vl_src)
    out = []
    for b, p, T in zip(progs, map(int, ps), map(int, Ts)):
        lr = is_learner(mode, p, T)
        out.append((target(solve_turn(b, p, Target(vl, T) if lr else pi, vec=lr), lr, vl, T), vl(b[None], p)[0, T]))
    return out

def fit(net, X, Y, steps, batch, opt):
    # binary cross-entropy of softmax component Y[:, 0] (seat offset of T from the mover) to Y[:, 1]
    import torch
    X, Y = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(Y, dtype=torch.float32)
    K, y = Y[:, 0].long(), Y[:, 1]
    net.train()
    losses = []
    for _ in range(steps):
        i = torch.randint(len(X), (batch,))
        ls = torch.log_softmax(net(X[i]), 1)
        on = torch.nn.functional.one_hot(K[i], N).bool()
        lp, lq = ls[on], torch.logsumexp(ls.masked_fill(on, -torch.inf), 1)
        loss = -(y[i] * lp + (1 - y[i]) * lq).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(round(loss.item(), 5))
    net.eval()
    return losses

def gate(a, out, mf):
    # BR: [L, pi, pi]; coalition: [pi, L, L]; entry 0 holds seat T. Luck-adjusted with ref = pi. gain = learner gain over pi
    # self-play (seat-averaged baseline is exactly 1/3); per seat paired by dice seed with the [pi, pi, pi] baseline
    from value_net import NetV
    t = time.time()
    pi = NetV.load(os.path.join(out, 'pi.pt')).fused()
    P, L = partial(SolverAgent, pi), partial(LearnerAgent, NetV.load(ckpt(os.path.join(out, 'ckpt'), a.gate_it)).fused(), a.mode)
    sign, seed = (1 if a.mode == 'br' else -1), 777
    bf = os.path.join(out, 'baseline.npz')
    if not os.path.exists(bf):
        b = evaluate3_paired_detail([P, P, P], a.gate_n // 3, a.workers, seed, pi)
        np.savez(bf, adj=(b['result'] - b['luck'])[:, 0])  # [seeds, seat]
        print(log(mf, kind='baseline', n=b['n'], seat=[x[0] for x in b['adj']], ci=[x[1] for x in b['adj']]), flush=True)
    base = np.load(bf)['adj']
    r = evaluate3_paired_detail([L, P, P] if a.mode == 'br' else [P, L, L], a.gate_n, a.workers, seed, pi)
    adj = (r['result'] - r['luck'])[..., 0]  # [seeds, orders]: entry 0's adjusted win
    n = min(len(adj), len(base))
    seat = []
    for s in range(N):
        d = sign * (adj[:n, [o.index(0) for o in r['perms']].index(s)] - base[:n, s])
        h = 1.96 * d.std(ddof=1) / np.sqrt(n)
        seat.append([float(d.mean()), float(d.mean() - h), float(d.mean() + h)])
    (p, (lo, hi)), (raw, (rlo, rhi)) = r['adj'][0], r['raw'][0]
    g = sorted(sign * (x - 1 / 3) for x in (p, lo, hi))
    print(log(mf, kind='gate', iter=a.gate_it, mode=a.mode, gain=g[1], lo=g[0], hi=g[2], p=p, p_lo=lo, p_hi=hi, raw=raw,
              raw_lo=rlo, raw_hi=rhi, seat_gain=seat, n=r['n'], var_ratio=r['var_ratio'][0][0], wall_s=round(time.time() - t, 1)), flush=True)

def latest(d):
    its = sorted(f for f in os.listdir(d) if f.startswith('it') and f.endswith('.pt')) if os.path.isdir(d) else []
    return os.path.join(d, its[-1]) if its else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=('br', 'coalition'), required=True)
    ap.add_argument('--pi', default='runs/td3/main/ckpt', help='pi checkpoint, or a ckpt dir (its latest itNNNN.pt); copied to pi.pt')
    ap.add_argument('--run', default=None, help='default: <mode>; runs/br3/<run>')
    ap.add_argument('--pilot', action='store_true', help='12 minutes, one 300-game gate at the end')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--minutes', type=float, default=120)
    ap.add_argument('--iters', type=int, default=10 ** 9)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--games', type=int, default=96)
    ap.add_argument('--buffer', type=int, default=20000)
    ap.add_argument('--replay', type=float, default=8)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--threads', type=int, default=4, help='learner torch threads')
    ap.add_argument('--held_games', type=int, default=24, help='pi self-play games for the held-out residual boards')
    ap.add_argument('--n_resid', type=int, default=200)
    ap.add_argument('--resid_every', type=int, default=2)
    ap.add_argument('--gate_every', type=int, default=40, help='gate every this many iterations (0: only at the end)')
    ap.add_argument('--gate_n', type=int, default=600)
    ap.add_argument('--gate_it', type=int, default=None, help='only gate this snapshot of --run, then exit')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    a.run = a.run or a.mode + ('_pilot' if a.pilot else '')
    if a.pilot:
        a.minutes, a.gate_every, a.gate_n = min(a.minutes, 12), 0, 300
    out = os.path.join('runs', 'br3', a.run)
    ckdir, mf, pif = os.path.join(out, 'ckpt'), os.path.join(out, 'metrics.jsonl'), os.path.join(out, 'pi.pt')
    if a.gate_it is not None:
        return gate(a, out, mf)
    prior = latest(ckdir)
    if os.path.exists(mf) and not a.resume:
        raise SystemExit(f'{out} already has a run; pass --resume to continue it or choose another --run')
    if a.resume and not prior:
        raise SystemExit(f'--resume: no checkpoints in {ckdir}')
    os.makedirs(ckdir, exist_ok=True)
    if os.path.exists(os.path.join(out, 'DONE')):
        os.remove(os.path.join(out, 'DONE'))
    if not a.resume:
        src = latest(a.pi) if os.path.isdir(a.pi) else a.pi
        if not src:
            raise SystemExit(f'--pi: no checkpoint at {a.pi}')
        shutil.copyfile(src, pif)
        a.pi = src
    pidf = os.path.join(out, 'train.pid')
    open(pidf, 'w').write(str(os.getpid()))
    pool = Pool(a.workers)  # before any torch work in this process (fork safety)
    import torch
    from value_net import NetV, features
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    run_gate = lambda it: subprocess.run([sys.executable, os.path.abspath(__file__), '--mode', a.mode, '--run', a.run, '--gate_it', str(it),
                                          '--gate_n', str(a.gate_n), '--workers', str(a.workers)], check=True)
    log(mf, kind='config', **vars(a), t=time.time())
    # held-out residual boards: turn starts of pi self-play games (br on V_L = pi is pi), T = index % 3
    held = [r for g in pool.map(play, [(pif, pif, 'br', i % N, a.seed * 10 ** 6 + i) for i in range(a.held_games)]) for r in g[0]]
    held = [held[i] for i in np.random.default_rng(a.seed).choice(len(held), min(a.n_resid, len(held)), replace=False)]
    H_progs, H_p, H_T = np.array([r[0] for r in held]), np.array([r[1] for r in held]), np.arange(len(held)) % N
    if a.resume:
        it = int(os.path.basename(prior)[2:6])
        net = NetV.load(prior, threads=a.threads).net
        last_t = max((json.loads(l).get('t', 0) for l in open(mf) if '"kind": "iter"' in l), default=0)
        log(mf, kind='resume', iter=it, t=last_t, note='fresh buffer and optimizer')
    else:
        net, it, last_t = NetV.load(pif, threads=a.threads).net, 0, 0
        NetV(net).save(ckpt(ckdir, 0))
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    buf = deque(maxlen=a.buffer)
    t_start, t_end = time.time() - last_t, time.time() + a.minutes * 60
    chunks = np.array_split(np.arange(len(H_p)), 2 * a.workers)
    for _ in range(a.iters):
        if time.time() >= t_end:
            break
        t0 = time.time()
        src = ckpt(ckdir, it)
        do_resid = it % a.resid_every == 0
        pjobs = pool.map_async(play, [(pif, src, a.mode, i % N, (a.seed + 1) * 10 ** 7 + it * 1000 + i) for i in range(a.games)], chunksize=1)
        rjobs = pool.map_async(residual_job, [(pif, src, a.mode, H_progs[c], H_p[c], H_T[c]) for c in chunks] if do_resid else [])
        res = pjobs.get()
        wall = time.time() - t0
        resid = np.array([r for part in rjobs.get() for r in part]).reshape(-1, 2)
        recs = [r + (T,) for g in res for r, T in zip(g[0], [g[1]] * len(g[0]))]
        buf.extend(recs)
        bp, bm, by, bT = (np.array([r[k] for r in buf]) for k in (0, 1, 2, 4))
        steps = max(1, int(a.replay * len(recs) / a.batch))
        losses = fit(net, features(rot(bp, bm), 0), np.stack([(bT - bm) % N, by], 1), steps, a.batch, opt)
        it += 1
        NetV(net).save(ckpt(ckdir, it))
        y, v = np.array([r[2] for r in recs]), np.array([r[3] for r in recs])
        lt = np.array([is_learner(a.mode, r[1], r[4]) for r in recs])
        lines = [json.dumps(dict(kind='update', iter=it - 1, loss=losses)),
                 json.dumps(dict(kind='iter', iter=it, t=round(time.time() - t_start, 1), loss=float(np.mean(losses)),
                                 residual=float(np.abs(resid[:, 1] - resid[:, 0]).mean()) if do_resid else None,
                                 resid_signed=float((resid[:, 1] - resid[:, 0]).mean()) if do_resid else None,
                                 v_mean=float(v.mean()), v_std=float(v.std()), y_mean=float(y.mean()),
                                 td_learner=float(np.abs(v - y)[lt].mean()), td_frozen=float(np.abs(v - y)[~lt].mean()),
                                 t_wins=int(sum(g[1] == g[2] for g in res)), games=len(res),
                                 games_per_s=a.games / wall, solve_s=sum(g[3] for g in res) / len(recs), turns_per_game=len(recs) / a.games,
                                 buffer=len(buf), pairs=len(recs), steps=steps, iter_s=round(time.time() - t0, 1)))]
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
