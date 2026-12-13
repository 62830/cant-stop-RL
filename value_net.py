import os, copy
import numpy as np
import torch
from torch import nn
from numba import njit
import fastrules as fr
from fastrules import LEN

# features from m's POV, seats in turn order m, m + 1, ...: their thermometers (cells 1..LEN-1 per column, 72 each), then
# their claimed bits (11 each). 2 players: one logit, P(m wins); N > 2: N logits by seat offset, softmax
COL = np.concatenate([np.full(LEN[c] - 1, c) for c in range(2, 13)])
THR = np.concatenate([np.arange(1, LEN[c]) for c in range(2, 13)]).astype(np.int8)
PER_SEAT = len(COL) + 11
N_IN = 2 * PER_SEAT

def features(progs, m):
    progs = np.asarray(progs)
    n, N = progs.shape[:2]
    rel = progs[:, (m + np.arange(N)) % N]
    return np.concatenate([(rel[:, :, COL] >= THR).reshape(n, -1), (rel[:, :, 2:] == LEN[2:]).reshape(n, -1)], 1)

def make_net(hidden=(128, 64), players=2):
    dims, layers = (players * PER_SEAT,) + tuple(hidden), []
    for a, b in zip(dims, dims[1:]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers, nn.Linear(dims[-1], 1 if players == 2 else players))

class NetV:
    # value_fn adapter at the start of m's turn: P(m wins) [n] (2 players) or P(seat i wins) [n, N] by absolute seat;
    # torch threads are set only when unpickled/loaded (workers: 1 thread each), never as a side effect of construction
    def __init__(self, net, threads=1):
        self.net, self.threads = net.eval(), threads
        self.hidden = tuple(l.out_features for l in net if isinstance(l, nn.Linear))[:-1]
        self.players = net[0].in_features // PER_SEAT

    @torch.inference_mode()
    def logits(self, progs, m):
        # 2 players: [n]; N: [n, N] by seat offset from m
        z = self.net(torch.from_numpy(features(progs, m)).float())
        return z[:, 0] if self.players == 2 else z

    def __call__(self, progs, m):
        if self.players == 2:
            return torch.sigmoid(self.logits(progs, m)).double().numpy()
        return np.roll(torch.softmax(self.logits(progs, m), 1).double().numpy(), m, 1)

    def __getstate__(self):
        return {'hidden': self.hidden, 'sd': self.net.state_dict(), 'threads': self.threads, 'players': self.players}

    def __setstate__(self, d):
        net = make_net(d['hidden'], d.get('players', 2))
        net.load_state_dict(d['sd'])
        self.__init__(net, d['threads'])
        torch.set_num_threads(self.threads)

    def fused(self):
        # the FusedNet kernel covers two hidden layers; other nets use the generic value_fn path
        return FusedNet(self) if len(self.hidden) == 2 else self

    def save(self, path):
        torch.save(self.__getstate__(), path + '.tmp')
        os.replace(path + '.tmp', path)

    @classmethod
    def load(cls, path, threads=1):
        v = cls.__new__(cls)
        v.__setstate__(dict(torch.load(path), threads=threads))
        return v

class FusedNet:
    # a NetV (two hidden layers) snapshot with a numba kernel for turn_solver.stop_values. A banked board differs from the
    # turn start only in the mover's <= 3 tmp columns (thermometer cells + claim bit, and a claim resets the others'
    # columns), so h1 = W1 x(board) + b1 = h1(turn start) + per-(column, height) deltas; no feature matrix is built
    def __init__(self, v):
        self.v = copy.deepcopy(v)  # __call__ and the kernel share this snapshot
        self.players = N = v.players
        l1, l2, l3 = [l.weight.detach().double().numpy() for l in self.v.net if isinstance(l, nn.Linear)]
        b1, b2, b3 = [l.bias.detach().double().numpy() for l in self.v.net if isinstance(l, nn.Linear)]
        # cum[blk, c, h] = W1 columns of the features on when column c of the seat at offset blk is at height h
        cum = np.zeros((N, 13, 14, len(b1)))
        cells = np.cumsum(np.r_[0, LEN[2:12] - 1])
        for blk in range(N):
            for i, c in enumerate(range(2, 13)):
                for h in range(1, LEN[c] + 1):
                    on = [blk * len(COL) + cells[i] + t - 1 for t in range(1, min(h, LEN[c] - 1) + 1)]
                    on += [N * len(COL) + 11 * blk + i] if h == LEN[c] else []
                    cum[blk, c, h] = l1[:, on].sum(1)
        f32 = lambda a: np.ascontiguousarray(a, np.float32)
        self.w = (cum, b1, f32(l2.T), f32(b2), f32(l3), b3)

    def __call__(self, progs, m):
        return self.v(progs, m)

    def banked(self, prog, p, keys, logit=False):
        # self(boards banked by p with tmps keys from prog, then prog itself, (p + 1) % N): 2 players P(1 - p wins)
        # (logit: before the sigmoid); N > 2: [n + 1, N] by absolute seat
        z = _banked(prog, p, keys, *self.w)
        if self.players == 2:
            return z[:, 0] if logit else 1 / (1 + np.exp(-z[:, 0]))
        e = np.exp(z - z.max(1)[:, None])
        return np.roll(e / e.sum(1)[:, None], (p + 1) % self.players, 1)

    def __getstate__(self):
        return self.v.__getstate__()

    def __setstate__(self, d):
        v = NetV.__new__(NetV)
        v.__setstate__(d)
        self.__init__(v)

class Ensemble:
    # value_fn: sigmoid of the members' mean logit (members: FusedNets or checkpoint paths); banked via each member's kernel
    def __init__(self, members):
        self.m = [NetV.load(x).fused() if isinstance(x, str) else x for x in members]
        bad = [type(x).__name__ for x in self.m if not isinstance(x, FusedNet)]
        if bad:
            raise TypeError(f'Ensemble members must be FusedNets (NetV with 2 hidden layers); got {bad}')

    @torch.inference_mode()
    def __call__(self, progs, m):
        x = torch.from_numpy(features(progs, m)).float()
        return torch.sigmoid(torch.stack([f.v.net(x)[:, 0] for f in self.m]).mean(0)).double().numpy()

    def banked(self, prog, p, keys):
        return 1 / (1 + np.exp(-np.mean([x.banked(prog, p, keys, True) for x in self.m], 0)))

BLOCK = 32  # boards per layer-2 GEMM; 32 x 128 x 64 stays under OpenBLAS's multithreading threshold (single-threaded workers)

@njit(cache=True, fastmath=True)
def _flush(R, n, w2t, b2, w3, b3, out, at):
    # out[at:at + n] = output logits for the relu'd first-layer activations R[:n]
    Z = R[:n] @ w2t
    for b in range(n):
        out[at + b] = b3
        for j in range(len(b2)):
            a = Z[b, j] + b2[j]
            if a > 0:
                for k in range(len(b3)):
                    out[at + b, k] += a * w3[k, j]

@njit(cache=True)
def _banked(prog, p, keys, cum, b1, w2t, b2, w3, b3):
    # queried for m = p + 1, so p's columns are the last block (offset N - 1)
    N = prog.shape[0]
    m, last, n1, n = (p + 1) % N, N - 1, len(b1), len(keys)
    base = b1.copy()
    for c in range(2, 13):
        for blk in range(N):
            base += cum[blk, c, prog[(m + blk) % N, c]]
    delta = np.zeros((13, 14, n1), np.float32)
    for c in range(2, 13):
        for h in range(prog[p, c] + 1, LEN[c] + 1):
            d = cum[last, c, h] - cum[last, c, prog[p, c]]
            if h == LEN[c]:
                for blk in range(last):
                    d = d - cum[blk, c, prog[(m + blk) % N, c]]
            delta[c, h] = d.astype(np.float32)
    base32 = base.astype(np.float32)
    R, out = np.empty((BLOCK, n1), np.float32), np.empty((n + 1, len(b3)))
    tmp, cs = np.zeros(13, np.int8), np.zeros(3, np.int64)
    for i in range(n + 1):
        cs[:] = 0
        if i < n:
            fr.decode_into(keys[i], tmp)
            nc = 0
            for c in range(2, 13):
                if tmp[c] > 0:
                    cs[nc] = c
                    nc += 1
        d0, d1, d2 = delta[cs[0], tmp[cs[0]]], delta[cs[1], tmp[cs[1]]], delta[cs[2], tmp[cs[2]]]
        b = i % BLOCK
        for j in range(n1):
            R[b, j] = max(base32[j] + d0[j] + d1[j] + d2[j], 0)
        if b == BLOCK - 1 or i == n:
            _flush(R, b + 1, w2t, b2, w3, b3, out, i - b)
    return out
