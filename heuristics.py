import numpy as np
from fastrules import LEN

# V_h(board, m) = sigmoid(theta . f(board, m) + bias): P(m wins) at the start of m's turn, features from m's POV
FRAC = LEN[2:].astype(np.float64)
KINDS = ('top3', 'sum', 'claim_top3')

def _top3(f):
    return -np.partition(-f, 2, axis=-1)[..., :3].sum(-1)

def features(progs, m, kind):
    progs = np.asarray(progs)
    f = progs[:, :, 2:] / FRAC
    me, op = f[:, m], f[:, 1 - m]
    if kind == 'top3':
        return (_top3(me) - _top3(op))[:, None]
    if kind == 'sum':
        return (me.sum(1) - op.sum(1))[:, None]
    if kind == 'claim_top3':
        return np.stack([_top3(me) - _top3(op), (me == 1).sum(1) - (op == 1).sum(1)], 1).astype(np.float64)
    raise ValueError(kind)

def features_mixed(progs, ms, kind):
    # per-row to_move ms (int array)
    progs, ms = np.asarray(progs), np.asarray(ms)
    X = np.empty((len(ms), 2 if kind == 'claim_top3' else 1))
    for q in (0, 1):
        X[ms == q] = features(progs[ms == q], q, kind)
    return X

class VH:
    def __init__(self, kind='top3', theta=(4.0,), bias=0.0):
        self.kind, self.theta, self.bias = kind, np.asarray(theta, np.float64), float(bias)

    def _p(self, X):
        return 1 / (1 + np.exp(-(X @ self.theta + self.bias)))

    def __call__(self, progs, m):
        return self._p(features(progs, m, self.kind))

    def mixed(self, progs, ms):
        return self._p(features_mixed(progs, ms, self.kind))

    def __repr__(self):
        return f'VH({self.kind!r}, theta={self.theta.round(4).tolist()}, bias={self.bias:.4f})'

def fit(X, y, l2=1e-6, iters=50):
    # logistic regression with intercept by Newton/IRLS; returns (theta, bias)
    A = np.c_[X, np.ones(len(X))]
    w = np.zeros(A.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-A @ w))
        g = A.T @ (p - y) + l2 * w
        H = (A * (p * (1 - p))[:, None]).T @ A + l2 * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-10:
            break
    return w[:-1], w[-1]

def nll(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))

def log_loss(p, y):
    return float(np.mean(nll(p, y)))

# VH3: P(i wins | board, m to move) = softmax_i(theta . [top3_i, claims_i] + b[(i - m) % N]), b[0] = 0 (N = 2: VH claim_top3
# with bias = -b[1])
def design3(progs, ms):
    # [n, N, 2 + N - 1]: per-seat [top3, claims, one-hot turn offset k = 1..N-1]
    f = np.asarray(progs)[:, :, 2:] / FRAC
    k = (np.arange(f.shape[1]) - np.asarray(ms).reshape(-1, 1)) % f.shape[1]
    return np.concatenate([np.stack([_top3(f), (f == 1).sum(-1)], -1), k[..., None] == np.arange(1, f.shape[1])], -1).astype(np.float64)

def softmax(s):
    e = np.exp(s - s.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)

class VH3:
    def __init__(self, theta=(0.64, 0.66), bias=(0.0, 0.0)):
        self.theta, self.bias = np.asarray(theta, np.float64), np.asarray(bias, np.float64)

    def mixed(self, progs, ms):
        return softmax(design3(progs, ms) @ np.r_[self.theta, self.bias])

    def __call__(self, progs, m):
        return self.mixed(progs, np.full(len(progs), m))

    def __repr__(self):
        return f'VH3(theta={self.theta.round(4).tolist()}, bias={self.bias.round(4).tolist()})'

def fit3(Z, y, l2=1e-6, iters=50):
    # conditional logit by Newton: Z [n, N, K], y [n] winning seat; returns (theta, bias, Newton iterations)
    w = np.zeros(Z.shape[2])
    for it in range(1, iters + 1):
        P = softmax(Z @ w)
        zbar = np.einsum('ni,nik->nk', P, Z)
        g = (Z[np.arange(len(y)), y] - zbar).sum(0) - l2 * w
        H = np.einsum('ni,nij,nik->jk', P, Z, Z) - zbar.T @ zbar + l2 * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w += step
        if np.abs(step).max() < 1e-10:
            break
    return w[:2], w[2:], it

BEST_VH3 = VH3((0.6103751749482801, 0.4942142377197778), (-0.21134294965300116, -0.43059314559263095))  # baselines3 fit0
