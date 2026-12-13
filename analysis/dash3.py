import os, sys, io, json, time, base64, argparse, html
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_metrics import SURF, INK, INK2, GRID, S, style, plain, smooth

# self-contained HTML dashboard of a td3_train run: runs/td3/<run>/dashboard.html (figures inline as base64 PNG)
SEATS = ('mover', 'next', 'last')

def png(fig):
    b = io.BytesIO()
    fig.savefig(b, format='png', dpi=100, facecolor=SURF)
    plt.close(fig)
    return base64.b64encode(b.getvalue()).decode()

def figure(R):
    by = lambda k: [r for r in R if r['kind'] == k]
    it, up, cal, gate = by('iter'), by('update'), by('calib'), by('gate')
    fig, axs = plt.subplots(3, 3, figsize=(16, 12.5), facecolor=SURF)
    line = lambda ax, rr, k, c, **kw: ax.plot([r['iter'] for r in rr], [r[k] for r in rr], color=c, lw=2, **kw)

    ax = axs[0, 0]
    style(ax, 'Training loss (cross-entropy to solver target vectors)', 'update step')
    if up:
        loss = np.concatenate([r['loss'] for r in up])
        ax.plot(loss, color=GRID, lw=1)
        ax.plot(*smooth(loss, 50), color=S[0], lw=2, label='50-step mean')
        ax.legend(frameon=False, fontsize=8, labelcolor=INK2)

    ax = axs[0, 1]
    style(ax, 'Residual on held-out turn starts', 'iteration')
    rr = [r for r in it if r.get('residual') is not None]
    if rr:
        line(ax, rr, 'residual', S[0], marker='o', ms=4, label='|V - y| mover component')
        line(ax, rr, 'resid_tv', S[1], marker='o', ms=4, label='total variation |V - y|_1 / 2')
        ax.set_yscale('log')
        plain(ax)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK2)

    ax = axs[0, 2]
    style(ax, 'Gate: Solver+net win rate in [net, Solver+VH3 x2] (95% CI)', 'snapshot iteration')
    ax.axhline(1 / 3, color=INK2, lw=1, ls='--')
    ax.annotate('fair share 1/3', (0, 1 / 3), xycoords=('axes fraction', 'data'), xytext=(4, 4), textcoords='offset points', color=INK2, fontsize=8)
    if gate:
        g = sorted(gate, key=lambda r: r['iter'])
        x = [r['iter'] for r in g]
        for rr, name, c, dx in ((g, None, S[1], 0), ([r for r in g if 'raw' in r], 'raw', S[0], 0.3)):
            if rr:
                ks = ('p', 'lo', 'hi') if name is None else ('raw', 'raw_lo', 'raw_hi')
                ax.errorbar([r['iter'] + dx for r in rr], [r[ks[0]] for r in rr], [[r[ks[0]] - r[ks[1]] for r in rr], [r[ks[2]] - r[ks[0]] for r in rr]],
                            color=c, marker='D', ms=7, capsize=3, mec=SURF, mew=1.5, lw=2 if name is None else 0, elinewidth=2,
                            label='raw (same games)' if name else 'luck-adjusted (evaluate3_paired)' if 'raw' in rr[0] else 'raw (evaluate3)')
        ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc='lower right')
    ax.set_ylim(0.15, 0.6)

    ax = axs[1, 0]
    style(ax, 'Spread of V (mover) at visited turn starts', 'iteration')
    if it:
        line(ax, it, 'v_std', S[0], label='v_std')
        eps = [r for r in it if r.get('stop_eps')]
        if eps:
            ax.axvspan(eps[0]['iter'], eps[-1]['iter'], color=GRID, alpha=0.6, lw=0, label='forced-stop warmup')
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK2)

    ax = axs[1, 1]
    style(ax, 'ECE vs self-play outcomes, by seat offset (dashed: warm start)', 'iteration')
    if cal:
        for k, c in enumerate(S[:3]):
            x = [r['iter'] for r in cal]
            ax.plot(x, [r['ece_net'][k] for r in cal], color=c, lw=2, marker='o', ms=4, label=SEATS[k])
            ax.plot(x, [r['ece_warm'][k] for r in cal], color=c, lw=1, ls='--')
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK2)

    ax = axs[1, 2]
    style(ax, 'Reliability, latest calibration window', 'predicted P(seat wins)')
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls='--')
    if cal:
        for k, c in enumerate(S[:3]):
            b = np.array(cal[-1]['net'][k])
            ax.plot(b[:, 1], b[:, 2], color=c, lw=2, marker='o', ms=5, label=f"{SEATS[k]} (ECE {cal[-1]['ece_net'][k]:.3f})")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc='upper left')
    ax.set_ylabel('observed win rate', color=INK2, fontsize=9)

    ax = axs[2, 0]
    style(ax, 'Self-play win share by seat (cumulative)', 'iteration')
    ax.axhline(1 / 3, color=INK2, lw=1, ls='--')
    if it:
        w = np.cumsum([r['seat_wins'] for r in it], 0)
        for k, c in enumerate(S[:3]):
            ax.plot([r['iter'] for r in it], w[:, k] / w.sum(1), color=c, lw=2, label=f'seat {k}' + (' (starts)' if k == 0 else ''))
        ax.legend(frameon=False, fontsize=8, labelcolor=INK2)

    ax = axs[2, 1]
    style(ax, 'Mean V at visited turn starts by seat offset (dashed: target y)', 'iteration')
    if it:
        for k, c in enumerate(S[:3]):
            ax.plot([r['iter'] for r in it], [r['v_mean'][k] for r in it], color=c, lw=2, label=SEATS[k])
            ax.plot([r['iter'] for r in it], [r['y_mean'][k] for r in it], color=c, lw=1, ls='--')
        ax.legend(frameon=False, fontsize=8, labelcolor=INK2)

    ax = axs[2, 2]
    style(ax, 'Self-play games/s', 'iteration')
    if it:
        line(ax, it, 'games_per_s', S[0])
        ax.set_ylim(bottom=0)

    fig.tight_layout()
    return png(fig)

def header(R):
    it = [r for r in R if r['kind'] == 'iter']
    cal = [r for r in R if r['kind'] == 'calib']
    gate = [r for r in R if r['kind'] == 'gate']
    cfg = [r for r in R if r['kind'] == 'config']
    last = it[-1] if it else {}
    res = [r for r in it if r.get('residual') is not None]
    f = lambda x, d=3: '-' if x is None else f'{x:.{d}f}'
    t = last.get('t')
    tiles = [('iteration', last.get('iter', 0)),
             ('games', len(it) * cfg[-1]['games'] if cfg else '-'),
             ('games/s', f(last.get('games_per_s'), 2)),
             ('elapsed', '-' if t is None else f'{t / 60:.1f} min'),
             ('loss', f(last.get('loss'), 4)),
             ('residual', f(res[-1]['residual'] if res else None)),
             ('ECE (mover/next/last)', ' / '.join(f(x) for x in cal[-1]['ece_net']) if cal else '-'),
             ('v_std', f(last.get('v_std'))),
             ('gate vs Solver+VH3', ('adj ' if 'raw' in gate[-1] else 'raw ') + f"{gate[-1]['p']:.3f} [{gate[-1]['lo']:.3f}, {gate[-1]['hi']:.3f}] @ it {gate[-1]['iter']}, n={gate[-1]['n']} (fair 0.333)" if gate else '-')]
    return ''.join(f'<div class="tile"><div class="k">{html.escape(k)}</div><div class="v">{html.escape(str(v))}</div></div>' for k, v in tiles)

def render(run):
    d = os.path.join('runs', 'td3', run)
    R = [json.loads(l) for l in open(os.path.join(d, 'metrics.jsonl'))]
    state = 'done' if os.path.exists(os.path.join(d, 'DONE')) else 'running or stopped'
    page = f'''<!DOCTYPE html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="60">
<title>td3 {html.escape(run)}</title><style>
body {{ background: {SURF}; color: {INK}; font-family: system-ui, sans-serif; margin: 16px; }}
.row {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 12px 0; }}
.tile {{ border: 1px solid {GRID}; border-radius: 6px; padding: 8px 12px; min-width: 110px; }}
.k {{ color: {INK2}; font-size: 12px; }} .v {{ font-size: 18px; font-variant-numeric: tabular-nums; }}
img {{ max-width: 100%; }} .sub {{ color: {INK2}; font-size: 13px; }}
</style></head><body><h2>3-player TD: runs/td3/{html.escape(run)}</h2>
<div class="sub">{state}; generated {time.strftime('%Y-%m-%d %H:%M:%S')}</div>
<div class="row">{header(R)}</div><img src="data:image/png;base64,{figure(R)}"></body></html>'''
    out = os.path.join(d, 'dashboard.html')
    open(out + '.tmp', 'w').write(page)
    os.replace(out + '.tmp', out)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--watch', type=float, default=None, help='regenerate every this many seconds')
    a = ap.parse_args()
    while True:
        print(render(a.run), flush=True)
        if a.watch is None:
            return
        time.sleep(a.watch)

if __name__ == '__main__':
    main()
