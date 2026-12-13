import os, sys, json, time, argparse, html
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_metrics import SURF, INK, INK2, GRID, S, style, plain, smooth
from dash3 import png

# self-contained HTML dashboard of a br3_train run: runs/br3/<run>/dashboard.html

def figure(R, mode):
    by = lambda k: [r for r in R if r['kind'] == k]
    it, up, gate = by('iter'), by('update'), sorted(by('gate'), key=lambda r: r['iter'])
    fig, axs = plt.subplots(2, 3, figsize=(16, 8.5), facecolor=SURF)
    line = lambda ax, rr, k, c, **kw: ax.plot([r['iter'] for r in rr], [r[k] for r in rr], color=c, lw=2, **kw)

    ax = axs[0, 0]
    gl = 'exploitability: BR seat gain' if mode == 'br' else 'paranoid gap: pi loss vs coalition'
    style(ax, f'Gate: {gl} over pi self-play (95% CI)', 'snapshot iteration')
    ax.axhline(0, color=INK2, lw=1, ls='--')
    if gate:
        x = np.array([r['iter'] for r in gate])
        ax.errorbar(x, [r['gain'] for r in gate], [[r['gain'] - r['lo'] for r in gate], [r['hi'] - r['gain'] for r in gate]], color=S[0],
                    marker='D', ms=7, capsize=3, mec=SURF, mew=1.5, lw=2, elinewidth=2, label='seat-averaged (luck-adjusted)')
        for s, c in enumerate(S[1:4]):
            ax.plot(x + 0.15 * (s + 1), [r['seat_gain'][s][0] for r in gate], color=c, ls='', marker='o', ms=5, label=f'T in seat {s}')
        ax.legend(frameon=False, fontsize=8, labelcolor=INK2)

    ax = axs[0, 1]
    style(ax, 'Training loss (BCE to P(T wins) targets)', 'update step')
    if up:
        loss = np.concatenate([r['loss'] for r in up])
        ax.plot(loss, color=GRID, lw=1)
        ax.plot(*smooth(loss, 50), color=S[0], lw=2, label='50-step mean')
        ax.legend(frameon=False, fontsize=8, labelcolor=INK2)

    ax = axs[0, 2]
    style(ax, 'Residual |V_L - y| (held-out) and TD error (visited)', 'iteration')
    rr = [r for r in it if r.get('residual') is not None]
    if rr:
        line(ax, rr, 'residual', S[0], marker='o', ms=4, label='held-out residual')
    if it:
        line(ax, it, 'td_learner', S[1], label='visited, learner turns')
        line(ax, it, 'td_frozen', S[2], label='visited, frozen (pi) turns')
        ax.set_yscale('log')
        plain(ax)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK2)

    ax = axs[1, 0]
    style(ax, 'Spread of V_L(T) at visited turn starts', 'iteration')
    if it:
        line(ax, it, 'v_std', S[0], label='v_std')
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK2)

    ax = axs[1, 1]
    style(ax, 'Training games: T win rate (cumulative; dashed: mean V_L, y)', 'iteration')
    ax.axhline(1 / 3, color=INK2, lw=1, ls='--')
    if it:
        x = [r['iter'] for r in it]
        ax.plot(x, np.cumsum([r['t_wins'] for r in it]) / np.cumsum([r['games'] for r in it]), color=S[0], lw=2, label='T wins')
        ax.plot(x, [r['v_mean'] for r in it], color=S[1], lw=1, ls='--', label='mean V_L(T)')
        ax.plot(x, [r['y_mean'] for r in it], color=S[2], lw=1, ls='--', label='mean target y')
        ax.legend(frameon=False, fontsize=8, labelcolor=INK2)

    ax = axs[1, 2]
    style(ax, 'Training games/s', 'iteration')
    if it:
        line(ax, it, 'games_per_s', S[0])
        ax.set_ylim(bottom=0)

    fig.tight_layout()
    return png(fig)

def header(R):
    k = lambda kind: [r for r in R if r['kind'] == kind]
    it, gate, cfg, base = k('iter'), k('gate'), k('config'), k('baseline')
    last, res = (it[-1] if it else {}), [r for r in it if r.get('residual') is not None]
    f = lambda x, d=3: '-' if x is None else f'{x:.{d}f}'
    t = last.get('t')
    g = gate[-1] if gate else None
    tiles = [('mode', cfg[-1]['mode'] if cfg else '-'),
             ('iteration', last.get('iter', 0)),
             ('games', sum(r['games'] for r in it)),
             ('games/s', f(last.get('games_per_s'), 2)),
             ('elapsed', '-' if t is None else f'{t / 60:.1f} min'),
             ('loss', f(last.get('loss'), 4)),
             ('residual', f(res[-1]['residual'] if res else None)),
             ('v_std', f(last.get('v_std'))),
             ('gate gain', f"{g['gain'] * 100:+.2f} pts [{g['lo'] * 100:+.2f}, {g['hi'] * 100:+.2f}] @ it {g['iter']}, n={g['n']}" if g else '-'),
             ('gain by T seat', ' / '.join(f'{s[0] * 100:+.1f}' for s in g['seat_gain']) if g else '-'),
             ('pi self-play by seat', ' / '.join(f(x) for x in base[-1]['seat']) if base else '-')]
    return ''.join(f'<div class="tile"><div class="k">{html.escape(k)}</div><div class="v">{html.escape(str(v))}</div></div>' for k, v in tiles)

def render(run):
    d = os.path.join('runs', 'br3', run)
    R = [json.loads(l) for l in open(os.path.join(d, 'metrics.jsonl'))]
    mode = next((r['mode'] for r in R if r['kind'] == 'config'), 'br')
    state = 'done' if os.path.exists(os.path.join(d, 'DONE')) else 'running or stopped'
    page = f'''<!DOCTYPE html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="60">
<title>br3 {html.escape(run)}</title><style>
body {{ background: {SURF}; color: {INK}; font-family: system-ui, sans-serif; margin: 16px; }}
.row {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 12px 0; }}
.tile {{ border: 1px solid {GRID}; border-radius: 6px; padding: 8px 12px; min-width: 110px; }}
.k {{ color: {INK2}; font-size: 12px; }} .v {{ font-size: 18px; font-variant-numeric: tabular-nums; }}
img {{ max-width: 100%; }} .sub {{ color: {INK2}; font-size: 13px; }}
</style></head><body><h2>3-player {'best response' if mode == 'br' else 'coalition'}: runs/br3/{html.escape(run)}</h2>
<div class="sub">{state}; generated {time.strftime('%Y-%m-%d %H:%M:%S')}</div>
<div class="row">{header(R)}</div><img src="data:image/png;base64,{figure(R, mode)}"></body></html>'''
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
