"""Combined 2x2 figure of Exp 1 learning curves."""
import re, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

LOG = '/data/chenhongrui/drmas-lora-ssr/logs/exp1_run1.log'  # the original run
OUT = '/data/chenhongrui/drmas-lora-ssr/exp1_plots'
os.makedirs(OUT, exist_ok=True)

val_rows = []
train_rows = []
with open(LOG) as f:
    for line in f:
        m = re.search(r'step:(\d+) - ', line)
        if not m: continue
        step = int(m.group(1))
        def grab(key, line=line):
            mm = re.search(rf' {re.escape(key)}:([-\w.]+?)(?: -|$)', line)
            if not mm: return None
            v = mm.group(1)
            if v == 'nan': return float('nan')
            try: return float(v)
            except: return None
        m500 = grab('val/math500_first50/test_score')
        a24 = grab('val/aime24/test_score')
        a25 = grab('val/aime25/test_score')
        if any(x is not None for x in (m500, a24, a25)):
            val_rows.append({'step': step, 'm500': m500, 'aime24': a24, 'aime25': a25})
        train_rows.append({
            'step': step,
            'reward': grab('critic/Qwen3-4B_SolverAgent_VerifierAgent/rewards/mean'),
            'pg_loss': grab('actor/Qwen3-4B_SolverAgent_VerifierAgent/pg_loss'),
            'grad_norm': grab('actor/Qwen3-4B_SolverAgent_VerifierAgent/grad_norm'),
        })

fig, ax = plt.subplots(2, 2, figsize=(14, 8))
fig.suptitle('Exp 1: DrMAS + LoRA (r=64) + Qwen3-4B on 4 GPUs — learning curves',
             fontsize=14, fontweight='bold')

def plot_val(axi, key, color, name, ylim=None):
    xs = [r['step'] for r in val_rows if r[key] is not None]
    ys = [r[key]    for r in val_rows if r[key] is not None]
    axi.plot(xs, ys, 'o-', color=color, linewidth=2, markersize=7)
    if ys:
        axi.axhline(y=ys[0], color='gray', linestyle='--', alpha=0.5, label=f'baseline = {ys[0]:.3f}')
        peak = max(ys); pstep = xs[ys.index(peak)]
        axi.axhline(y=peak, color='red', linestyle=':', alpha=0.5, label=f'peak = {peak:.3f} @ step {pstep}')
    axi.set_xlabel('Training step'); axi.set_ylabel('Test score')
    axi.set_title(name); axi.grid(True, alpha=0.3); axi.legend(loc='best', fontsize=8)
    if ylim: axi.set_ylim(*ylim)
    for x, y in zip(xs, ys):
        axi.annotate(f'{y:.2f}', (x, y), textcoords='offset points', xytext=(0, 6), ha='center', fontsize=7)

plot_val(ax[0, 0], 'm500', '#2E86AB', 'MATH-500 first-50', (0.65, 0.92))
plot_val(ax[0, 1], 'aime24', '#A23B72', 'AIME 2024', (0.03, 0.27))
plot_val(ax[1, 0], 'aime25', '#F18F01', 'AIME 2025', (0.03, 0.27))

# Bottom-right: training dynamics
axt = ax[1, 1]
xs_t = [r['step'] for r in train_rows]
ys_r = [r['reward'] for r in train_rows]
ys_p = [r['pg_loss'] if r['pg_loss'] is not None and not np.isnan(r['pg_loss']) else None for r in train_rows]
axt.plot(xs_t, ys_r, color='#2E86AB', alpha=0.75, label='reward/mean', linewidth=1.5)
axt.plot(xs_t, ys_p, color='red', alpha=0.6, label='pg_loss', linewidth=1.0)
nan_step = next((r['step'] for r in train_rows if r['pg_loss'] is not None and np.isnan(r['pg_loss'])), None)
if nan_step:
    axt.axvline(x=nan_step, color='red', linestyle='--', alpha=0.7, label=f'NaN divergence @ step {nan_step}')
axt.set_xlabel('Training step'); axt.set_ylabel('Value')
axt.set_title('Training dynamics (reward + pg_loss + NaN marker)')
axt.grid(True, alpha=0.3); axt.legend(loc='best', fontsize=8)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(f'{OUT}/exp1_combined.png', dpi=150, bbox_inches='tight')
plt.close()
print(f'saved {OUT}/exp1_combined.png ({os.path.getsize(f"{OUT}/exp1_combined.png")} bytes)')
