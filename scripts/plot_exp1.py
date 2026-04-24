"""Plot Exp 1 learning curves — MATH-500, AIME24, AIME25 — from verl training log."""
import re, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LOG = '/data/chenhongrui/drmas-lora-ssr/logs/exp1.log'
OUT = '/data/chenhongrui/drmas-lora-ssr/exp1_plots'
os.makedirs(OUT, exist_ok=True)

# Parse step-level metrics from "step:N - k:v - k:v - ..."
val_rows = []  # list of {step, m500, aime24, aime25}
train_rows = []  # list of {step, reward, pg_loss, grad_norm, entropy}

with open(LOG) as f:
    for line in f:
        # Look for step:N followed by metrics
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

        # val
        m500 = grab('val/math500_first50/test_score')
        a24 = grab('val/aime24/test_score')
        a25 = grab('val/aime25/test_score')
        if any(x is not None for x in (m500, a24, a25)):
            val_rows.append({'step': step, 'm500': m500, 'aime24': a24, 'aime25': a25})

        reward = grab('critic/Qwen3-4B_SolverAgent_VerifierAgent/rewards/mean')
        pg_loss = grab('actor/Qwen3-4B_SolverAgent_VerifierAgent/pg_loss')
        grad_norm = grab('actor/Qwen3-4B_SolverAgent_VerifierAgent/grad_norm')
        entropy = grab('actor/Qwen3-4B_SolverAgent_VerifierAgent/entropy_loss')
        train_rows.append({'step': step, 'reward': reward, 'pg_loss': pg_loss,
                           'grad_norm': grad_norm, 'entropy': entropy})

# Also check for the very first val (step 0 / before training)
# These get logged at step 10 alongside. The val_before_train numbers
# should already be captured via the step 10 val metrics.

print(f'val_rows: {len(val_rows)}, train_rows: {len(train_rows)}')
print('val steps:', [r['step'] for r in val_rows])

# ============================================================
# Figure 1: MATH-500 first-50 val score
# ============================================================
fig, ax = plt.subplots(figsize=(8, 4.5))
xs = [r['step'] for r in val_rows if r['m500'] is not None]
ys = [r['m500'] for r in val_rows if r['m500'] is not None]
ax.plot(xs, ys, 'o-', color='#2E86AB', linewidth=2, markersize=8, label='MATH-500 first-50 test score')
ax.axhline(y=ys[0], color='gray', linestyle='--', alpha=0.5, label=f'val_before_train baseline = {ys[0]:.3f}')
peak = max(ys); peak_step = xs[ys.index(peak)]
ax.axhline(y=peak, color='red', linestyle=':', alpha=0.5, label=f'peak = {peak:.3f} @ step {peak_step}')
ax.set_xlabel('Training step')
ax.set_ylabel('Test score (exact match)')
ax.set_title('Exp 1 (DrMAS + LoRA r=64, Qwen3-4B): MATH-500 val curve\n'
             f'Oscillating down-and-up between {min(ys):.3f} and {max(ys):.3f}')
ax.grid(True, alpha=0.3)
ax.legend(loc='lower right', fontsize=9)
for x, y in zip(xs, ys):
    ax.annotate(f'{y:.3f}', (x, y), textcoords='offset points', xytext=(0, 7), ha='center', fontsize=7)
plt.tight_layout()
plt.savefig(f'{OUT}/1_math500.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# Figure 2: AIME24 val score
# ============================================================
fig, ax = plt.subplots(figsize=(8, 4.5))
xs = [r['step'] for r in val_rows if r['aime24'] is not None]
ys = [r['aime24'] for r in val_rows if r['aime24'] is not None]
ax.plot(xs, ys, 'o-', color='#A23B72', linewidth=2, markersize=8, label='AIME 2024 test score')
ax.axhline(y=ys[0], color='gray', linestyle='--', alpha=0.5, label=f'baseline = {ys[0]:.3f}')
peak = max(ys); peak_step = xs[ys.index(peak)]
ax.axhline(y=peak, color='red', linestyle=':', alpha=0.5, label=f'peak = {peak:.3f} @ step {peak_step}')
ax.set_xlabel('Training step')
ax.set_ylabel('Test score (exact match)')
ax.set_title('Exp 1: AIME 2024 val curve\n'
             f'Hard benchmark — noisy swings between {min(ys):.3f} and {max(ys):.3f}')
ax.grid(True, alpha=0.3)
ax.legend(loc='upper right', fontsize=9)
for x, y in zip(xs, ys):
    ax.annotate(f'{y:.3f}', (x, y), textcoords='offset points', xytext=(0, 7), ha='center', fontsize=7)
plt.tight_layout()
plt.savefig(f'{OUT}/2_aime24.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# Figure 3: AIME25 val score
# ============================================================
fig, ax = plt.subplots(figsize=(8, 4.5))
xs = [r['step'] for r in val_rows if r['aime25'] is not None]
ys = [r['aime25'] for r in val_rows if r['aime25'] is not None]
ax.plot(xs, ys, 'o-', color='#F18F01', linewidth=2, markersize=8, label='AIME 2025 test score')
ax.axhline(y=ys[0], color='gray', linestyle='--', alpha=0.5, label=f'baseline = {ys[0]:.3f}')
peak = max(ys); peak_step = xs[ys.index(peak)]
ax.axhline(y=peak, color='red', linestyle=':', alpha=0.5, label=f'peak = {peak:.3f} @ step {peak_step}')
ax.set_xlabel('Training step')
ax.set_ylabel('Test score (exact match)')
ax.set_title('Exp 1: AIME 2025 val curve\n'
             f'Hard benchmark — noisy swings between {min(ys):.3f} and {max(ys):.3f}')
ax.grid(True, alpha=0.3)
ax.legend(loc='upper right', fontsize=9)
for x, y in zip(xs, ys):
    ax.annotate(f'{y:.3f}', (x, y), textcoords='offset points', xytext=(0, 7), ha='center', fontsize=7)
plt.tight_layout()
plt.savefig(f'{OUT}/3_aime25.png', dpi=150, bbox_inches='tight')
plt.close()

# Bonus: training signal
fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
xs = [r['step'] for r in train_rows]
ys_r = [r['reward'] for r in train_rows]
ys_p = [r['pg_loss'] for r in train_rows]
ys_g = [r['grad_norm'] for r in train_rows]

ax[0].plot(xs, ys_r, color='#2E86AB', alpha=0.7, label='reward/mean')
ax[0].set_ylabel('reward/mean')
ax[0].set_title('Exp 1 training dynamics')
ax[0].grid(True, alpha=0.3); ax[0].legend()

import numpy as np
ax[1].plot(xs, [y if y is not None and not np.isnan(y) else None for y in ys_p], color='red', alpha=0.6, label='pg_loss')
ax2 = ax[1].twinx()
ax2.plot(xs, [y if y is not None and not np.isnan(y) else None for y in ys_g], color='green', alpha=0.6, label='grad_norm')
# mark the nan divergence
nan_step = None
for r in train_rows:
    if r['pg_loss'] is not None and np.isnan(r['pg_loss']):
        nan_step = r['step']; break
if nan_step:
    ax[1].axvline(x=nan_step, color='red', linestyle='--', alpha=0.7, label=f'NaN @ step {nan_step}')
ax[1].set_xlabel('Training step')
ax[1].set_ylabel('pg_loss', color='red')
ax2.set_ylabel('grad_norm', color='green')
ax[1].grid(True, alpha=0.3); ax[1].legend(loc='upper left')
plt.tight_layout()
plt.savefig(f'{OUT}/4_training_signals.png', dpi=150, bbox_inches='tight')
plt.close()

print(f'\nSaved to {OUT}/')
for f in sorted(os.listdir(OUT)):
    print(f'  {f}: {os.path.getsize(f"{OUT}/{f}")} bytes')
