#!/usr/bin/env python3
"""
Compute all-seed stats + paired tests + bootstrap CIs for dual-grpo main arms.
Addresses reviewer Round 1 W1/W2/W3.
"""
import json, os, glob
import numpy as np
from statistics import mean, stdev

ROOT = '/data/chenhongrui/dual-grpo'

def load_arm(path, seed_filter=None):
    rows = []
    for sd_path in sorted(glob.glob(f'{path}/seed_*')):
        sd = os.path.basename(sd_path).replace('seed_','')
        if seed_filter and sd not in seed_filter: continue
        mp = f'{sd_path}/metrics.json'
        if not os.path.exists(mp): continue
        m = json.load(open(mp))
        if not m: continue
        last = m[-1]
        evals = [(e.get('step'), e.get('eval/accuracy')) for e in m if 'eval/accuracy' in e]
        best = max((e[1] for e in evals if e[1] is not None), default=0)
        rows.append({
            'seed': sd,
            'final_eval': last.get('eval/accuracy', 0),
            'best_eval': best,
            'metrics': m,
            'eval_curve': evals,
        })
    return rows

arms = {
    'dual_mlp':  f'{ROOT}/outputs_math_8b/dual_mlp_g4',
    'lora_ctrl': f'{ROOT}/outputs_ablation/lora_rank18_control',
    'grpo':      f'{ROOT}/outputs_math_8b/grpo_g4',
}
data = {k: load_arm(v) for k, v in arms.items()}

# ======================================================================
# ALL-SEED statistics (reviewer's requested primary)
# ======================================================================
print("="*80)
print("ALL-SEED STATISTICS (reviewer requests this as primary metric)")
print("="*80)
print(f"{'arm':<12} {'n':>3} {'final_eval':>14} {'best_eval':>14} {'collapse':>10}")
for k, rows in data.items():
    fa = [r['final_eval'] for r in rows]
    be = [r['best_eval'] for r in rows]
    col = sum(1 for r in rows if r['final_eval']==0)
    print(f'{k:<12} {len(fa):>3} {mean(fa):.3f}±{stdev(fa):.3f}  {mean(be):.3f}±{stdev(be):.3f}  {col}/{len(fa)}')

# ======================================================================
# Paired tests on common seeds (treat collapse = 0, no censoring)
# ======================================================================
print()
print("="*80)
print("PAIRED TESTS on common seeds (final_eval, NO censoring)")
print("="*80)

from scipy import stats

def paired_tests(a_vals, b_vals, name_a, name_b):
    diffs = np.array(a_vals) - np.array(b_vals)
    # Paired t-test
    t_stat, t_p = stats.ttest_rel(a_vals, b_vals)
    # Wilcoxon signed-rank
    try:
        w_stat, w_p = stats.wilcoxon(a_vals, b_vals)
    except Exception as e:
        w_stat, w_p = np.nan, np.nan
    # Bootstrap 95% CI for mean diff
    rng = np.random.default_rng(42)
    boots = []
    for _ in range(10000):
        idx = rng.integers(0, len(diffs), len(diffs))
        boots.append(diffs[idx].mean())
    boots = np.array(sorted(boots))
    ci_lo, ci_hi = boots[250], boots[9750]
    print(f'{name_a} vs {name_b} (n={len(a_vals)}):')
    print(f'  mean diff = {diffs.mean():+.4f}  (95% bootstrap CI: [{ci_lo:+.4f}, {ci_hi:+.4f}])')
    print(f'  paired t-test:    t={t_stat:+.3f}  p={t_p:.4f}  {"***" if t_p<0.001 else "**" if t_p<0.01 else "*" if t_p<0.05 else "(n.s.)"}')
    print(f'  Wilcoxon signed:  W={w_stat:.3f}  p={w_p:.4f}  {"***" if w_p<0.001 else "**" if w_p<0.01 else "*" if w_p<0.05 else "(n.s.)"}')
    return {'mean_diff': float(diffs.mean()), 'ci_lo': float(ci_lo), 'ci_hi': float(ci_hi),
            't_stat': float(t_stat), 't_p': float(t_p),
            'w_stat': float(w_stat), 'w_p': float(w_p),
            'n': len(a_vals)}

# Find common seeds across all 3 arms
seeds_per_arm = {k: set(r['seed'] for r in rows) for k, rows in data.items()}
common = seeds_per_arm['dual_mlp'] & seeds_per_arm['lora_ctrl'] & seeds_per_arm['grpo']
print(f'Common seeds across all 3 arms: {sorted(common)}  (n={len(common)})')

def vals(arm, metric, seeds):
    rows = {r['seed']: r for r in data[arm]}
    return [rows[s][metric] for s in sorted(seeds) if s in rows]

results = {}
for metric in ['final_eval', 'best_eval']:
    print(f'\n--- metric: {metric} ---')
    for pair in [('dual_mlp','lora_ctrl'), ('dual_mlp','grpo'), ('lora_ctrl','grpo')]:
        a, b = pair
        av = vals(a, metric, common)
        bv = vals(b, metric, common)
        results[f'{a}_vs_{b}_{metric}'] = paired_tests(av, bv, a, b)

# Save
OUT = '/data/chenhongrui/dual-grpo/meeting_report'
os.makedirs(OUT, exist_ok=True)
with open(f'{OUT}/stats_results.json','w') as f:
    json.dump(results, f, indent=2)
print(f'\nSaved {OUT}/stats_results.json')

# ======================================================================
# Efficiency: wall-clock + treat non-hitters as censored at 200
# ======================================================================
print()
print("="*80)
print("EFFICIENCY with ALL seeds (non-hitters = step 200, wall-clock)")
print("="*80)

def time_to_step(r, target_step):
    """Mean time/step × target_step."""
    ts = [e.get('time/step') for e in r['metrics'] if e.get('time/step') is not None]
    return mean(ts) * target_step if ts else None

for k, rows in data.items():
    tps = []
    for r in rows:
        ts = [e.get('time/step') for e in r['metrics'] if e.get('time/step') is not None]
        if ts: tps.append(mean(ts))
    mean_tps = mean(tps) if tps else None

    for th in [0.15, 0.20]:
        # Collect step-to-threshold; non-hitters get 200 (censored)
        steps_censored = []
        hits = 0
        for r in rows:
            hit_step = next((s for s, v in r['eval_curve'] if v is not None and v >= th), None)
            if hit_step is not None:
                steps_censored.append(hit_step)
                hits += 1
            else:
                steps_censored.append(200)
        # Wall-clock to threshold (censored at wall-clock for 200 steps)
        wall = [mean_tps * s for s in steps_censored] if mean_tps else [None]
        s_mean = mean(steps_censored)
        w_mean = mean(wall) if mean_tps else None
        print(f'{k:<12} ≥{th}: steps(censored)={s_mean:.0f}  wall={w_mean:.0f}s  hits={hits}/{len(rows)}')
