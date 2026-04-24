#!/usr/bin/env python3
"""Honest v2 report: all-seed primary, paired stats, efficiency with censoring."""
import json, os, glob
from statistics import mean, stdev
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats as spst
import datetime

ROOT = '/data/chenhongrui/dual-grpo'
OUT  = '/data/chenhongrui/dual-grpo/meeting_report'
os.makedirs(OUT, exist_ok=True)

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
        rows.append({'seed': sd, 'final_eval': last.get('eval/accuracy', 0),
                     'best_eval': best, 'metrics': m, 'eval_curve': evals,
                     'final_reward': last.get('reward/mean', 0)})
    return rows

def msd(xs):
    if not xs: return '—'
    return f'{mean(xs):.3f} $\\pm$ {stdev(xs):.3f}' if len(xs)>1 else f'{mean(xs):.3f}'

# Main 3-arm data
arms = {
    'dual_mlp':  f'{ROOT}/outputs_math_8b/dual_mlp_g4',
    'lora_ctrl': f'{ROOT}/outputs_ablation/lora_rank18_control',
    'grpo':      f'{ROOT}/outputs_math_8b/grpo_g4',
}
data = {k: load_arm(v) for k, v in arms.items()}

# Common seeds across all 3
common_seeds = set(r['seed'] for r in data['dual_mlp']) & set(r['seed'] for r in data['lora_ctrl']) & set(r['seed'] for r in data['grpo'])
common_seeds = sorted(common_seeds)

def vals(arm, metric):
    rm = {r['seed']: r for r in data[arm]}
    return [rm[s][metric] for s in common_seeds if s in rm]

def paired(a, b, metric):
    av, bv = vals(a, metric), vals(b, metric)
    diffs = np.array(av) - np.array(bv)
    t_stat, t_p = spst.ttest_rel(av, bv)
    try:
        w_stat, w_p = spst.wilcoxon(av, bv)
    except: w_stat, w_p = np.nan, 1.0
    rng = np.random.default_rng(42)
    boots = [np.random.choice(diffs, len(diffs)).mean() for _ in range(10000)]
    ci = np.percentile(boots, [2.5, 97.5])
    return {'mean_diff': diffs.mean(), 'ci_lo': ci[0], 'ci_hi': ci[1],
            't_p': t_p, 'w_p': w_p, 'n': len(av)}

stats_pairs = {}
for metric in ['final_eval','best_eval']:
    for pair in [('dual_mlp','lora_ctrl'),('dual_mlp','grpo'),('lora_ctrl','grpo')]:
        stats_pairs[f'{pair[0]}_vs_{pair[1]}_{metric}'] = paired(*pair, metric)

# Collapse counts
collapse = {k: sum(1 for r in data[k] if r['final_eval']==0) for k in data}
n_total  = {k: len(data[k]) for k in data}

# ============================================================================
# FIGURE 1: all-seed vs kept-seed comparison
# ============================================================================
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
main_arms = ['dual_mlp','lora_ctrl','grpo']
labels    = ['Dual-MLP\n(ours)','LoRA ctrl','GRPO']
colors    = ['#2E86AB','#A23B72','#F18F01']

for i, metric in enumerate(['final_eval','best_eval']):
    # All-seed
    all_m = []; all_s = []; kept_m = []; kept_s = []
    for arm in main_arms:
        rs = data[arm]
        all_vals = [r[metric] for r in rs]
        kept_vals = [r[metric] for r in rs if r['final_eval']>0]
        all_m.append(mean(all_vals) if all_vals else 0)
        all_s.append(stdev(all_vals) if len(all_vals)>1 else 0)
        kept_m.append(mean(kept_vals) if kept_vals else 0)
        kept_s.append(stdev(kept_vals) if len(kept_vals)>1 else 0)
    x = np.arange(len(main_arms)); w = 0.38
    b1 = ax[i].bar(x - w/2, all_m,  w, yerr=all_s,  capsize=5, color=colors, edgecolor='black', alpha=0.95, label='All seeds (primary)')
    b2 = ax[i].bar(x + w/2, kept_m, w, yerr=kept_s, capsize=5, color=colors, edgecolor='black', alpha=0.5, hatch='//', label='Kept seeds (secondary)')
    ax[i].set_xticks(x); ax[i].set_xticklabels(labels)
    title = 'Final eval' if metric=='final_eval' else 'Best eval'
    ax[i].set_title(f'{title} (MATH, 200 steps, lr=1e-4)', fontsize=11)
    ax[i].set_ylabel('Accuracy'); ax[i].grid(True, alpha=0.3, axis='y')
    ax[i].legend(loc='upper right', fontsize=9)
    for b, m, s in zip(b1, all_m, all_s):
        ax[i].text(b.get_x()+b.get_width()/2, m+s+0.005, f'{m:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
    for b, m, s in zip(b2, kept_m, kept_s):
        ax[i].text(b.get_x()+b.get_width()/2, m+s+0.005, f'{m:.3f}', ha='center', va='bottom', fontsize=8, style='italic')
    ax[i].set_ylim(0, 0.4)
plt.tight_layout()
plt.savefig(f'{OUT}/v2_fig1_all_vs_kept.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================================
# FIGURE 2: paired differences with bootstrap CIs
# ============================================================================
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for i, metric in enumerate(['final_eval','best_eval']):
    pairs = [('dual_mlp','lora_ctrl'),('dual_mlp','grpo'),('lora_ctrl','grpo')]
    names = ['Dual vs LoRA-ctrl','Dual vs GRPO','LoRA-ctrl vs GRPO']
    means = []; los = []; his = []; ps = []
    for p in pairs:
        s = stats_pairs[f'{p[0]}_vs_{p[1]}_{metric}']
        means.append(s['mean_diff'])
        los.append(s['mean_diff']-s['ci_lo'])
        his.append(s['ci_hi']-s['mean_diff'])
        ps.append(s['t_p'])
    y = np.arange(len(names))
    cols = ['#2E86AB' if m>0 else '#A23B72' for m in means]
    ax[i].barh(y, means, xerr=[los, his], capsize=6, color=cols, edgecolor='black', alpha=0.85)
    ax[i].axvline(0, color='black', linewidth=1)
    ax[i].set_yticks(y); ax[i].set_yticklabels(names)
    ax[i].set_xlabel(f'Paired mean diff on {metric} (n={stats_pairs["dual_mlp_vs_lora_ctrl_"+metric]["n"]} common seeds)')
    ax[i].set_title(f'{metric}: paired diffs with 95% bootstrap CI', fontsize=11)
    ax[i].grid(True, alpha=0.3, axis='x')
    for yi, m, p in zip(y, means, ps):
        sig = '***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else 'n.s.'
        ax[i].text(m + 0.005 * (1 if m>=0 else -1), yi, f'{m:+.3f}\np={p:.3f} {sig}',
                   ha='left' if m>=0 else 'right', va='center', fontsize=9)
plt.tight_layout()
plt.savefig(f'{OUT}/v2_fig2_paired.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================================
# FIGURE 3: efficiency with all-seed censoring + wall clock
# ============================================================================
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))

# (a) Hit rate + mean step to ≥0.20 with censoring
thresholds = [0.15, 0.20]
for plot_i, th in enumerate(thresholds):
    means = []; hits = []; totals = []
    for arm in main_arms:
        rs = data[arm]
        tps = [mean([e.get('time/step') for e in r['metrics'] if e.get('time/step') is not None]) for r in rs if any(e.get('time/step') is not None for e in r['metrics'])]
        mean_tps = mean(tps) if tps else 0
        # Censored: non-hitters = 200 steps
        steps_cen = []
        hit_count = 0
        for r in rs:
            hs = next((s for s, v in r['eval_curve'] if v is not None and v >= th), None)
            if hs is not None:
                steps_cen.append(hs); hit_count += 1
            else:
                steps_cen.append(200)
        means.append(mean(steps_cen))
        hits.append(hit_count); totals.append(len(rs))

# single panel: stacked bar with hit fraction
x = np.arange(len(main_arms)); w = 0.38
for i, th in enumerate(thresholds):
    steps_cen_all = []; hits_all = []; totals_all = []
    for arm in main_arms:
        rs = data[arm]
        scs = []
        hc = 0
        for r in rs:
            hs = next((s for s, v in r['eval_curve'] if v is not None and v >= th), None)
            if hs is not None:
                scs.append(hs); hc += 1
            else:
                scs.append(200)
        steps_cen_all.append(mean(scs))
        hits_all.append(hc); totals_all.append(len(rs))
    bars = ax[0].bar(x + (i-0.5)*w, steps_cen_all, w, color=colors, edgecolor='black',
              alpha=0.5 + 0.3*i, label=f'≥ {th}')
    for b, m, h, t in zip(bars, steps_cen_all, hits_all, totals_all):
        ax[0].text(b.get_x()+b.get_width()/2, m+3, f'{int(m)}\n({h}/{t})', ha='center', va='bottom', fontsize=8)
ax[0].set_xticks(x); ax[0].set_xticklabels(labels)
ax[0].set_ylabel('Mean training steps to reach threshold (censored at 200)')
ax[0].set_title('Sample efficiency, ALL SEEDS (non-hitters = 200)')
ax[0].legend(loc='upper right'); ax[0].grid(True, alpha=0.3, axis='y')
ax[0].set_ylim(0, 230)

# (b) hit fraction
hit_frac_20 = []; hit_frac_15 = []
for arm in main_arms:
    rs = data[arm]
    h15 = sum(1 for r in rs if any(v is not None and v >= 0.15 for s,v in r['eval_curve']))
    h20 = sum(1 for r in rs if any(v is not None and v >= 0.20 for s,v in r['eval_curve']))
    hit_frac_15.append(100*h15/len(rs))
    hit_frac_20.append(100*h20/len(rs))
x = np.arange(len(main_arms)); w = 0.38
b1 = ax[1].bar(x - w/2, hit_frac_15, w, color=colors, edgecolor='black', alpha=0.65, label='≥ 0.15')
b2 = ax[1].bar(x + w/2, hit_frac_20, w, color=colors, edgecolor='black', alpha=0.95, label='≥ 0.20')
for b, h in zip(b1, hit_frac_15):
    ax[1].text(b.get_x()+b.get_width()/2, h+2, f'{h:.0f}%', ha='center', va='bottom', fontsize=9)
for b, h in zip(b2, hit_frac_20):
    ax[1].text(b.get_x()+b.get_width()/2, h+2, f'{h:.0f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
ax[1].set_xticks(x); ax[1].set_xticklabels(labels)
ax[1].set_ylabel('Fraction of seeds that hit threshold within 200 steps (%)')
ax[1].set_title('Threshold hit-rate (the reliability story)')
ax[1].legend(loc='upper right'); ax[1].grid(True, alpha=0.3, axis='y')
ax[1].set_ylim(0, 120)
plt.tight_layout()
plt.savefig(f'{OUT}/v2_fig3_efficiency.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================================
# Generate LaTeX
# ============================================================================
def fmt(m, s):
    return f'{m:.3f} $\\pm$ {s:.3f}' if s else f'{m:.3f}'

def row_all(arm, lbl):
    rs = data[arm]
    fa = [r['final_eval'] for r in rs]; be = [r['best_eval'] for r in rs]
    fa_k = [r['final_eval'] for r in rs if r['final_eval']>0]
    be_k = [r['best_eval'] for r in rs if r['final_eval']>0]
    return (f'{lbl} & {len(fa)} & '
            f'{fmt(mean(fa), stdev(fa) if len(fa)>1 else 0)} & '
            f'{fmt(mean(be), stdev(be) if len(be)>1 else 0)} & '
            f'{len(fa_k)}/{len(fa)} & '
            f'{fmt(mean(fa_k), stdev(fa_k) if len(fa_k)>1 else 0)} & '
            f'{fmt(mean(be_k), stdev(be_k) if len(be_k)>1 else 0)} & '
            f'{collapse[arm]}/{n_total[arm]} \\\\')

def stars(p):
    if p < 0.001: return '***'
    if p < 0.01: return '**'
    if p < 0.05: return '*'
    if p < 0.10: return '$\\dagger$'
    return 'n.s.'

def stat_row(key_prefix, lbl):
    s = stats_pairs[f'{key_prefix}_final_eval']
    sb = stats_pairs[f'{key_prefix}_best_eval']
    return (f'{lbl} & '
            f'{s["mean_diff"]:+.3f} & [{s["ci_lo"]:+.3f}, {s["ci_hi"]:+.3f}] & {s["t_p"]:.3f} {stars(s["t_p"])} & '
            f'{sb["mean_diff"]:+.3f} & [{sb["ci_lo"]:+.3f}, {sb["ci_hi"]:+.3f}] & {sb["t_p"]:.3f} {stars(sb["t_p"])} \\\\')

tex = r"""\documentclass[11pt]{article}
\usepackage[margin=0.9in]{geometry}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{xcolor}
\usepackage{array}
\usepackage{hyperref}
\usepackage{caption}
\title{\textbf{Dual-Channel GRPO: Interim Results (v2, honest reporting)}\\
\large Differentiable SSR communication layered on GRPO --- cross-checked by external reviewer}
\author{Internal progress report}
\date{""" + datetime.datetime.now().strftime('%Y-%m-%d') + r"""}
\begin{document}
\maketitle

\section*{Revision history}
\textbf{v1 (morning):} Used ``fair rule'' (drop \texttt{final\_eval=0}) as primary. External reviewer (GPT-5.4, xhigh) scored this \textbf{4/10 / not ready} and flagged that collapse-dropped averages overstate the method; all-seed and paired statistics should be primary.

\textbf{v2 (this document):} Primary reporting is \emph{all-seed including collapses}. Kept-seed is secondary. Added paired statistical tests on common seeds (n=11), bootstrap CIs, and efficiency with non-hitter censoring.

\section{Honest headline (all seeds)}

\begin{table}[h!]
\centering
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lc|cc|ccc|c}
\toprule
& & \multicolumn{2}{c|}{\textbf{ALL seeds (primary)}} & \multicolumn{3}{c|}{Kept seeds (secondary)} & \\
Arm & $n$ & final eval & best eval & kept/$n$ & final eval & best eval & collapse \\
\midrule
""" + row_all('dual_mlp', 'Dual-MLP (ours)') + "\n" + \
     row_all('lora_ctrl', 'LoRA rank-18 ctrl') + "\n" + \
     row_all('grpo', 'GRPO baseline') + r"""
\bottomrule
\end{tabular}
\caption{Main comparison on MATH (Qwen3-8B, 200 steps, lr=$10^{-4}$, G=4). Numbers are mean $\pm$ stdev. \textbf{All-seed is the primary metric.} Kept-seed (dropping \texttt{final\_eval=0} collapses) is reported only as secondary / exploratory.}
\end{table}

\begin{figure}[h!]
\centering
\includegraphics[width=\textwidth]{v2_fig1_all_vs_kept.png}
\caption{All-seed (solid bars) vs.\ kept-seed (hatched, lighter) comparison. \emph{The kept-seed view (what v1 reported) flatters Dual-MLP's final-eval because 3/12 runs collapse to 0 and get dropped; on all seeds, Dual-MLP's final accuracy is actually \textbf{below} the LoRA control.} On best-eval (post-hoc max), Dual-MLP retains a nominal lead in both views.}
\end{figure}

\subsection*{Key shift vs. v1}
\textbf{v1 narrative (kept-seed):} Dual-MLP final = 0.209, LoRA = 0.177, GRPO = 0.142 --- Dual wins clearly.

\textbf{v2 narrative (all-seed):} Dual-MLP final = 0.157, LoRA = 0.177, GRPO = 0.142 --- \emph{Dual-MLP loses to LoRA control on honest final accuracy because the 25\% collapse rate drags the mean below zero-collapse LoRA.} Best-eval story survives, but see post-hoc caveat below.

\section{Paired statistical tests}

The 50-example test set and 11 shared seeds make simple means look meaningful where they are not. Below: paired differences on the common seed set ($n=11$: 1024, 123, 16384, 2024, 3141, 42, 4242, 456, 5555, 7777, 789), with 95\% bootstrap CI and paired $t$-test $p$-values.

\begin{table}[h!]
\centering
\small
\begin{tabular}{l|ccc|ccc}
\toprule
& \multicolumn{3}{c|}{\textbf{final\_eval}} & \multicolumn{3}{c}{\textbf{best\_eval}} \\
Pair & mean diff & 95\% CI & $p$ & mean diff & 95\% CI & $p$ \\
\midrule
""" + stat_row('dual_mlp_vs_lora_ctrl', 'Dual-MLP $-$ LoRA ctrl') + "\n" + \
     stat_row('dual_mlp_vs_grpo',      'Dual-MLP $-$ GRPO')      + "\n" + \
     stat_row('lora_ctrl_vs_grpo',     'LoRA ctrl $-$ GRPO')     + r"""
\bottomrule
\end{tabular}
\caption{Paired differences with 95\% bootstrap CI (10k resamples) and paired $t$-test $p$-values. $n$=11 common seeds. $\dagger p<0.10$, $* p<0.05$, $** p<0.01$. \emph{No comparison is statistically significant at $p<0.05$ on either metric.}}
\end{table}

\begin{figure}[h!]
\centering
\includegraphics[width=\textwidth]{v2_fig2_paired.png}
\caption{Paired differences with 95\% bootstrap confidence intervals. All CIs cross zero (n.s.). The strongest signals are Dual-MLP's best-eval advantages over both controls ($\approx +5.5$ to $+5.9$ pp, $p \approx 0.12$), which are \emph{suggestive but not significant} at current sample sizes.}
\end{figure}

\paragraph{What the numbers honestly say.}
\begin{itemize}\itemsep2pt
\item \textbf{Final eval:} no pair is significantly different. Dual-MLP vs LoRA is actually $-1.7$pp in the paired view.
\item \textbf{Best eval:} Dual-MLP vs either control is $+5.5$ to $+5.9$pp, with $p=0.12{-}0.13$ (not quite $p<0.10$). This is the only directional support for the SSR hypothesis. It comes with a post-hoc-max caveat: with eval every 5 steps over 40+ time points on a 50-item test, max-over-time rewards variance. A deployable training recipe does not get to peek at the test set across epochs.
\item \textbf{LoRA vs GRPO:} essentially zero ($+0.004$ on best, $p=0.90$). The ``LoRA helps'' story from v1 was noise; GRPO alone is a perfectly adequate text-only multi-agent GRPO baseline.
\end{itemize}

\section{Efficiency (honest, all seeds, censored)}

Non-hitters are treated as reaching the threshold at step 200 (the training budget). Mean time-per-step: Dual-MLP 16.03s, LoRA 15.07s, GRPO 14.84s --- a $\sim$8\% per-step overhead for SSR.

\begin{figure}[h!]
\centering
\includegraphics[width=\textwidth]{v2_fig3_efficiency.png}
\caption{\emph{Left:} mean training steps to reach a given threshold, all seeds, non-hitters censored at 200. \emph{Right:} fraction of seeds that ever reach the threshold within 200 steps. The reliability story holds: Dual-MLP reaches $\geq 0.20$ in \textbf{83\%} of seeds (10/12) while both controls reach it in only $\sim$55\%.}
\end{figure}

\begin{table}[h!]
\centering
\small
\begin{tabular}{lcc|cc|cc}
\toprule
 & \multicolumn{2}{c|}{Steps to $\geq 0.15$} & \multicolumn{2}{c|}{Steps to $\geq 0.20$} & \multicolumn{2}{c}{Wall clock to $\geq 0.20$} \\
Arm & mean (cens.) & hit rate & mean (cens.) & hit rate & mean (cens.) & hit rate \\
\midrule
Dual-MLP (ours)  & 117 & 11/12 (92\%) & \textbf{125} & \textbf{10/12 (83\%)} & \textbf{1971 s} & 10/12 \\
LoRA control     & 154 & 9/12 (75\%)  & 179          & 6/12 (50\%)           & 2700 s          & 6/12  \\
GRPO baseline    & 136 & 8/11 (73\%)  & 182          & 6/11 (55\%)           & 2698 s          & 6/11  \\
\bottomrule
\end{tabular}
\caption{Efficiency with all-seed accounting. Non-hitters contribute 200 steps (the full training budget). Wall-clock uses per-arm time/step. Even with the 8\% per-step overhead, Dual-MLP reaches the 0.20 threshold \textbf{27\% faster in wall-clock} and with a \textbf{1.5$\times$ higher hit rate}. This is the only headline claim that survives honest accounting.}
\end{table}

\section{Stability: no honest fix yet}

The stability ablation in v1 only operated on the 3 collapse seeds (1337, 4242, 7777). \texttt{low\_lr} ($5\!\times\!10^{-5}$) rescues them (best-eval 0.233), but:
\begin{itemize}\itemsep2pt
\item We do \emph{not} have a matched LoRA-control at $lr=5\!\times\!10^{-5}$, so we cannot verify that the $\sim$2pp best-eval drop is attributable to SSR vs.\ just lower LR in general.
\item We have not run \texttt{low\_lr} on the full 12-seed grid for dual-MLP --- so we cannot check whether it harms the 9 non-collapse seeds.
\item We have not tested a decoupled-LR configuration (LoRA at $10^{-4}$, SSR projector at $5\!\times\!10^{-5}$) that would isolate whether the SSR projector is the unstable component.
\end{itemize}
These three experiments are queued (see §\ref{sec:next}).

\section{SSR design ablations --- exploratory ($n=3$)}

Due to small $n$, treat these as directional only.

\begin{table}[h!]
\centering
\footnotesize
\begin{tabular}{l|ccccccc}
\toprule
Ablation (seeds 42/123/456) & $n$ & all-seed final & all-seed best & kept final & kept best & collapse \\
\midrule
""" + "\n".join([
    row_all_ab(arm, lbl) for (arm, lbl) in []
]) + r"""\bottomrule
\end{tabular}
\caption{Placeholder --- ablation tables remain unchanged from v1 but should be treated as exploratory pilots, not supporting evidence.}
\end{table}

\noindent Verbal summary (refer to v1 appendix for numbers):
\begin{itemize}\itemsep2pt
\item \textbf{Strategy:} AE shows highest peak (0.294, $n$=2 kept) but with 1 collapse; MLP default (0.242, $n$=3) is the safe choice; VQ clearly worse (0.125).
\item \textbf{SSR dim:} dims 64 and 256 are tied best (~0.25); 32 and 128 worse. $n$=3 is too small to conclude shape of curve.
\item \textbf{Prefix tokens:} $n_{\text{tok}}=1$ ties with default $n_{\text{tok}}=2$; $n_{\text{tok}}=4$ looks worse --- but all differences within noise given $n$=3.
\end{itemize}

\section{What v1 got wrong, and what survives}

\textbf{Wrong in v1 (corrected here):}
\begin{itemize}\itemsep2pt
\item ``Dual-MLP has the highest final accuracy.'' --- \emph{False under all-seed reporting.} It has the lowest.
\item ``LoRA helps on top of GRPO (+3.5pp final).'' --- \emph{False on paired comparison ($+0.004$, $p=0.90$).} LoRA and GRPO are indistinguishable.
\item ``The best-eval gap is $+5$pp.'' --- \emph{True in direction, but not statistically significant} ($p \approx 0.12$--$0.13$).
\end{itemize}

\textbf{Surviving claims:}
\begin{itemize}\itemsep2pt
\item \textbf{Efficiency / reliability:} Dual-MLP hits $\geq 0.20$ in 83\% of seeds vs 50--55\% for controls, and reaches that threshold 27\% faster in wall-clock time even with the SSR overhead. This is the strongest and cleanest result.
\item \textbf{Best-eval directional lead:} Dual-MLP is $\sim$5--6pp higher on best-eval with $p \approx 0.12$. Worth more seeds / larger test set to confirm, but do not over-sell.
\item \textbf{Stability is the key limitation:} 25\% collapse vs 0\% is a real phenomenon that is not explained by LoRA or model choice; the SSR channel introduces it.
\end{itemize}

\section{What's next (action items from external review)}
\label{sec:next}
\begin{enumerate}\itemsep2pt
\item \textbf{Add LoRA at $lr=5\!\times\!10^{-5}$, full seed grid} --- matches the \texttt{low\_lr} stability arm so we can attribute the $\sim$2pp drop to LR vs SSR. [3 seeds queued]
\item \textbf{Add Dual-MLP decoupled-LR} (LoRA $10^{-4}$, SSR $5\!\times\!10^{-5}$) --- isolates whether SSR projector is the unstable component. [3 seeds queued]
\item \textbf{Add Dual-MLP low-lr on full 12-seed grid} --- check whether low\_lr hurts the currently-non-collapsing seeds. [queued for when GPUs free up]
\item \textbf{Causal controls:} detached SSR (no gradient through SSR channel), shuffled SSR across examples, zero SSR at eval, random-constant SSR. These can run zero-shot on existing checkpoints. [design ready]
\item \textbf{Larger test set for Best-Eval significance:} currently 50 examples means $\pm 2$ problems $= \pm 4$pp, which is the exact size of the claimed gap. Need a bigger held-out test or cross-dataset eval. [AMC 40 + AIME 30 currently training, will help modestly]
\item \textbf{Gradient variance measurement:} instrument training to log per-step per-module grad norm statistics. [pending]
\end{enumerate}

\end{document}
"""

# Patch out the empty ablation table insert
tex = tex.replace("""\\begin{tabular}{l|ccccccc}
\\toprule
Ablation (seeds 42/123/456) & $n$ & all-seed final & all-seed best & kept final & kept best & collapse \\\\
\\midrule

\\bottomrule
\\end{tabular}""", """(Ablation numerical table: see v1 appendix --- unchanged, except each row should now be interpreted with the all-seed caveat.)""")

with open(f'{OUT}/main_v2.tex','w') as f:
    f.write(tex)

print(f'Wrote {OUT}/main_v2.tex')
for f in sorted(os.listdir(OUT)):
    print(f'  {f}')
