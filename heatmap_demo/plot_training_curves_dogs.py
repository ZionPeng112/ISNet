"""
Plot train_loss and val_loss convergence curves for Baseline vs ISNet — Stanford Dogs.

Model versions (matching generate_heatmaps_dogs_thresh90.py):
  - Baseline: models/baseline_dogs_biased          (30 epochs)
  - ISNet:    models/isnet_dogs_biased_20260402_214035  (10-epoch warmup + 300 epochs)

Log source: logs_dogs_version1/
"""

import re, subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d

OUTPUT_DIR = '/root/autodl-tmp/coding/ISNet/heatmap_demo'
LOG_DIR = '/root/autodl-tmp/coding/ISNet/logs_dogs_version1'

# ── helpers ──────────────────────────────────────────────────────────────

def ema(x, span=10):
    """Exponential moving average for smoothing."""
    alpha = 2.0 / (span + 1)
    s = np.zeros_like(x, dtype=float)
    s[0] = x[0]
    for i in range(1, len(x)):
        s[i] = alpha * x[i] + (1 - alpha) * s[i - 1]
    return s


def parse_lines(text, total_epochs):
    """Extract metrics from log text for a given /N total."""
    pat = (rf'Epoch (\d+)/{total_epochs} \| train_loss=([\d.]+)'
           rf'(?: \| train_loss_Classifier=([\d.]+) \| train_loss_Heatmap=([\d.]+))?'
           rf' \| val_iidLoss=([\d.]+)')
    rows = re.findall(pat, text)
    ep = np.array([int(r[0]) for r in rows])
    tl = np.array([float(r[1]) for r in rows])
    vl = np.array([float(r[4]) for r in rows])
    cl = np.array([float(r[2]) if r[2] else np.nan for r in rows])
    hl = np.array([float(r[3]) if r[3] else np.nan for r in rows])
    return ep, tl, vl, cl, hl


# ── read logs ────────────────────────────────────────────────────────────

# Baseline
with open(f'{LOG_DIR}/baseline_dogs_biased.log', 'r', errors='replace') as f:
    bl_text = f.read()
bl_ep, bl_train, bl_val, _, _ = parse_lines(bl_text, 30)

# ISNet (may contain binary chars)
res = subprocess.run(['cat', '-v', f'{LOG_DIR}/isnet_dogs_biased_20260402_214035.log'],
                     capture_output=True, text=True, errors='replace')
is_text = res.stdout

# warmup phase: /10
wu_ep, wu_train, wu_val, _, _ = parse_lines(is_text, 10)
# main phase: /300
is_ep, is_train, is_val, is_cls, is_hm = parse_lines(is_text, 300)

print(f"Baseline : {len(bl_ep)} epochs")
print(f"ISNet WU : {len(wu_ep)} epochs")
print(f"ISNet    : {len(is_ep)} epochs")

# ── academic-style plot ──────────────────────────────────────────────────

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.linewidth': 0.8,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'grid.linewidth': 0.5,
    'legend.framealpha': 0.9,
    'legend.edgecolor': '0.8',
    'figure.dpi': 150,
})

COLOR_CL = '#2ca02c'   # green  (classifier sub-loss)
COLOR_HM = '#ff7f0e'   # orange (heatmap sub-loss)
SMOOTH_SPAN = 15

COLOR_TRAIN = '#1f77b4'  # blue
COLOR_VAL   = '#d62728'  # red

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# ─── Left: Baseline ───
ax = axes[0]
ax.plot(bl_ep, bl_train, color=COLOR_TRAIN, alpha=0.18, linewidth=0.8)
ax.plot(bl_ep, ema(bl_train, span=5), color=COLOR_TRAIN, linewidth=2.0,
        label='Train Loss')
ax.plot(bl_ep, bl_val, color=COLOR_VAL, alpha=0.18, linewidth=0.8)
ax.plot(bl_ep, ema(bl_val, span=5), color=COLOR_VAL, linewidth=2.0,
        label='Val Loss')

ax.set_xlabel('Epoch')
ax.set_ylabel('Loss')
ax.set_title('(a)  Baseline', fontweight='bold', fontsize=12)
ax.legend(loc='upper right', fontsize=9.5)
ax.set_xlim(left=0)
ax.set_ylim(bottom=0)

# ─── Right: ISNet ───
ax = axes[1]
ax.plot(is_ep, is_train, color=COLOR_TRAIN, alpha=0.18, linewidth=0.8)
ax.plot(is_ep, ema(is_train, SMOOTH_SPAN), color=COLOR_TRAIN, linewidth=2.0,
        label='Train Loss')
ax.plot(is_ep, is_val, color=COLOR_VAL, alpha=0.18, linewidth=0.8)
ax.plot(is_ep, ema(is_val, SMOOTH_SPAN), color=COLOR_VAL, linewidth=2.0,
        label='Val Loss')
# ISNet sub-losses
ax.plot(is_ep, is_cls, color=COLOR_CL, alpha=0.15, linewidth=0.8)
ax.plot(is_ep, ema(is_cls, SMOOTH_SPAN), color=COLOR_CL, linewidth=1.6,
        linestyle='--', label=r'$\mathcal{L}_{cls}$')
ax.plot(is_ep, is_hm, color=COLOR_HM, alpha=0.15, linewidth=0.8)
ax.plot(is_ep, ema(is_hm, SMOOTH_SPAN), color=COLOR_HM, linewidth=1.6,
        linestyle='--', label=r'$\mathcal{L}_{hm}$')

ax.set_xlabel('Epoch')
ax.set_ylabel('Loss')
ax.set_title('(b)  ISNet', fontweight='bold', fontsize=12)
ax.legend(loc='upper right', fontsize=9.5)
ax.set_xlim(left=0)
ax.set_ylim(bottom=0)

fig.suptitle('Baseline vs ISNet — Stanford Dogs Biased Training Curves',
             fontsize=14, fontweight='bold', y=1.01)
fig.tight_layout()
out_path = f'{OUTPUT_DIR}/training_curves_dogs_baseline_vs_isnet.png'
plt.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
plt.close()
print(f"\nSaved: {out_path}")
