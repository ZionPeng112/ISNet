"""
Plot train_loss and val_loss convergence curves for Baseline vs ISNet — MNIST.

Model versions (matching generate_heatmaps_mnist.py):

Log source: logs_version2/
"""

import re, subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUTPUT_DIR = '/root/autodl-tmp/coding/ISNet/heatmap_demo'
LOG_DIR = '/root/autodl-tmp/coding/ISNet/logs_version2'

# ── helpers ──────────────────────────────────────────────────────────────

def ema(x, span=10):
    """Exponential moving average for smoothing."""
    alpha = 2.0 / (span + 1)
    s = np.zeros_like(x, dtype=float)
    s[0] = x[0]
    for i in range(1, len(x)):
        s[i] = alpha * x[i] + (1 - alpha) * s[i - 1]
    return s

# ── read logs ────────────────────────────────────────────────────────────

# Baseline
with open(f'{LOG_DIR}/baseline_biased_v1.log', 'r', errors='replace') as f:
    bl_text = f.read()

bl_pat = r'Epoch (\d+)/30 \| train_loss=([\d.]+) \| val_iidLoss=([\d.]+)'
bl_rows = re.findall(bl_pat, bl_text)
bl_ep = np.array([int(r[0]) for r in bl_rows])
bl_train = np.array([float(r[1]) for r in bl_rows])
bl_val = np.array([float(r[2]) for r in bl_rows])

# ISNet (binary log)
res = subprocess.run(['cat', '-v', f'{LOG_DIR}/isnet_biased_new_4.log'],
                     capture_output=True, text=True, errors='replace')
is_text = res.stdout

is_pat = r'Epoch (\d+)/100 \| train_loss=([\d.]+) \| val_iidLoss=([\d.]+)'
is_rows = re.findall(is_pat, is_text)
is_ep = np.array([int(r[0]) for r in is_rows])
is_train = np.array([float(r[1]) for r in is_rows])
is_val = np.array([float(r[2]) for r in is_rows])

print(f"Baseline : {len(bl_ep)} epochs")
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

COLOR_BL = '#d62728'
COLOR_IS = '#1f77b4'
SMOOTH_SPAN = 8

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# ─── Left: Train Loss ───
ax = axes[0]
ax.plot(bl_ep, bl_train, color=COLOR_BL, alpha=0.18, linewidth=0.8)
ax.plot(bl_ep, ema(bl_train, span=5), color=COLOR_BL, linewidth=2.0,
        label='Baseline')
ax.plot(is_ep, is_train, color=COLOR_IS, alpha=0.18, linewidth=0.8)
ax.plot(is_ep, ema(is_train, SMOOTH_SPAN), color=COLOR_IS, linewidth=2.0,
        label='ISNet')

ax.set_xlabel('Epoch')
ax.set_ylabel('Train Loss')
ax.set_title('(a)  Training Loss', fontweight='bold', fontsize=12)
ax.legend(loc='upper right', fontsize=9.5)
ax.set_xlim(left=0)
ax.set_yscale('log')

# ─── Right: Val Loss ───
ax = axes[1]
ax.plot(bl_ep, bl_val, color=COLOR_BL, alpha=0.18, linewidth=0.8)
ax.plot(bl_ep, ema(bl_val, span=5), color=COLOR_BL, linewidth=2.0,
        label='Baseline')
ax.plot(is_ep, is_val, color=COLOR_IS, alpha=0.18, linewidth=0.8)
ax.plot(is_ep, ema(is_val, SMOOTH_SPAN), color=COLOR_IS, linewidth=2.0,
        label='ISNet')

ax.set_xlabel('Epoch')
ax.set_ylabel(r'Validation Loss (val\_iidLoss)')
ax.set_title('(b)  Validation Loss', fontweight='bold', fontsize=12)
ax.legend(loc='upper right', fontsize=9.5)
ax.set_xlim(left=0)
ax.set_yscale('log')

fig.suptitle('Baseline vs ISNet — MNIST Biased Training Curves',
             fontsize=14, fontweight='bold', y=1.01)
fig.tight_layout()
out_path = f'{OUTPUT_DIR}/training_curves_baseline_vs_isnet.png'
plt.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
plt.close()
print(f"\nSaved: {out_path}")
