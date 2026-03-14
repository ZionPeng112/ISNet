"""
Paper-style LRP heatmap visualization + training curve diagnosis.
"""
import sys, os, random
import numpy as np
import torch
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

sys.path.insert(0, '/root/autodl-tmp/coding/ISNet/code')
import ISNetFlexTorch
import ISNetFlexLightning

CHECKPOINT = '/root/autodl-tmp/coding/ISNet/models/ISNetMNIST/last.ckpt'
DATA_BIASED = '/root/autodl-tmp/coding/ISNet/data/biasedTest.h5py'
DATA_UNBIASED = '/root/autodl-tmp/coding/ISNet/data/unbiasedTest.h5py'
DATA_CONFOUNDING = '/root/autodl-tmp/coding/ISNet/data/confoundingTest.h5py'
TB_LOG = '/root/autodl-tmp/coding/ISNet/code/Logs/ISNetMNIST/lightning_logs/version_8/'
OUTPUT_DIR = '/root/autodl-tmp/coding/ISNet/heatmap_demo'

random.seed(42)
torch.manual_seed(42)

# ===== Part 1: Load model =====
print("Loading model...")
lit_model = ISNetFlexLightning.ISNetFlexLgt.load_from_checkpoint(CHECKPOINT, map_location='cpu')
lit_model.eval()
net = lit_model.model
net.eval()

# ===== Part 2: Heatmap generation =====
def get_heatmap(model, image_tensor):
    inp = image_tensor.unsqueeze(0).clone()
    inp.requires_grad_(True)
    out = model(inp, runLRPFlex=True)
    logits = out['output']
    pred_class = logits.argmax(dim=-1).item()
    heatmap = out['LRPFlex']['input']
    h = heatmap.squeeze().mean(0).detach().numpy()
    return h, pred_class

indices = random.sample(range(10000), 4)
print(f"Selected indices: {indices}")

fig = plt.figure(figsize=(20, 16))
fig.suptitle('ISNet LRP Heatmap Visualization (Paper Style)\n'
             'Checkpoint: last.ckpt | Selective ISNet, ResNet18, 100 epochs',
             fontsize=14, fontweight='bold')

gs = GridSpec(4, 6, figure=fig, hspace=0.4, wspace=0.3)

datasets = {
    'Biased': DATA_BIASED,
    'Unbiased': DATA_UNBIASED,
    'Confounding': DATA_CONFOUNDING,
}

for row, idx in enumerate(indices):
    with h5py.File(DATA_BIASED, 'r') as f:
        label = int(f['labels'][idx])

    for col_offset, (dname, dpath) in enumerate(datasets.items()):
        with h5py.File(dpath, 'r') as f:
            img_np = f['images'][idx]
        img_t = torch.from_numpy(img_np).float()
        h, pred = get_heatmap(net, img_t)

        disp = np.transpose(img_np, (1, 2, 0))
        disp = np.clip(disp, 0, 1)

        # --- Original image ---
        ax_img = fig.add_subplot(gs[row, col_offset * 2])
        ax_img.imshow(disp)
        ax_img.set_title(f'{dname}\nLabel:{label} Pred:{pred}', fontsize=9)
        ax_img.axis('off')

        # --- Paper-style heatmap: percentile normalization + overlay ---
        ax_heat = fig.add_subplot(gs[row, col_offset * 2 + 1])
        h_abs = np.abs(h)
        if h_abs.max() > 1e-10:
            p99 = np.percentile(h_abs, 99)
            h_clipped = np.clip(h, -p99, p99)
            norm = mcolors.TwoSlopeNorm(vmin=-p99, vcenter=0, vmax=p99)
        else:
            h_clipped = h
            norm = mcolors.TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)

        ax_heat.imshow(disp, alpha=0.3)
        im = ax_heat.imshow(h_clipped, cmap='RdBu_r', norm=norm,
                            interpolation='bilinear', alpha=0.85)
        ax_heat.set_title(f'LRP Heatmap', fontsize=9)
        ax_heat.axis('off')

plt.savefig(os.path.join(OUTPUT_DIR, 'heatmaps_paper_style.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: heatmaps_paper_style.png")


# ===== Part 3: Training curve diagnosis =====
print("\nGenerating training curves...")
ea = EventAccumulator(TB_LOG)
ea.Reload()

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Training Diagnostics: Why Confounding Accuracy = 42%?', fontsize=14, fontweight='bold')

metrics = {
    'Classification Loss': {
        'train': 'train_loss_classifier_epoch',
        'val': 'val_loss_classifier',
    },
    'Heatmap Loss (Background Penalty)': {
        'train': 'train_loss_heatmap_epoch',
        'val': 'val_loss_heatmap',
    },
}

for i, (title, tags) in enumerate(metrics.items()):
    ax = axes[0, i]
    for split, tag in tags.items():
        events = ea.Scalars(tag)
        steps = [e.step for e in events]
        vals = [e.value for e in events]
        epochs = list(range(len(vals)))
        ax.plot(epochs, vals, label=split, linewidth=1.5)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel('Epoch (relative)')
    ax.set_ylabel('Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)

# Total val loss
ax = axes[1, 0]
events = ea.Scalars('val_loss')
vals = [e.value for e in events]
epochs = list(range(len(vals)))
ax.plot(epochs, vals, color='red', linewidth=1.5)
ax.set_title('Total Validation Loss (P*heatmap + (1-P)*classifier)', fontsize=11)
ax.set_xlabel('Epoch (relative)')
ax.set_ylabel('Loss')
ax.grid(True, alpha=0.3)
ax.axhline(y=vals[0], color='gray', linestyle='--', alpha=0.5, label=f'start: {vals[0]:.3f}')
ax.axhline(y=vals[-1], color='orange', linestyle='--', alpha=0.5, label=f'end: {vals[-1]:.3f}')
ax.legend()

# Diagnosis text
ax = axes[1, 1]
ax.axis('off')
diagnosis = """
DIAGNOSIS: Why Confounding Acc = 42%?

1. val_loss_heatmap INCREASED (0.87 → 1.07)
   The heatmap loss on validation got WORSE, not better.
   The model failed to reduce background attention
   on unseen data — it overfitted the heatmap loss
   on training data only.

2. train_loss_heatmap decreased (0.13 → 0.02)
   On training data the background penalty looks great.
   But this didn't generalize to validation.
   = Classic overfitting of the ISNet objective.

3. Root cause: alternativeForeground='L2'
   The L2 foreground loss encourages the model to
   push foreground relevance to a fixed target (cut=1).
   This can cause the model to "game" the loss by
   scaling heatmaps rather than truly learning to
   ignore backgrounds.

FIX: Retrain with --alternativeForeground hybrid
     + consider --d 0.5 and --epochs 200
"""
ax.text(0.05, 0.95, diagnosis, transform=ax.transAxes,
        fontsize=10, verticalalignment='top', fontfamily='monospace',
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'training_diagnosis.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: training_diagnosis.png")

print("\nDone!")
