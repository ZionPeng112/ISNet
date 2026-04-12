"""
ISNet vs Baseline LRP Heatmap Comparison.

Shows that ISNet heatmaps consistently focus on the foreground (dog)
regardless of background bias, while a standard baseline model's
heatmaps shift attention to the biased background features.

Layout: rows = samples, columns = Original | Baseline-Biased | Baseline-Unbiased |
        Baseline-Confounding | ISNet-Biased | ISNet-Unbiased | ISNet-Confounding
"""

import sys, os, random, numpy as np, torch, h5py
from itertools import combinations
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

sys.path.insert(0, '/root/autodl-tmp/coding/ISNet/code')
sys.path.insert(0, '/root/autodl-tmp/coding/ISNet/code/lightning')
sys.path.insert(0, '/root/autodl-tmp/coding/ISNet/code/core')
sys.path.insert(0, '/root/autodl-tmp/coding/ISNet/code/flex')

import ISNetLightningZe

torch.serialization.add_safe_globals([
    np._core.multiarray.scalar, np.dtype, type(np.dtype(np.float64))
])

# ---- Configuration ----
CHECKPOINT_ISNET = '/root/autodl-tmp/coding/ISNet/models/isnet_dogs_biased_20260402_214035/isnet_dogs_biased_20260402_214035290-10185.ckpt'
CHECKPOINT_BASELINE = '/root/autodl-tmp/coding/ISNet/models/baseline_dogs_biased/baseline_dogs_biased97-1764.ckpt'
DATA_BIASED = '/root/autodl-tmp/coding/ISNet/data_stanford_dog_biased/biasedTest.h5py'
DATA_UNBIASED = '/root/autodl-tmp/coding/ISNet/data_stanford_dog_biased/unbiasedTest.h5py'
DATA_CONFOUNDING = '/root/autodl-tmp/coding/ISNet/data_stanford_dog_biased/confoundingTest.h5py'
OUTPUT_DIR = '/root/autodl-tmp/coding/ISNet/heatmap_demo'
SAMPLES_PER_CLASS = 2
TARGET_CLASSES = [0, 2]

random.seed(42); torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def load_model(ckpt_path, device):
    """Load ISNetLgt checkpoint and prepare for LRP inference."""
    model = ISNetLightningZe.ISNetLgt.load_from_checkpoint(
        ckpt_path, map_location=device, weights_only=False
    )
    model.to(device).eval()
    return model


def get_heatmap(model, image_tensor):
    """Run a single forward pass with LRP enabled.

    The model was trained on raw [0,1] images (no ImageNet normalization),
    so we feed the image as-is.

    Returns:
        heatmap: 2D numpy array (H, W), sum over channels
        pred: predicted class index
    """
    inp = image_tensor.unsqueeze(0).clone().to(device)
    # No normalization — model was trained on raw [0,1] images.
    # LRP requires gradients.
    model.heat = True
    with torch.enable_grad():
        y, R = model(inp)
    pred = y.argmax(dim=-1).item()

    # R shape: (B, K, C, H, W) where K=1 for selective/highest mode
    # or K=num_classes for multiple=True.
    # Sum over channels (C) to get (H, W).
    h = R[0, 0].detach().sum(dim=0).cpu().numpy()
    return h, pred


def get_logits(model, image_tensor):
    """Classification-only forward pass (no LRP)."""
    model.heat = False
    with torch.no_grad():
        y = model(image_tensor.unsqueeze(0).to(device))
    return y


HEATMAP_THRESHOLD = 90  # percentile: only top 90% of |h| pixels are shown


def render_heatmap(ax, disp, h, vmax):
    """Overlay LRP heatmap on the original image.

    Only pixels whose |h| >= the HEATMAP_THRESHOLD-th percentile are shown,
    giving ~90% spatial coverage of the heatmap overlay.
    """
    ax.imshow(disp)
    h_abs = np.abs(h)
    if h_abs.max() < 1e-10:
        return

    threshold = np.percentile(h_abs, HEATMAP_THRESHOLD)
    mask = h_abs >= threshold

    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    alpha_mask = np.where(mask, np.clip(h_abs / (vmax + 1e-8), 0.0, 0.7), 0.0)
    ax.imshow(h, cmap='seismic', norm=norm, interpolation='bilinear', alpha=alpha_mask)


# ---- Load models ----
print("Loading ISNet model...")
model_isnet = load_model(CHECKPOINT_ISNET, device)
print("Loading Baseline model...")
model_baseline = load_model(CHECKPOINT_BASELINE, device)
print("Models loaded.\n")

# ---- Sample selection ----
with h5py.File(DATA_BIASED, 'r') as f:
    all_labels = np.array(f['labels'])

classes = sorted(set(all_labels.tolist()))
classes = [c for c in classes if c in TARGET_CLASSES]
print(f"Classes: {classes}")

class_indices = {}
for c in classes:
    pool = np.where(all_labels == c)[0].tolist()
    class_indices[c] = random.sample(pool, min(SAMPLES_PER_CLASS, len(pool)))

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---- Generate comparison heatmaps ----
domain_files = {
    'Biased': DATA_BIASED,
    'Unbiased': DATA_UNBIASED,
    'Confounding': DATA_CONFOUNDING,
}
domain_names = ['Biased', 'Unbiased', 'Confounding']

with h5py.File(DATA_BIASED, 'r') as f_b, \
     h5py.File(DATA_UNBIASED, 'r') as f_u, \
     h5py.File(DATA_CONFOUNDING, 'r') as f_c:

    handles = {'Biased': f_b, 'Unbiased': f_u, 'Confounding': f_c}

    for pair_idx, (c1, c2) in enumerate(combinations(classes, 2)):
        sample_indices = class_indices[c1] + class_indices[c2]
        n_rows = len(sample_indices)

        # Columns: Original | Baseline x3 | ISNet x3
        n_cols = 7
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4.5 * n_rows))
        if n_rows == 1:
            axes = axes[np.newaxis, :]

        for row, idx in enumerate(sample_indices):
            label = int(all_labels[idx])
            print(f"\nProcessing sample idx={idx}, class={label}")

            # Column 0: original biased image
            img_np = f_b['images'][idx]
            disp = np.clip(np.transpose(img_np, (1, 2, 0)), 0, 1)
            axes[row, 0].imshow(disp)
            axes[row, 0].set_title(f'Class {label}', fontsize=11, fontweight='bold')
            axes[row, 0].axis('off')

            # Collect heatmaps for both models across all domains
            results = {}  # (model_name, domain) -> (img_np, h, pred)
            for dname, fh in handles.items():
                img_np_d = fh['images'][idx]
                img_t = torch.from_numpy(img_np_d).float()

                for mname, model in [('Baseline', model_baseline), ('ISNet', model_isnet)]:
                    h, pred = get_heatmap(model, img_t)
                    results[(mname, dname)] = (img_np_d, h, pred)
                    print(f"  {mname}/{dname}: pred={pred}, h_mean={h.mean():.6f}, h_std={h.std():.6f}")

            # Compute per-model vmax so both sets of heatmaps are visible.
            # If we used a shared vmax, the ISNet heatmaps (much smaller magnitude
            # due to background suppression) would be invisible.
            baseline_h = [results[('Baseline', d)][1] for d in domain_names]
            isnet_h = [results[('ISNet', d)][1] for d in domain_names]
            vmax_baseline = max(np.percentile(
                np.concatenate([np.abs(h).ravel() for h in baseline_h]), 99), 1e-8)
            vmax_isnet = max(np.percentile(
                np.concatenate([np.abs(h).ravel() for h in isnet_h]), 99), 1e-8)

            # Columns 1-3: Baseline heatmaps
            for col_offset, dname in enumerate(domain_names):
                col = 1 + col_offset
                img_np_d, h, pred = results[('Baseline', dname)]
                disp_d = np.clip(np.transpose(img_np_d, (1, 2, 0)), 0, 1)
                render_heatmap(axes[row, col], disp_d, h, vmax_baseline)
                ok = pred == label
                axes[row, col].set_title(
                    f'Pred={pred} {"✓" if ok else "✗"}',
                    fontsize=10, color='green' if ok else 'red')
                axes[row, col].axis('off')

            # Columns 4-6: ISNet heatmaps
            for col_offset, dname in enumerate(domain_names):
                col = 4 + col_offset
                img_np_d, h, pred = results[('ISNet', dname)]
                disp_d = np.clip(np.transpose(img_np_d, (1, 2, 0)), 0, 1)
                render_heatmap(axes[row, col], disp_d, h, vmax_isnet)
                ok = pred == label
                axes[row, col].set_title(
                    f'Pred={pred} {"✓" if ok else "✗"}',
                    fontsize=10, color='green' if ok else 'red')
                axes[row, col].axis('off')

        # Column headers
        col_headers = ['Original',
                       'Baseline\nBiased', 'Baseline\nUnbiased', 'Baseline\nConfounding',
                       'ISNet\nBiased', 'ISNet\nUnbiased', 'ISNet\nConfounding']
        for col, title in enumerate(col_headers):
            axes[0, col].annotate(title, xy=(0.5, 1.18), xycoords='axes fraction',
                                  fontsize=12, fontweight='bold', ha='center', va='bottom')

        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.suptitle('Baseline vs ISNet: LRP Heatmap Comparison (Threshold=50%)',
                     fontsize=15, fontweight='bold', y=0.99)
        out_path = os.path.join(OUTPUT_DIR, f'heatmaps_baseline_vs_isnet_class{c1}_vs_class{c2}_thresh50.png')
        plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"\nSaved: {out_path}")

print("\nDone.")
