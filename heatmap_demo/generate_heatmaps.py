"""
Generate LRP heatmap visualizations from a trained ISNet checkpoint.
Randomly selects samples from the biased test set and produces side-by-side
plots of: original image | LRP heatmap | heatmap overlay.
"""
import sys, os, random
import numpy as np
import torch
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

sys.path.insert(0, '/root/autodl-tmp/coding/ISNet/code')
import ISNetFlexTorch
import ISNetFlexLightning

CHECKPOINT = '/root/autodl-tmp/coding/ISNet/models/ISNetMNIST/last.ckpt'
DATA_BIASED = '/root/autodl-tmp/coding/ISNet/data/biasedTest.h5py'
DATA_UNBIASED = '/root/autodl-tmp/coding/ISNet/data/unbiasedTest.h5py'
OUTPUT_DIR = '/root/autodl-tmp/coding/ISNet/heatmap_demo'

random.seed(42)
torch.manual_seed(42)

print(f"Checkpoint : {CHECKPOINT}")
print(f"Biased data: {DATA_BIASED}")
print(f"Unbiased data: {DATA_UNBIASED}")

# --- Load model ---
print("Loading model from checkpoint...")
lit_model = ISNetFlexLightning.ISNetFlexLgt.load_from_checkpoint(CHECKPOINT, map_location='cpu')
lit_model.eval()
lit_model.heat = True
net = lit_model.model
net.eval()
print("Model loaded.")

# --- Pick 2 random indices ---
with h5py.File(DATA_BIASED, 'r') as f:
    total = len(f['images'])
indices = random.sample(range(total), 2)
print(f"Selected test indices: {indices}")

# --- Helper: run LRP and get heatmap ---
def get_heatmap(model, image_tensor):
    inp = image_tensor.unsqueeze(0)
    inp.requires_grad_(True)
    out = model(inp, runLRPFlex=True)
    logits = out['output']
    pred_class = logits.argmax(dim=-1).item()
    heatmap = out['LRPFlex']['input']
    h = heatmap.squeeze().mean(0).detach().numpy()
    return h, pred_class, logits.squeeze().detach().numpy()

# --- Helper: plot one sample (biased + unbiased side by side) ---
def plot_sample(idx, save_path):
    with h5py.File(DATA_BIASED, 'r') as f:
        img_biased = f['images'][idx]
        label = int(f['labels'][idx])
    with h5py.File(DATA_UNBIASED, 'r') as f:
        img_unbiased = f['images'][idx]

    img_b = torch.from_numpy(img_biased).float()
    img_u = torch.from_numpy(img_unbiased).float()

    h_b, pred_b, _ = get_heatmap(net, img_b)
    h_u, pred_u, _ = get_heatmap(net, img_u)

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    for row, (img_np, h, pred, title_prefix) in enumerate([
        (img_biased, h_b, pred_b, "Biased"),
        (img_unbiased, h_u, pred_u, "Unbiased"),
    ]):
        disp = np.transpose(img_np, (1, 2, 0))
        disp = np.clip(disp, 0, 1)

        axes[row, 0].imshow(disp)
        axes[row, 0].set_title(f"{title_prefix} Image\nTrue label: {label}", fontsize=11)
        axes[row, 0].axis('off')

        vmax = max(abs(h.min()), abs(h.max())) + 1e-8
        norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
        axes[row, 1].imshow(h, cmap='RdBu_r', norm=norm, interpolation='nearest')
        axes[row, 1].set_title(f"LRP Heatmap\nPred: {pred}", fontsize=11)
        axes[row, 1].axis('off')

        axes[row, 2].imshow(disp)
        axes[row, 2].imshow(h, cmap='RdBu_r', norm=norm, alpha=0.5, interpolation='nearest')
        axes[row, 2].set_title(f"Overlay", fontsize=11)
        axes[row, 2].axis('off')

    fig.suptitle(f"Sample index: {idx}  |  True label: {label}", fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")

# --- Generate ---
for i, idx in enumerate(indices):
    save_path = os.path.join(OUTPUT_DIR, f'heatmap_sample_{i+1}.png')
    plot_sample(idx, save_path)

print("\nDone! All heatmaps saved to:", OUTPUT_DIR)
print(f"\nSource info:")
print(f"  Checkpoint: {CHECKPOINT} (Selective ISNet, ResNet18, 100 epochs)")
print(f"  Biased test images: {DATA_BIASED}")
print(f"  Unbiased test images: {DATA_UNBIASED}")
print(f"  Sample indices: {indices}")
