"""
Generate LRP heatmap visualizations from a trained ISNet checkpoint.
Randomly selects samples from the biased/unbiased test set and produces
side-by-side plots of: original image | LRP heatmap | heatmap overlay.

用法:
    cd /root/autodl-tmp/coding/ISNet/code
    PYTHONPATH=. python scripts/visualize_heatmaps.py \
        --checkpoint /root/autodl-tmp/coding/ISNet/models/isnet_progressive/last.ckpt \
        --n_samples 4
"""

import sys, os, random, argparse
import numpy as np
import torch
import numpy as np
torch.serialization.add_safe_globals([
    np._core.multiarray.scalar, np.dtype, type(np.dtype(np.float64))
])
import torch.nn.functional as F
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# ---- 路径设置 ----
from utils import locations
sys.path.append(locations.ISNet)
from lightning import ISNetFlexLightning as ISNetLightning

# ---- 默认路径 ----
DATA_BIASED   = os.path.join(locations.source, 'biasedTest.h5py')
DATA_UNBIASED = os.path.join(locations.source, 'unbiasedTest.h5py')
OUTPUT_DIR    = os.path.join(os.path.dirname(locations.source.rstrip('/')), 'heatmap_demo')


def load_model(checkpoint_path, device='cpu'):
    """加载 ISNet checkpoint，设为 eval + heat=True"""
    print(f"Loading checkpoint: {checkpoint_path}")
    lit_model = ISNetLightning.ISNetFlexLgt.load_from_checkpoint(
        checkpoint_path, map_location=device
    )
    lit_model.eval()
    lit_model.heat = True          # 开启 LRP 热力图
    lit_model.model.eval()
    print("Model loaded.")
    return lit_model


def preprocess(img_np):
    """
    将 h5py 中的图像转为模型输入格式。
    h5py 存储: (3, 28, 28) float32
    模型需要: (1, 3, 32, 32) float32
    """
    t = torch.from_numpy(img_np).float()
    if t.dim() == 2:                           # (H,W) → (3,H,W)
        t = t.unsqueeze(0).repeat(3, 1, 1)
    t = F.interpolate(t.unsqueeze(0), size=(32, 32),
                       mode='bilinear', align_corners=False)
    return t                                   # (1, 3, 32, 32)


def get_heatmap(model, image_tensor, device='cpu'):
    """
    运行前向 + LRP，返回 (heatmap_2d, pred_class)。
    heatmap_2d: numpy (H, W)，3 通道取均值。
    """
    inp = image_tensor.to(device)
    inp.requires_grad_(True)

    with torch.enable_grad():
        out = model.model(inp, runLRPFlex=True)

    logits = out['output']
    pred_class = logits.argmax(dim=-1).item()

    # LRPFlex['input'] shape: (batch, classes, channels, H, W)
    heatmap = out['LRPFlex']['input']
    # squeeze batch & classes → (channels, H, W) → mean over channels → (H, W)
    h = heatmap.squeeze(0).squeeze(0).mean(0).detach().cpu().numpy()

    return h, pred_class


def plot_sample(idx, model, save_path, device='cpu'):
    """对一个样本生成 biased/unbiased 对比热力图"""
    with h5py.File(DATA_BIASED, 'r') as f:
        img_biased = f['images'][idx]
        label = int(f['labels'][idx])
    with h5py.File(DATA_UNBIASED, 'r') as f:
        img_unbiased = f['images'][idx]

    inp_b = preprocess(img_biased)
    inp_u = preprocess(img_unbiased)

    h_b, pred_b = get_heatmap(model, inp_b, device)
    h_u, pred_u = get_heatmap(model, inp_u, device)

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    for row, (img_np, h, pred, tag) in enumerate([
        (img_biased,   h_b, pred_b, "Biased"),
        (img_unbiased, h_u, pred_u, "Unbiased"),
    ]):
        # 原图显示 (C,H,W) → (H,W,C)
        disp = np.transpose(img_np, (1, 2, 0))
        disp = np.clip(disp, 0, 1)

        # 将热力图 resize 回原图尺寸以便对齐显示
        h_disp = np.array(
            torch.nn.functional.interpolate(
                torch.from_numpy(h).float().unsqueeze(0).unsqueeze(0),
                size=disp.shape[:2], mode='bilinear', align_corners=False
            ).squeeze().numpy()
        )

        axes[row, 0].imshow(disp)
        axes[row, 0].set_title(f"{tag} Image\nTrue: {label}", fontsize=11)
        axes[row, 0].axis('off')

        vmax = max(abs(h_disp.min()), abs(h_disp.max())) + 1e-8
        norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)

        axes[row, 1].imshow(h_disp, cmap='RdBu_r', norm=norm, interpolation='nearest')
        axes[row, 1].set_title(f"LRP Heatmap\nPred: {pred}", fontsize=11)
        axes[row, 1].axis('off')

        axes[row, 2].imshow(disp)
        axes[row, 2].imshow(h_disp, cmap='RdBu_r', norm=norm, alpha=0.5,
                            interpolation='nearest')
        axes[row, 2].set_title("Overlay", fontsize=11)
        axes[row, 2].axis('off')

    fig.suptitle(f"Sample #{idx}  |  True label: {label}", fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def main():
    parser = argparse.ArgumentParser(description='ISNet LRP Heatmap Visualization')
    parser.add_argument('--checkpoint', required=True, help='Path to .ckpt file')
    parser.add_argument('--n_samples', type=int, default=4, help='Number of samples')
    parser.add_argument('--output_dir', default=OUTPUT_DIR)
    parser.add_argument('--device', default='cpu', help='cpu or cuda')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    model = load_model(args.checkpoint, device=args.device)

    with h5py.File(DATA_BIASED, 'r') as f:
        total = len(f['images'])

    random.seed(42)
    indices = random.sample(range(total), args.n_samples)
    print(f"Selected indices: {indices}\n")

    for i, idx in enumerate(indices):
        save_path = os.path.join(args.output_dir, f'heatmap_sample_{i+1}_idx{idx}.png')
        plot_sample(idx, model, save_path, device=args.device)

    print(f"\nDone! {args.n_samples} heatmaps saved to: {args.output_dir}")


if __name__ == '__main__':
    main()