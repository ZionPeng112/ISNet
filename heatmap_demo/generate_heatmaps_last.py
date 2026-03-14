"""
用 last.ckpt (ISNetMNIST_100ep) 随机取若干样本，画 LRP 热力图并保存到 heatmap_demo。
复用 generate_heatmaps / generate_heatmaps_v2 的模型加载与热力图逻辑。
"""
import sys
import os
import random
import numpy as np
import torch
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec

sys.path.insert(0, '/root/autodl-tmp/coding/ISNet/code')
import ISNetFlexLightning

# 使用 100ep 的 last  checkpoint
CHECKPOINT = '/root/autodl-tmp/coding/ISNet/models/ISNetMNIST_100ep/last.ckpt'
DATA_BIASED = '/root/autodl-tmp/coding/ISNet/data/biasedTest.h5py'
DATA_UNBIASED = '/root/autodl-tmp/coding/ISNet/data/unbiasedTest.h5py'
DATA_CONFOUNDING = '/root/autodl-tmp/coding/ISNet/data/confoundingTest.h5py'
OUTPUT_DIR = '/root/autodl-tmp/coding/ISNet/heatmap_demo'

# 随机选取的样本数量
NUM_SAMPLES = 6
random.seed(42)
torch.manual_seed(42)

print("Checkpoint:", CHECKPOINT)
print("Output dir:", OUTPUT_DIR)

# ----- 加载模型 -----
print("Loading model...")
lit_model = ISNetFlexLightning.ISNetFlexLgt.load_from_checkpoint(CHECKPOINT, map_location='cpu')
lit_model.eval()
lit_model.heat = True
net = lit_model.model
net.eval()
print("Model loaded.")

# ----- 热力图：单张图前向 + LRP -----
def get_heatmap(model, image_tensor):
    inp = image_tensor.unsqueeze(0).clone()
    inp.requires_grad_(True)
    out = model(inp, runLRPFlex=True)
    logits = out['output']
    pred_class = logits.argmax(dim=-1).item()
    heatmap = out['LRPFlex']['input']
    h = heatmap.squeeze().mean(0).detach().numpy()
    return h, pred_class

# 确定测试集长度（三个测试集长度应一致）
with h5py.File(DATA_BIASED, 'r') as f:
    total = len(f['images'])
indices = random.sample(range(total), min(NUM_SAMPLES, total))
print("Selected indices:", indices)

fig = plt.figure(figsize=(20, 4 * len(indices)))
fig.suptitle(
    'ISNet LRP Heatmap (last.ckpt, ISNetMNIST_100ep)\n'
    'Random samples from Biased / Unbiased / Confounding test',
    fontsize=14, fontweight='bold'
)
gs = GridSpec(len(indices), 6, figure=fig, hspace=0.35, wspace=0.25)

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

        ax_img = fig.add_subplot(gs[row, col_offset * 2])
        ax_img.imshow(disp)
        ax_img.set_title(f'{dname}\nLabel:{label} Pred:{pred}', fontsize=9)
        ax_img.axis('off')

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
        ax_heat.imshow(h_clipped, cmap='RdBu_r', norm=norm,
                       interpolation='bilinear', alpha=0.85)
        ax_heat.set_title('LRP Heatmap', fontsize=9)
        ax_heat.axis('off')

out_path = os.path.join(OUTPUT_DIR, 'heatmaps_last_ckpt.png')
plt.savefig(out_path, dpi=150, bbox_inches='tight')
plt.close()
print("Saved:", out_path)
print("Done. Indices:", indices)
