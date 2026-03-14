"""
ISNetMNIST_100ep 训练曲线：四张图（分类损失、热力图损失、总验证损失、总训练损失），
热力图约束权重 P 在图中标出。覆盖 training_diagnosis_100ep.png。
"""
import os
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

TB_LOG = '/root/autodl-tmp/coding/ISNet/code/Logs/ISNetMNIST_100ep/lightning_logs/version_0'
CKPT = '/root/autodl-tmp/coding/ISNet/models/ISNetMNIST_100ep/last.ckpt'
OUTPUT_DIR = '/root/autodl-tmp/coding/ISNet/heatmap_demo'
OUTPUT_FILE = os.path.join(OUTPUT_DIR, 'training_diagnosis_100ep.png')

# 从 checkpoint 读取热力图权重 P（总损失 = P*heatmap + (1-P)*classifier）
try:
    ckpt = torch.load(CKPT, map_location='cpu', weights_only=False)
    P = ckpt.get('hyper_parameters', {}).get('P', 0.7)
except Exception:
    P = 0.7
P_str = f'P = {P}'

print("Loading TensorBoard log:", TB_LOG)
ea = EventAccumulator(TB_LOG)
ea.Reload()

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(f'ISNetMNIST_100ep Training Curves   (heatmap weight {P_str}, loss = P*heatmap + (1-P)*classifier)',
             fontsize=12, fontweight='bold')

# 1) Classification Loss
ax = axes[0, 0]
for split, tag in [('train', 'train_loss_classifier_epoch'), ('val', 'val_loss_classifier')]:
    events = ea.Scalars(tag)
    vals = [e.value for e in events]
    ax.plot(range(len(vals)), vals, label=split, linewidth=1.5)
ax.set_title('Classification Loss', fontsize=11)
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss')
ax.legend()
ax.grid(True, alpha=0.3)

# 2) Heatmap Loss (Background Penalty)
ax = axes[0, 1]
for split, tag in [('train', 'train_loss_heatmap_epoch'), ('val', 'val_loss_heatmap')]:
    events = ea.Scalars(tag)
    vals = [e.value for e in events]
    ax.plot(range(len(vals)), vals, label=split, linewidth=1.5)
ax.set_title('Heatmap Loss (Background Penalty)', fontsize=11)
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss')
ax.legend()
ax.grid(True, alpha=0.3)

# 3) Total Validation Loss
ax = axes[1, 0]
events = ea.Scalars('val_loss')
vals = [e.value for e in events]
epochs = list(range(len(vals)))
ax.plot(epochs, vals, color='red', linewidth=1.5, label='val')
ax.axhline(y=vals[0], color='gray', linestyle='--', alpha=0.5, label=f'start: {vals[0]:.3f}')
ax.axhline(y=vals[-1], color='orange', linestyle='--', alpha=0.5, label=f'end: {vals[-1]:.3f}')
ax.set_title(f'Total Validation Loss ({P_str})', fontsize=11)
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss')
ax.legend()
ax.grid(True, alpha=0.3)

# 4) Total Train Loss
ax = axes[1, 1]
events = ea.Scalars('train_loss_epoch')
vals = [e.value for e in events]
ax.plot(range(len(vals)), vals, color='blue', linewidth=1.5, label='train')
ax.axhline(y=vals[0], color='gray', linestyle='--', alpha=0.5, label=f'start: {vals[0]:.3f}')
ax.axhline(y=vals[-1], color='orange', linestyle='--', alpha=0.5, label=f'end: {vals[-1]:.3f}')
ax.set_title(f'Total Train Loss ({P_str})', fontsize=11)
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_FILE, dpi=150, bbox_inches='tight')
plt.close()
print("Saved:", OUTPUT_FILE)
