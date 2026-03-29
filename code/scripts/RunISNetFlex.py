import os
import sys
import glob
import random
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as Tdata
from torch.utils.data import Dataset
import h5py
import pytorch_lightning as pl
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.callbacks import ModelCheckpoint, TQDMProgressBar, Callback
from argparse import ArgumentParser
from sklearn.metrics import f1_score
import json

def parse_P(raw):
    raw = str(raw).strip()
    if '{' in raw:
        d = json.loads(raw)
        return {int(k): float(v) for k, v in d.items()}
    return float(raw)
 
# numpy 安全反序列化（兼容较新版本 torch.load）
torch.serialization.add_safe_globals([
    np._core.multiarray.scalar, np.dtype, type(np.dtype(np.float64))
])

from utils import SingleLabelEval as SLE

# 无缓冲输出，使进度条及时刷新
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(line_buffering=True)

# 路径配置
from utils import locations
sys.path.append(locations.ISNet)
TrainedPath=locations.TrainedPath
from lightning import ISNetFlexLightning as ISNetLightning

#训练配置
DETERMINISTIC = False  # True = 方案A（严格确定性），False = 方案B（加速训练）
 
if DETERMINISTIC:
    # 方案 A：严格确定性，牺牲速度换取完全可复现
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
else:
    # 方案 B：固定种子 + 开启加速，训练显著更快
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True  # 自动选择最快卷积算法
 
# 两种方案都固定随机种子，保证基本可复现性
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


class EpochProgressCallback(Callback):
    """每 epoch 结束时打印明文进度与关键指标，便于日志监控"""
    def on_train_epoch_end(self, trainer, pl_module):
        epoch = trainer.current_epoch
        total = trainer.max_epochs
        metrics = trainer.callback_metrics
 
        # 指标
        parts = [f"Epoch {epoch + 1}/{total}"]
 
        train_loss = metrics.get("train_loss", None)
        if train_loss is not None:
            parts.append(f"train_loss={train_loss:.4f}")
 
        val_loss = metrics.get("val_loss", None)
        if val_loss is not None:
            parts.append(f"val_loss={val_loss:.4f}")
 
        val_acc = metrics.get("val_acc", None)
        if val_acc is not None:
            parts.append(f"val_acc={val_acc:.4f}")
 
        print(f"\n[进度] {' | '.join(parts)}", flush=True)

#  命令行参数预处理
def InterpretArgs(hparams):
    """将 argparse 字符串参数转换为训练所需的类型"""
    batch = hparams.batch
    # GPU 设备解析
    #   --devices [2]   → 指定第 2 号 GPU，返回 [2]
    #   --devices 2     → 使用 2 张 GPU（Lightning 自动分配），返回 2
    if '[' in hparams.devices:
        device = [int(hparams.devices.strip('[]'))]
    else:
        device = int(hparams.devices)
 
    findLr = hparams.LrFinder is not None
    heat = hparams.heat == '1'
    bias = hparams.bias == '1'
 
    return batch, device, findLr, heat, bias


# 数据文件映射表：(mode, bias) -> 文件名
_FILE_MAP = {
    ('train', False): 'trainUnbiased.h5py',
    ('train', True):  'train.h5py',
    ('val',   False): 'valUnbiased.h5py',
    ('val',   True):  'val.h5py',
    ('test',  False): 'unbiasedTest.h5py',
    ('test',  True):  'biasedTest.h5py',
}

class MNISTDataset(Dataset):
    """
    加载 h5py 格式的 MNIST 数据集。
    返回 3 通道 32×32 图像，适配 ResNet / DenseNet 输入要求。
    """
 
    def __init__(self, mode, bias, masks=True, confounding=False, source=locations.source):
        if mode not in ('train', 'val', 'test'):
            raise ValueError(f"mode 必须是 'train'/'val'/'test'，收到: '{mode}'")
 
        # 选择数据文件
        if mode == 'test' and bias and confounding:
            filename = 'confoundingTest.h5py'
        else:
            filename = _FILE_MAP[(mode, bias)]
 
        self.h5_path = source + filename
        self.dataset = None       # 延迟打开，确保多 worker 安全
        self.masks = masks
        self._length = None
 
    def _open(self):
        if self.dataset is None:
            self.dataset = h5py.File(self.h5_path, 'r')
 
    def __len__(self):
        if self._length is None:
            self._open()
            self._length = len(self.dataset['images'])
        return self._length
 
    def __getitem__(self, idx):
        self._open()
 
        image = torch.from_numpy(self.dataset['images'][idx]).float()
        if image.dim() == 2:  # 灰度 (H,W) -> 3 通道
            image = image.unsqueeze(0).repeat(3, 1, 1)
        image = F.interpolate(
            image.unsqueeze(0), size=(32, 32),
            mode='bilinear', align_corners=False
        ).squeeze(0)
 
        label = torch.tensor(self.dataset['labels'][idx]).long()
 
        if self.masks:
            mask = torch.from_numpy(self.dataset['masks'][idx]).float()
            if mask.dim() == 2:
                mask = mask.unsqueeze(0).repeat(3, 1, 1)
            mask = F.interpolate(
                mask.unsqueeze(0), size=(32, 32),
                mode='nearest'
            ).squeeze(0)
            return image, mask, label
        else:
            return image, label
 
    def __del__(self):
        if self.dataset is not None:
            try:
                self.dataset.close()
            except Exception:
                pass
    
# 构建 ISNet 公共参数
def build_isnet_kwargs(hparams, cut, cut2, include_P=False):
    """
    从 hparams 构建传给 ISNetFlexLgt 的关键字参数字典。
    cut tune 阶段和正式训练阶段共享同一套参数，避免两处不一致。
    """
    kwargs = dict(
        architecture=hparams.backbone,
        dropout=(hparams.dropout == '1'),
        pretrained=False,
        classes=10,
        heat=(hparams.heat == '1'),
        e=float(hparams.e),
        Zb=(hparams.Zb == '1'),
        LR=float(hparams.lr),
        WD=float(hparams.WD),
        optim='SGD',
        A=float(hparams.A),
        B=float(hparams.B),
        d=float(hparams.d),
        E=float(hparams.Ea),
        selective=(hparams.selective == '1'),
        multiple=(hparams.multiple == '1'),
        cut=cut,
        cut2=cut2,
        momentum=float(hparams.momentum),
        HiddenLayerPenalization=(hparams.penalizeAll == '1'),
        dLoss=float(hparams.dLoss),
        randomLogit=(hparams.random == '1'),
        alternativeForeground=hparams.alternativeForeground,
        clip=float(hparams.clip),
        selectiveEps=float(hparams.selectiveEps),
    )
    if include_P:
        kwargs['P'] = parse_P(hparams.P)
    return kwargs

# 运行测试
def run_test(trainer, net, hparams, bias, confounding, label, test_batch=4):
    """对指定类型的测试集执行评估并打印准确率"""
    print('\n' * 5)
    print(f"{hparams.name} Test {label}")
 
    testSet = MNISTDataset('test', masks=False, bias=bias, confounding=confounding)
    testLoader = Tdata.DataLoader(testSet, batch_size=test_batch, shuffle=False, num_workers=1)
 
    if hparams.train == '1':
        trainer.test(dataloaders=testLoader)
    else:
        trainer.test(net, dataloaders=testLoader)
 
    pred, labels = net.TestResults
    pred, labels = torch.nan_to_num(pred).float(), labels.float()
    acc = SLE.Acc(pred, labels)

    pred_cls = pred.argmax(dim=1).cpu().numpy()
    labels_np = labels.cpu().numpy().astype(int)
    f1 = f1_score(labels_np, pred_cls, average='macro')

    print(f"{hparams.name} Acc: {acc}")
    print(f"{hparams.name} Macro-F1: {f1:.4f}")
    return acc,f1

def main(hparams):
    NetName = hparams.name
    print(NetName)
 
    batch, device, findLr, heat, bias = InterpretArgs(hparams)
    strategy = hparams.strategy if hparams.strategy else 'auto'
    precision = 32
 
    # ---- 数据加载 ----
    trainSet = MNISTDataset('train', masks=True, bias=bias)
    valSet   = MNISTDataset('val',   masks=True, bias=bias)
    testSet  = MNISTDataset('test',  masks=True, bias=bias)
 
    trainingLoader   = Tdata.DataLoader(trainSet, batch_size=batch, shuffle=True,
                                        num_workers=int(hparams.workers))
    validatingLoader = Tdata.DataLoader(valSet,   batch_size=batch, shuffle=False,
                                        num_workers=int(hparams.workers))
 
    # ---- Cut 参数处理 ----
    if hparams.train == '1' and hparams.cut == 'load' and hparams.continuing == '0':
        cut, cut2, means, stds = torch.load(
            os.path.join(TrainedPath, NetName, 'cut.py'), weights_only=False
        )
    else:
        try:
            cut  = {'input': float(hparams.cut)}
            cut2 = {'input': float(hparams.cut2)}
            if hparams.penalizeAll == '1':
                raise ValueError('Use --cut tune')
        except ValueError:
            if hparams.cut != 'tune':
                raise ValueError(f'invalid cut parameter: {hparams.cut}')
            # tune 阶段的临时占位值
            cut  = {'input': 1e-5}
            cut2 = {'input': 1000.0}
 
    # ---- Cut Tuning 阶段（可选）----
    if hparams.train == '1' and hparams.cut == 'tune' and hparams.continuing == '0':
        print('Cut tuning started')
        tune_kwargs = build_isnet_kwargs(hparams, cut, cut2)
        net = ISNetLightning.ISNetFlexLgt(**tune_kwargs)
        net.initTuneCut(epochs=int(hparams.tuneCutEpochs))
 
        trainer = pl.Trainer(
            precision=precision,
            callbacks=[TQDMProgressBar(refresh_rate=1)],
            accelerator=hparams.accelerator,
            devices=device,
            max_epochs=int(hparams.tuneCutEpochs),
            strategy=strategy,
            num_nodes=int(hparams.nodes),
            logger=False,
            deterministic=DETERMINISTIC,
            enable_progress_bar=True,
        )
        trainer.fit(net, trainingLoader, validatingLoader)
        cut, cut2, means, stds = net.returnCut()
 
        del net
        del trainer
 
        print('cut values: ',  cut)
        print('cut2 values: ', cut2)
        print('heatmaps sum mean value: ', means)
        print('heatmaps sum std value: ',  stds)
        print('Cut tuning finished')
 
        os.makedirs(os.path.join(TrainedPath, NetName), exist_ok=True)
        torch.save((cut, cut2, means, stds),
                    os.path.join(TrainedPath, NetName, 'cut.py'))
 
    # ---- 构建正式网络 ----
    net_kwargs = build_isnet_kwargs(hparams, cut, cut2, include_P=True)
    net = ISNetLightning.ISNetFlexLgt(**net_kwargs)
 
    # ---- 目录与回调 ----
    model_dir = os.path.join(TrainedPath, NetName)
    os.makedirs(model_dir, exist_ok=True)
 
    checkpoint_callback = ModelCheckpoint(
        dirpath=model_dir,
        filename=NetName + '{epoch}-{step}',
        monitor='val_loss_iid_epoch',
        verbose=True,
        save_top_k=1,
        mode='min',
        every_n_epochs=1,
        save_on_train_epoch_end=False,
        auto_insert_metric_name=False,
        save_weights_only=False,
        save_last=True,
    )
 
    log_dir = os.path.join('Logs', NetName)
    os.makedirs(log_dir, exist_ok=True)
    tb_logger = pl_loggers.TensorBoardLogger(save_dir=log_dir)
 
    # ---- Checkpoint 恢复逻辑 ----
    if hparams.continuing == '1' and hparams.train == '1':
        last_candidates = glob.glob(os.path.join(model_dir, 'last*.ckpt'))
        checkpoint = max(last_candidates, key=os.path.getmtime) if last_candidates else None
        print('resume checkpoint:', checkpoint)
    else:
        checkpoint = hparams.checkpoint
 
    # ---- 训练 / 加载 ----
    if hparams.train == '1':
        trainer = pl.Trainer(
            precision=precision,
            callbacks=[checkpoint_callback, TQDMProgressBar(refresh_rate=1),
                       EpochProgressCallback()],
            accelerator=hparams.accelerator,
            devices=device,
            max_epochs=int(hparams.epochs),
            strategy=strategy,
            num_nodes=int(hparams.nodes),
            logger=tb_logger,
            deterministic=DETERMINISTIC,
            enable_progress_bar=True,
        )
 
        if findLr:
            trainer.tune(net, trainingLoader, validatingLoader)
 
        trainer.fit(net, trainingLoader, validatingLoader, ckpt_path=checkpoint)
    else:
        trainer = pl.Trainer(
            precision=precision, accelerator=hparams.accelerator,
            devices=device, strategy=strategy, num_nodes=1,
        )
        net = ISNetLightning.ISNetFlexLgt.load_from_checkpoint(checkpoint)
 
    # ---- 测试 ----
    net.eval()
    net.heat = False
 
    if bias:
        run_test(trainer, net, hparams, bias=True,  confounding=False, label='Biased')
    run_test(trainer, net, hparams,     bias=False, confounding=False, label='Unbiased')
    run_test(trainer, net, hparams,     bias=True,  confounding=True,  label='Confounding')


if __name__ == '__main__':
    parser = ArgumentParser()
 
    # --- 训练控制 ---
    parser.add_argument('--train',        default='1',            help='1=训练, 0=仅测试')
    parser.add_argument('--accelerator',  default='gpu')
    parser.add_argument('--local_rank',   default=None)
    parser.add_argument('--devices',      default='1',            help='GPU 数量或 [id] 指定')
    parser.add_argument('--nodes',        default=1,    type=int)
    parser.add_argument('--load',         default=None)
    parser.add_argument('--epochs',       default=100,  type=int)
    parser.add_argument('--strategy',     default=None)
    parser.add_argument('--batch',        default=128,  type=int)
    parser.add_argument('--LrFinder',     default=None,           help='传入任意值启用 LR Finder')
    parser.add_argument('--name',         default='ISNetMNIST')
    parser.add_argument('--continuing',   default='0',            help='1=从 last.ckpt 续训')
    parser.add_argument('--checkpoint',   default=None)
    parser.add_argument('--bias',         default='1',            help='1=有偏数据集')
    parser.add_argument('--workers',      default=4,    type=int)
    parser.add_argument('--lr',           default=1e-2, type=float)
 
    # --- ISNet 损失函数参数 ---
    parser.add_argument('--heat',         default='1',            help='1=开启热力图训练')
    parser.add_argument('--P', default='0.7',
                    help='固定值如 0.7，或渐进调度如 {"0":0.1,"10":0.5,"20":0.7}')
    parser.add_argument('--cut',          default='1',            help='数值/tune/load')
    parser.add_argument('--cut2',         default='25')
    parser.add_argument('--A',            default=1,    type=float, help='背景损失权重 w1')
    parser.add_argument('--B',            default=1,    type=float, help='前景损失权重 w2')
    parser.add_argument('--Ea',           default=1,    type=float, help='背景损失激活参数 E')
    parser.add_argument('--d',            default=0.9,  type=float, help='GWRP 衰减率')
    parser.add_argument('--e',            default=1e-2, type=float, help='LRP epsilon')
    parser.add_argument('--clip',         default=1.0,  type=float, help='梯度裁剪阈值')
    parser.add_argument('--Zb',           default='1',            help='1=启用 LRP-Zb 规则')
 
    # --- ISNet 变体选择 ---
    parser.add_argument('--selective',    default='1',            help='1=Selective ISNet')
    parser.add_argument('--highest',      default='1')
    parser.add_argument('--random',       default='0',            help='1=Stochastic ISNet')
 
    # --- 高级参数 ---
    parser.add_argument('--tuneCutEpochs', default=5,   type=int)
    parser.add_argument('--multiple',     default='0',            help='1=每类一张热力图')
    parser.add_argument('--norm',         default='1')
    parser.add_argument('--detach',       default='1')
    parser.add_argument('--momentum',     default=0.9,  type=float)
    parser.add_argument('--alternativeForeground', default='L2')
    parser.add_argument('--selectiveEps', default=0.01, type=float)
 
    # --- 骨干网络 ---
    parser.add_argument('--backbone',     default='resnet18')
    parser.add_argument('--dropout',      default='0')
    parser.add_argument('--WD',           default=0,    type=float, help='权重衰减')
    parser.add_argument('--penalizeAll',  default='0',            help='1=LRP Deep Supervision')
    parser.add_argument('--dLoss',        default=0.8,  type=float)
 
    args = parser.parse_args()
    main(args)