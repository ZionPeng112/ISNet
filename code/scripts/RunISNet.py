from sklearn.metrics import f1_score
import torch.optim as optim
import torch
import torch.nn as nn
import torch.nn.functional as f
import torchvision.transforms as transforms
import torchvision as tv
import torch.utils.data as data
import os
import matplotlib.pyplot as plt
import random
from torch.utils.data import Dataset, DataLoader
import time
import copy
import matplotlib
import math
import warnings
import json
from utils import SingleLabelEval as SLE
import pytorch_lightning as pl
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.callbacks import ModelCheckpoint
import h5py
from argparse import ArgumentParser
import torch.utils.data as Tdata
import numpy as np
import pickle
torch.serialization.add_safe_globals([np._core.multiarray.scalar, np.dtype, type(np.dtype(np.float64))])


import sys
from utils import locations
sys.path.append(locations.ISNet)
TrainedPath=locations.TrainedPath


sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'core'))
from lightning import ISNetLightningZe as ISNetLightning

from core import ISNetFunctionsZe as IsNet
from core import LRPDenseNetZe as LRPDenseNet
from core import ISNetLayersZe as LRPL
from lightning import ISNetLightningZe as ISNetLightning

os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True, warn_only=True)
from pytorch_lightning.callbacks import Callback


def tprint(*args, **kwargs):
    """带时间戳的 print，格式: [YYYY-MM-DD HH:MM:SS] ..."""
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}]", *args, **kwargs, flush=True)


def parse_P(raw):
    raw = str(raw).strip()
    if '{' in raw:
        d = json.loads(raw)
        return {int(k): float(v) for k, v in d.items()}
    return float(raw)

class EpochPrintCallback(Callback):
    def on_train_epoch_end(self, trainer, pl_module):
        m = trainer.callback_metrics
        parts = [f"Epoch {trainer.current_epoch + 1}/{trainer.max_epochs}"]
        for key in ['train_loss','train_loss_Classifier', 'train_loss_Heatmap', 'val_iidLoss']:
            v = m.get(key)
            if v is not None:
                parts.append(f"{key}={v:.4f}")
        tprint(" | ".join(parts))

        
def InterpretArgs(hparams):
    batch=int(hparams.batch)
    
    if ('[' in hparams.devices):#call for specific gpu: use [x]
        device=[int(hparams.devices[1])]
    else:
        device=int(hparams.devices)
        
    findLr=False
    if (hparams.LrFinder is not None):
        findLr=True
        
    heat=False
    if (hparams.heat=='1'):
        heat=True
    
    bias=False
    if (hparams.bias=='1'):
        bias=True
    
    return batch,device,findLr,heat,bias
        
class MNISTDatset(Dataset):
    def __init__(self, mode,bias,masks=True,confounding=False,source=locations.source):
        self.images=[]
        if (mode=='train'):
            if (not bias):
                self.dataset=h5py.File(source+'trainUnbiased.h5py', 'r')
            else:
                self.dataset=h5py.File(source+'train.h5py', 'r')
        if (mode=='val'):
            if (not bias):
                self.dataset=h5py.File(source+'valUnbiased.h5py', 'r')
            else:
                self.dataset=h5py.File(source+'val.h5py', 'r')
        if (mode=='test'):
            if not bias:
                self.dataset=h5py.File(source+'unbiasedTest.h5py', 'r')
            else:
                if confounding:
                    self.dataset=h5py.File(source+'confoundingTest.h5py', 'r')
                else:
                    self.dataset=h5py.File(source+'biasedTest.h5py', 'r')
        self.masks=masks
    def __len__(self):
        return (len(self.dataset['images']))
    def __getitem__(self,idx):
        image=torch.from_numpy(self.dataset['images'][idx])
        # Handle both grayscale and color images
        if image.dim() == 2:  # Grayscale (H, W)
            image = image.unsqueeze(0).repeat(3, 1, 1)
        # else: already (C, H, W) format

        if self.masks:
            mask=torch.from_numpy(self.dataset['masks'][idx])
            if mask.dim() == 2:
                mask = mask.unsqueeze(0).repeat(3, 1, 1)
        label=torch.tensor(self.dataset['labels'][idx]).long()
        if self.masks:
            return image,mask,label
        else:
            return image,label
    
class Tee:
    """同时写入终端和文件"""
    def __init__(self, *streams):
        self.streams = streams
    def write(self, msg):
        for s in self.streams:
            s.write(msg)
            s.flush()
    def flush(self):
        for s in self.streams:
            s.flush()

def main(hparams):
    #unbiased ISNet
    
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    NetName = f"{hparams.name}_{timestamp}"
    # 自动将stdout/stderr写入同名日志文件
    log_file = f"{hparams.name}_{timestamp}.log"
    import sys
    file_handler = open(log_file, 'w')
    sys.stdout = Tee(sys.stdout, file_handler)
    sys.stderr = Tee(sys.stderr, file_handler)
    
    tprint(f"Start | NetName={NetName}")
    batch,device,findLr,heat,bias=InterpretArgs(hparams)

    trainSet=MNISTDatset('train',masks=heat,bias=bias)
    testSet=MNISTDatset('test',masks=heat,bias=bias)
    valSet=MNISTDatset('val',masks=heat,bias=bias)
    
    precision=hparams.precision
    if (precision=='16' or precision=='32'):
        precision=int(precision)
    
    trainingLoader=Tdata.DataLoader(trainSet,batch_size=batch,shuffle=True,
                                    num_workers=int(hparams.workers))
    validatingLoader=Tdata.DataLoader(valSet,batch_size=batch,shuffle=False,
                                      num_workers=int(hparams.workers))
    testingLoader=Tdata.DataLoader(testSet,batch_size=1,shuffle=False,
                                   num_workers=1)

    if(hparams.train=='1' and (hparams.cut=='load') and (hparams.continuing=='0')): 
        cut,cut2,means,stds=torch.load(TrainedPath+'/'+NetName+'/cut.py')
    else:
        if hparams.rule=='e':
            try:
                cut={'input':float(hparams.cut)}
                cut2={'input':float(hparams.cut2)}
                if hparams.penalizeAll=='1':
                    raise ValueError('Use --cut tune')
            except:
                if hparams.cut!='tune':
                    raise ValueError('invalid cut parameter')
                #temporary values for tune cut
                cut={'input':1e-5}
                cut2={'input':1000.0}
        if hparams.rule=='z+e':
            try:
                cut={'input':[float(hparams.cutp),float(hparams.cut)]}
                cut2={'input':[float(hparams.cutp2),float(hparams.cut2)]}
            except:
                if hparams.cut!='tune' and hparams.cut!='load':
                    raise ValueError('invalid cut parameter')
                #temporary values for tune cut
                cut={'input':[1e-5,1e-5]}
                cut2={'input':[1000.0,1000.0]}
        
    if(hparams.train=='1' and (hparams.cut=='tune') and (hparams.continuing=='0')): 
        tprint("Cut tuning started")
        #train standard DNN (without heatmap loss) to get standard heatmap values range
        net=ISNetLightning.ISNetLgt(architecture=hparams.backbone,
                                       dropout=(hparams.dropout=='1'),
                                       multiLabel=False,
                                       pretrained=(hparams.pretrained=='1'),classes=int(hparams.classes),
                                       heat=(hparams.heat=='1'),e=float(hparams.e),
                                       Zb=(hparams.Zb=='1'),
                                       LR=float(hparams.lr),optim='SGD',
                                       A=float(hparams.A),B=float(hparams.B),d=float(hparams.d),
                                       E=float(hparams.Ea),
                                       selective=(hparams.selective=='1'),
                                       highest=(hparams.highest=='1'),
                                       rule=hparams.rule,
                                       multiple=(hparams.multiple=='1'),
                                       cut=cut,cut2=cut2,
                                       detach=(hparams.detach=='1'),
                                       momentum=float(hparams.momentum),
                                       penalizeAll=(hparams.penalizeAll=='1'),
                                       dLoss=float(hparams.dLoss), 
                                       randomLogit=(hparams.random=='1'),
                                       alternativeForeground=hparams.alternativeForeground)
        net.initTuneCut(epochs=int(hparams.tuneCutEpochs))
        trainer=pl.Trainer(precision=precision,
                           callbacks=[EpochPrintCallback()],
                           enable_progress_bar=False,
                           gradient_clip_val=float(hparams.clip),
                           accelerator=hparams.accelerator,devices=device,
                           max_epochs=int(hparams.tuneCutEpochs),
                           strategy=hparams.strategy if hparams.strategy else 'auto',
                           num_nodes=int(hparams.nodes),
                           logger=False,
                           deterministic='warn')
        trainer.fit(net,trainingLoader,validatingLoader)
        cut,cut2,means,stds=net.returnCut()
        #erase trained network
        del net
        del trainer
        tprint(f"Cut tuning finished | cut={cut} | cut2={cut2} | mean={means} | std={stds}")
        os.makedirs(TrainedPath+'/'+NetName, exist_ok=True)
        torch.save((cut,cut2,means,stds),TrainedPath+'/'+NetName+'/cut.py')
        
    
        
    net=ISNetLightning.ISNetLgt(architecture=hparams.backbone,
                                  dropout=(hparams.dropout=='1'),
                                  multiLabel=False,
                                   pretrained=(hparams.pretrained=='1'),classes=int(hparams.classes),
                                   heat=(hparams.heat=='1'),e=float(hparams.e),
                                   Zb=(hparams.Zb=='1'),
                                   LR=float(hparams.lr),P=parse_P(hparams.P),optim='SGD',
                                   A=float(hparams.A),B=float(hparams.B),d=float(hparams.d),
                                   E=float(hparams.Ea),
                                   selective=(hparams.selective=='1'),
                                   highest=(hparams.highest=='1'),
                                   rule=hparams.rule,
                                   multiple=(hparams.multiple=='1'), 
                                   cut=cut,cut2=cut2,
                                   detach=(hparams.detach=='1'),
                                   momentum=float(hparams.momentum),
                                   penalizeAll=(hparams.penalizeAll=='1'),
                                   dLoss=float(hparams.dLoss), 
                                   randomLogit=(hparams.random=='1'),
                                   alternativeForeground=hparams.alternativeForeground)
    
    if (not os. path. exists(TrainedPath+'/'+NetName)):
        os.makedirs(TrainedPath+'/'+NetName, exist_ok=True)
        
    checkpoint_callback = ModelCheckpoint(dirpath=TrainedPath+NetName+'/',
                                          filename=NetName+'{epoch}-{step}',
                                          monitor='val_iidLoss',
                                          verbose=True,
                                          save_top_k=1,
                                          mode='min',
                                          every_n_epochs=1,
                                          save_on_train_epoch_end=False,
                                          auto_insert_metric_name=False,
                                          save_weights_only=False,
                                          save_last=True
                                          )
    
    tb_logger=pl_loggers.TensorBoardLogger(save_dir='Logs/'+NetName+'/')
    if not os.path.exists('Logs/'+NetName+'/'):
        os.makedirs('Logs/'+NetName+'/', exist_ok=True)
        
    
    # continuing=1: resume full trainer state (epoch/optimizer/scheduler)
    # from ckpt_path. If --checkpoint is omitted, fall back to
    # models/<name>/last.ckpt so users can pass a concrete run name.
    if hparams.continuing == '1' and hparams.train == '1':
        resume_checkpoint = hparams.checkpoint
        if resume_checkpoint is None:
            resume_checkpoint = os.path.join(TrainedPath, hparams.name, 'last.ckpt')
    else:
        resume_checkpoint = None

    # checkpoint here is used for warm-start or test-only loading.
    checkpoint = hparams.checkpoint
        
    if(hparams.train=='1'):
        trainer=pl.Trainer(precision=precision,
                           callbacks=[checkpoint_callback, EpochPrintCallback()],
                           enable_progress_bar=False,
                           gradient_clip_val=float(hparams.clip),
                           accelerator=hparams.accelerator,devices=device,
                           max_epochs=int(hparams.epochs),
                           strategy=hparams.strategy if hparams.strategy else 'auto',
                           num_nodes=int(hparams.nodes),
                           logger=tb_logger,
                           deterministic='warn'
                          )

        if (findLr):
            trainer.tune(net,trainingLoader,validatingLoader)
            
        if resume_checkpoint is not None:
            if not os.path.exists(resume_checkpoint):
                raise FileNotFoundError(
                    f"Resume checkpoint not found: {resume_checkpoint}. "
                    "Pass --checkpoint <path/to/last.ckpt> or adjust --name."
                )
            del net
            net=ISNetLightning.ISNetLgt.load_from_checkpoint(resume_checkpoint)
            net.heat=(hparams.heat=='1')
            tprint(f"Resuming from checkpoint: {resume_checkpoint} | cut={net.cut} | cut2={net.cut2}")
            trainer.fit(net,trainingLoader,validatingLoader,ckpt_path=resume_checkpoint)
        else:
            if checkpoint is not None:
                if not os.path.exists(checkpoint):
                    raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
                del net
                net=ISNetLightning.ISNetLgt.load_from_checkpoint(checkpoint)
                net.heat=(hparams.heat=='1')
                tprint(f"Loaded checkpoint | cut={net.cut} | cut2={net.cut2}")

            trainer.fit(net,trainingLoader,validatingLoader)
    else:
        trainer=pl.Trainer(precision=precision,accelerator=hparams.accelerator,devices=device,
                           enable_progress_bar=False,
                           strategy=hparams.strategy if hparams.strategy else 'auto',num_nodes=1,
                           )
        if checkpoint is None:
            raise ValueError("--checkpoint is required when --train 0")
        net=ISNetLightning.ISNetLgt.load_from_checkpoint(checkpoint)

    # 加载 best checkpoint
    if hparams.train == '1' and checkpoint_callback.best_model_path:
        tprint(f"Loading best model: {checkpoint_callback.best_model_path}")
        net = ISNetLightning.ISNetLgt.load_from_checkpoint(
            checkpoint_callback.best_model_path
        )

    #test:
    net.eval()
    net.heat=False

    test_trainer = pl.Trainer(precision=precision, accelerator=hparams.accelerator,
                              devices=device, enable_progress_bar=False,
                              strategy=hparams.strategy if hparams.strategy else 'auto',
                              num_nodes=1, logger=False)

    def run_test(name, bias_flag, confounding_flag=False):
        tprint(f"Testing: {name}")
        ts = MNISTDatset('test', masks=False, bias=bias_flag, confounding=confounding_flag)
        tl = Tdata.DataLoader(ts, batch_size=4, shuffle=False, num_workers=1)
        test_trainer.test(net, dataloaders=tl, verbose=False)
        pred, labels = net.TestResults
        pred, labels = torch.nan_to_num(pred).float(), labels.float()
        acc = SLE.Acc(pred, labels)
        pred_labels = pred.argmax(dim=1).cpu().numpy()
        true_labels = labels.cpu().numpy()
        maf1 = f1_score(true_labels, pred_labels, average='macro')
        tprint(f"{name} | Acc={acc:.4f} | MAF1={maf1:.4f}")

    if bias:
        run_test(f"{NetName} Biased", bias_flag=True)
    run_test(f"{NetName} Unbiased", bias_flag=False)
    run_test(f"{NetName} Confounding", bias_flag=True, confounding_flag=True)


if __name__ == '__main__':
    parser=ArgumentParser()
    parser.add_argument('--train', default='1')
    parser.add_argument('--accelerator', default='gpu')
    parser.add_argument('--local_rank', default=None)
    parser.add_argument('--devices', default='1')
    parser.add_argument('--nodes', default=1)
    parser.add_argument('--load', default=None)
    parser.add_argument('--epochs', default=100)
    parser.add_argument('--strategy', default=None)
    parser.add_argument('--batch', default=128)
    parser.add_argument('--LrFinder', default=None)
    parser.add_argument('--name', default='ISNetMNIST')
    parser.add_argument('--continuing', default='0')
    parser.add_argument('--checkpoint', default=None)
    parser.add_argument('--bias', default='1')
    parser.add_argument('--workers', default='4')
    parser.add_argument('--lr', default='1e-2')

    parser.add_argument('--heat', default='1')
    parser.add_argument('--P', default='0.7')
    parser.add_argument('--cut', default='1')
    parser.add_argument('--cut2', default='25')
    parser.add_argument('--A', default='1')
    parser.add_argument('--B', default='3')
    parser.add_argument('--Ea', default='1')
    parser.add_argument('--d', default='0.9')
    parser.add_argument('--e', default='1e-2')
    parser.add_argument('--clip', default='1.0')
    parser.add_argument('--Zb', default='1')
    
    parser.add_argument('--selective', default='1')
    parser.add_argument('--highest', default='1')
    parser.add_argument('--rule', default='e')
    parser.add_argument('--random', default='0')
    
    parser.add_argument('--precision', default='32')
    parser.add_argument('--tuneCutEpochs', default='5')
    parser.add_argument('--multiple', default='0')
    parser.add_argument('--norm', default='1')
    parser.add_argument('--detach', default='1')
    parser.add_argument('--momentum', default='0.9')
    parser.add_argument('--alternativeForeground', default='L2')
    
    parser.add_argument('--backbone', default='resnet18')
    parser.add_argument('--dropout', default='0')
    parser.add_argument('--penalizeAll', default='0')
    parser.add_argument('--dLoss', default='0.8')
    parser.add_argument('--classes', default='10')
    parser.add_argument('--pretrained', default='0')
    
    
    args=parser.parse_args()

    main(args)