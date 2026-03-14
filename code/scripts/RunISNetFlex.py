import torch
import numpy as np
torch.serialization.add_safe_globals([np._core.multiarray.scalar, np.dtype, type(np.dtype(np.float64))])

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
import numpy as np
import matplotlib
import math
import warnings
from utils import SingleLabelEval as SLE
import pytorch_lightning as pl
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.callbacks import ModelCheckpoint, TQDMProgressBar, Callback
import h5py
from argparse import ArgumentParser
import torch.utils.data as Tdata
import glob


import sys
# 无缓冲输出，使进度条在非 TTY 环境下也能及时刷新
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(line_buffering=True)
from utils import locations
sys.path.append(locations.ISNet)
TrainedPath=locations.TrainedPath

from lightning import ISNetFlexLightning as ISNetLightning

os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True)


class EpochProgressCallback(Callback):
    """每 epoch 结束时打印明文进度，便于在重定向输出时监控（tqdm 的 \\r 在文件中不更新）"""
    def on_train_epoch_end(self, trainer, pl_module):
        epoch = trainer.current_epoch
        total = trainer.max_epochs
        print(f"\n[进度] Epoch {epoch+1}/{total} 完成", flush=True)


        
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
        # Fix ResNet/DenseNet dimension issues by upsampling to 32x32
        import torch.nn.functional as F
        image=torch.from_numpy(self.dataset['images'][idx])
        # Handle both grayscale and color images
        if image.dim() == 2:  # Grayscale (H, W)
            image = image.unsqueeze(0).repeat(3, 1, 1)
        image = F.interpolate(image.unsqueeze(0), size=(32, 32), mode="bilinear", align_corners=False).squeeze(0)
        # else: already (C, H, W) format

        if self.masks:
            mask=torch.from_numpy(self.dataset['masks'][idx])
            if mask.dim() == 2:
                mask = mask.unsqueeze(0).repeat(3, 1, 1)
                mask = F.interpolate(mask.unsqueeze(0), size=(32, 32), mode="nearest").squeeze(0)
        label=torch.tensor(self.dataset['labels'][idx]).long()
        if self.masks:
            return image,mask,label
        else:
            return image,label
    

def main(hparams):
    #unbiased ISNet
    
    NetName=hparams.name   
    print(NetName)
    batch,device,findLr,heat,bias=InterpretArgs(hparams)
    strategy = hparams.strategy if hparams.strategy else 'auto'

    trainSet=MNISTDatset('train',masks=True,bias=bias)
    testSet=MNISTDatset('test',masks=True,bias=bias)
    valSet=MNISTDatset('val',masks=True,bias=bias)
    
    precision=32
    
    trainingLoader=Tdata.DataLoader(trainSet,batch_size=batch,shuffle=True,
                                    num_workers=int(hparams.workers))
    validatingLoader=Tdata.DataLoader(valSet,batch_size=batch,shuffle=False,
                                      num_workers=int(hparams.workers))
    testingLoader=Tdata.DataLoader(testSet,batch_size=1,shuffle=False,
                                   num_workers=1)

    if(hparams.train=='1' and (hparams.cut=='load') and (hparams.continuing=='0')): 
        cut,cut2,means,stds=torch.load(TrainedPath+'/'+NetName+'/cut.py')
    else:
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
        
        
    if(hparams.train=='1' and (hparams.cut=='tune') and (hparams.continuing=='0')): 
        print('Cut tunning started')
        #train standard DNN (without heatmap loss) to get standard heatmap values range
        net=ISNetLightning.ISNetFlexLgt(architecture=hparams.backbone,
                                       dropout=(hparams.dropout=='1'),
                                       pretrained=False,classes=10,
                                       heat=(hparams.heat=='1'),e=float(hparams.e),
                                       Zb=(hparams.Zb=='1'),
                                       LR=float(hparams.lr),WD=float(hparams.WD),optim='SGD',
                                       A=float(hparams.A),B=float(hparams.B),d=float(hparams.d),
                                       E=float(hparams.Ea),
                                       selective=(hparams.selective=='1'),
                                       multiple=(hparams.multiple=='1'),
                                       cut=cut,cut2=cut2,
                                       momentum=float(hparams.momentum),
                                       HiddenLayerPenalization=(hparams.penalizeAll=='1'),
                                       dLoss=float(hparams.dLoss), 
                                       randomLogit=(hparams.random=='1'),
                                       alternativeForeground=hparams.alternativeForeground,
                                       clip=float(hparams.clip),
                                       selectiveEps=float(hparams.selectiveEps))
        net.initTuneCut(epochs=int(hparams.tuneCutEpochs))
        trainer=pl.Trainer(precision=precision,callbacks=[TQDMProgressBar(refresh_rate=1)],
                           accelerator=hparams.accelerator,devices=device,
                           max_epochs=int(hparams.tuneCutEpochs),
                           strategy=strategy,
                           num_nodes=int(hparams.nodes),
                           logger=False,
                           deterministic=True,
                           enable_progress_bar=True)
        trainer.fit(net,trainingLoader,validatingLoader)
        cut,cut2,means,stds=net.returnCut()
        #erase trained network
        del net
        del trainer
        print('cut values: ',cut)
        print('cut2 values: ',cut2)
        print('heatmaps sum mean value: ',means)
        print('heatmaps sum std value: ',stds)
        print('Cut tunning finished')
        os.makedirs(TrainedPath+'/'+NetName, exist_ok=True)
        torch.save((cut,cut2,means,stds),TrainedPath+'/'+NetName+'/cut.py')
        
    
        
    net=ISNetLightning.ISNetFlexLgt(architecture=hparams.backbone,
                                    dropout=(hparams.dropout=='1'),
                                    pretrained=False,classes=10,
                                    heat=(hparams.heat=='1'),e=float(hparams.e),
                                    Zb=(hparams.Zb=='1'),
                                    LR=float(hparams.lr),P=float(hparams.P),WD=float(hparams.WD),optim='SGD',
                                    A=float(hparams.A),B=float(hparams.B),d=float(hparams.d),
                                    E=float(hparams.Ea),
                                    selective=(hparams.selective=='1'),
                                    multiple=(hparams.multiple=='1'),
                                    cut=cut,cut2=cut2,
                                    momentum=float(hparams.momentum),
                                    HiddenLayerPenalization=(hparams.penalizeAll=='1'),
                                    dLoss=float(hparams.dLoss), 
                                    randomLogit=(hparams.random=='1'),
                                    alternativeForeground=hparams.alternativeForeground,
                                    clip=float(hparams.clip),
                                    selectiveEps=float(hparams.selectiveEps))
    
    if (not os. path. exists(TrainedPath+'/'+NetName)):
        os.makedirs(TrainedPath+'/'+NetName, exist_ok=True)
        
    checkpoint_callback = ModelCheckpoint(dirpath=TrainedPath+NetName+'/',
                                          filename=NetName+'{epoch}-{step}',
                                          monitor='val_loss_iid_epoch',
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
        
    
    if(hparams.continuing=='1' and hparams.train=='1'):
        ckpt_dir = TrainedPath + NetName + '/'
        # 优先从最新的 last*.ckpt 继续，避免固定 last.ckpt 导致回退到旧版本
        last_candidates = glob.glob(ckpt_dir + 'last*.ckpt')
        checkpoint = max(last_candidates, key=os.path.getmtime) if last_candidates else None
        print('resume checkpoint:', checkpoint)
    else:
        checkpoint=hparams.checkpoint
        
    if(hparams.train=='1'):
        trainer=pl.Trainer(precision=precision,callbacks=[checkpoint_callback, TQDMProgressBar(refresh_rate=1), EpochProgressCallback()],
                           accelerator=hparams.accelerator,devices=device,
                           max_epochs=int(hparams.epochs),strategy=strategy,
                           num_nodes=int(hparams.nodes),
                           logger=tb_logger,
                           deterministic=True,
                           enable_progress_bar=True
                          )

        if (findLr):
            trainer.tune(net,trainingLoader,validatingLoader)
            
        if checkpoint is not None:
            del net
            net=ISNetLightning.ISNetFlexLgt.load_from_checkpoint(checkpoint)
            print('cut is:',net.cut,net.cut2)

        trainer.fit(net,trainingLoader,validatingLoader,ckpt_path=checkpoint)
    else:
        trainer=pl.Trainer(precision=precision,accelerator=hparams.accelerator,devices=device,
                           strategy=strategy,num_nodes=1)
        net=ISNetLightning.ISNetFlexLgt.load_from_checkpoint(checkpoint)

    #test:
    net.eval()
    net.heat=False
    if(bias):
        for i in list(range(5)):
            print('')
        print(NetName+' Test Biased')
        testSet=MNISTDatset('test',masks=False,bias=True)
        testingLoader=Tdata.DataLoader(testSet,batch_size=4,shuffle=False,
                                       num_workers=1)
        if(hparams.train=='1'):
            trainer.test(dataloaders=testingLoader)
        else:
            trainer.test(net,dataloaders=testingLoader)
        pred,labels=net.TestResults
        pred,labels=torch.nan_to_num(pred).float(),labels.float()
        acc=SLE.Acc(pred,labels)
        print(NetName+' Acc:',acc)
        
        
    for i in list(range(5)):
        print('')
    print(NetName+' Test Unbiased')
    testSet=MNISTDatset('test',masks=False,bias=False)
    testingLoader=Tdata.DataLoader(testSet,batch_size=4,shuffle=False,
                                   num_workers=1)
    if(hparams.train=='1'):
        trainer.test(dataloaders=testingLoader)
    else:
        trainer.test(net,dataloaders=testingLoader)
    pred,labels=net.TestResults
    pred,labels=torch.nan_to_num(pred).float(),labels.float()
    acc=SLE.Acc(pred,labels)
    print(NetName+' Acc:',acc)
    
    
    for i in list(range(5)):
        print('')
    print(NetName+' Test Confounding')
    testSet=MNISTDatset('test',masks=False,bias=True,confounding=True)
    testingLoader=Tdata.DataLoader(testSet,batch_size=4,shuffle=False,
                                   num_workers=1)
    if(hparams.train=='1'):
        trainer.test(dataloaders=testingLoader)
    else:
        trainer.test(net,dataloaders=testingLoader)
    pred,labels=net.TestResults
    pred,labels=torch.nan_to_num(pred).float(),labels.float()
    acc=SLE.Acc(pred,labels)
    print(NetName+' Acc:',acc)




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
    parser.add_argument('--B', default='1')
    parser.add_argument('--Ea', default='1')
    parser.add_argument('--d', default='0.9')
    parser.add_argument('--e', default='1e-2')
    parser.add_argument('--clip', default='1.0')
    parser.add_argument('--Zb', default='1')
    
    parser.add_argument('--selective', default='1')
    parser.add_argument('--highest', default='1')
    parser.add_argument('--random', default='0')
    
    parser.add_argument('--tuneCutEpochs', default='5')
    parser.add_argument('--multiple', default='0')
    parser.add_argument('--norm', default='1')
    parser.add_argument('--detach', default='1')
    parser.add_argument('--momentum', default='0.9')
    parser.add_argument('--alternativeForeground', default='L2')
    parser.add_argument('--selectiveEps', default='0.01')
    
    parser.add_argument('--backbone', default='resnet18')
    parser.add_argument('--dropout', default='0')
    parser.add_argument('--WD', default='0', help='Weight decay (e.g. 1e-4, 5e-4) to reduce overfitting')
    parser.add_argument('--penalizeAll', default='0')
    parser.add_argument('--dLoss', default='0.8')
    
    
    args=parser.parse_args()

    main(args)