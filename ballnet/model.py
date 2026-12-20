"""Small fully-convolutional ball detector: 3 frames in (9 channels), a heatmap of where the ball is out.
Works on any image size, so it trains on 96x96 crops and runs on the whole court."""
import torch, torch.nn as nn, torch.nn.functional as F
def cb(i,o,d=1): return nn.Sequential(nn.Conv2d(i,o,3,padding=d,dilation=d),nn.BatchNorm2d(o),nn.ReLU(inplace=True))
class BallNet(nn.Module):
    def __init__(s,w=24):
        super().__init__()
        s.e1=nn.Sequential(cb(9,w),cb(w,w))
        s.e2=nn.Sequential(cb(w,2*w),cb(2*w,2*w,2),cb(2*w,2*w,4))
        s.e3=nn.Sequential(cb(2*w,2*w),cb(2*w,2*w,2),cb(2*w,2*w,4))
        s.d2=cb(4*w,2*w); s.d1=nn.Sequential(cb(3*w,w),nn.Conv2d(w,1,1))
    def forward(s,x):
        x=x/255.0
        a=s.e1(x); b=s.e2(F.max_pool2d(a,2)); c=s.e3(F.max_pool2d(b,2))
        u=F.interpolate(c,size=b.shape[-2:],mode='bilinear',align_corners=False); u=s.d2(torch.cat([u,b],1))
        u=F.interpolate(u,size=a.shape[-2:],mode='bilinear',align_corners=False)
        return s.d1(torch.cat([u,a],1))[:,0]
def loss_fn(logit, target):
    # focal-style weighting: the ball is a few pixels in a big empty crop
    p=torch.sigmoid(logit); t=target
    pos=t>0.5
    bce=F.binary_cross_entropy_with_logits(logit,t,reduction='none')
    w=torch.where(pos,torch.full_like(t,20.0),(1-t)**4*((p)**2+0.05))
    return (bce*w).sum()/max(1,pos.sum().item()+1)
