import numpy as np, torch, sys, time, random
from ballnet.model import BallNet, loss_fn
def train(npz, out, epochs=6, bs=32, lr=2e-3, device='cpu', limit_minutes=None):
    d=np.load(npz,allow_pickle=True); X=torch.from_numpy(d['X']); Y=torch.from_numpy(d['Y']).float()/255
    n=len(X); idx=list(range(n)); net=BallNet().to(device); opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=lr,total_steps=epochs*((n+bs-1)//bs))
    t0=time.time()
    for ep in range(epochs):
        random.shuffle(idx); tot=0
        for i in range(0,n,bs):
            b=idx[i:i+bs]; x=X[b].float().to(device); y=Y[b].to(device)
            if random.random()<0.5: x=x.flip(-1); y=y.flip(-1)
            # brightness jitter per sample
            x=(x*torch.empty(len(b),1,1,1,device=device).uniform_(0.8,1.2)).clamp(0,255)
            l=loss_fn(net(x),y); opt.zero_grad(); l.backward(); opt.step(); sched.step(); tot+=l.item()*len(b)
            if limit_minutes and time.time()-t0>limit_minutes*60: break
        print(f'epoch {ep+1}: loss {tot/n:.4f}  ({time.time()-t0:.0f}s)',flush=True)
        torch.save(net.state_dict(),out)
        if limit_minutes and time.time()-t0>limit_minutes*60: break
    return net
if __name__=="__main__":
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    train(sys.argv[1],sys.argv[2],epochs=int(sys.argv[3]) if len(sys.argv)>3 else 6, limit_minutes=float(sys.argv[4]) if len(sys.argv)>4 else None, device=dev)
