"""Build training crops: 3 consecutive frames (9 channels) around a frame, 96x96, with a heatmap target."""
import bisect, cv2, json, numpy as np, sys, random
S=96
def ball_px(y):  # rough ball diameter in pixels at image row y (from the court map: ~5 px far, ~18 px near)
    return float(np.interp(y,[300,1080],[5,19]))
def build(video, t0, t1, labels, cands, out, neg_per=2, hard_per=2, unl_every=6, seed=0):
    rnd=random.Random(seed)
    cap=cv2.VideoCapture(video); cap.set(cv2.CAP_PROP_POS_MSEC,t0*1000)
    buf=[]; X=[]; Y=[]; meta=[]
    candt={round(x['t'],3):x['c'] for x in cands}
    lt=sorted(labels.keys()); 
    def crop(stack,cx,cy):
        x0=int(round(cx-S/2)); y0=int(round(cy-S/2))
        x0=min(max(0,x0),stack.shape[1]-S); y0=min(max(0,y0),stack.shape[0]-S)
        return stack[y0:y0+S,x0:x0+S], x0, y0
    fi=0
    while True:
        ok,f=cap.read()
        if not ok: break
        t=round(cap.get(cv2.CAP_PROP_POS_MSEC)/1000,4)
        if t>t1: break
        buf=(buf+[(t,f)])[-3:]
        if len(buf)<3: continue
        tm,fm=buf[1]
        j=bisect.bisect_left(lt,tm-0.004)  # nearest label within 4 ms (decoders round timestamps differently)
        lab=labels[lt[j]] if j<len(lt) and abs(lt[j]-tm)<=0.004 else None
        stack=None
        def get():
            return np.concatenate([b[1] for b in buf],axis=2)
        jobs=[]
        if lab:
            bx,by=lab[0],lab[1]
            jobs.append(('pos',bx+rnd.uniform(-30,30),by+rnd.uniform(-30,30)))
            for _ in range(hard_per):
                cs=[c for c in candt.get(round(tm,3),[]) if np.hypot(c[0]-bx,c[1]-by)>30]
                if cs: c=rnd.choice(cs); jobs.append(('hard',c[0]+rnd.uniform(-20,20),c[1]+rnd.uniform(-20,20)))
            for _ in range(neg_per): jobs.append(('rand',rnd.uniform(100,1820),rnd.uniform(200,1040)))
        elif fi%unl_every==0:
            cs=candt.get(round(tm,3),[])
            if cs: c=rnd.choice(cs); jobs.append(('unl',c[0]+rnd.uniform(-20,20),c[1]+rnd.uniform(-20,20)))
        if jobs:
            stack=get()
            for kind,cx,cy in jobs:
                im,x0,y0=crop(stack,cx,cy)
                hm=np.zeros((S,S),np.float32)
                if lab:
                    bx,by=lab[0]-x0,lab[1]-y0
                    if 0<=bx<S and 0<=by<S:
                        sg=max(1.5,ball_px(lab[1])/4); yy,xx=np.mgrid[0:S,0:S]
                        hm=np.exp(-((xx-bx)**2+(yy-by)**2)/(2*sg*sg)).astype(np.float32)
                if kind=='unl': hm=None  # unknown frame: only use if the model later agrees; skip for now
                if hm is None: continue
                X.append(im.transpose(2,0,1).copy()); Y.append((hm*255).astype(np.uint8)); meta.append((tm,kind,x0,y0))
        fi+=1
    X=np.stack(X); Y=np.stack(Y)
    np.savez(out,X=X,Y=Y,meta=np.array(meta,dtype=object))
    print(out,X.shape,'positives',sum(1 for m in meta if m[1]=='pos'))
def load_json(p):
    import gzip
    with (gzip.open(p, 'rt') if p.endswith('.gz') else open(p)) as f:
        return json.load(f)
if __name__=="__main__":
    video,t0,t1,labf,candf,out=sys.argv[1:7]
    lab={float(k):v for k,v in load_json(labf).items()}
    build(video,float(t0),float(t1),lab,load_json(candf),out)
