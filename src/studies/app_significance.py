"""Is the DNN+MDN predictor significantly better than climatology?

Per-cell test NLL for the best predictor (DNN 32-16, K=13) and the best
climatology (12 months, K=3), then a paired bootstrap CLUSTERED ON ZONE,
because cells in the same zone are not independent.
"""
import sys, pathlib, os
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
import config as C

NB=24; ET=np.load(C.OUT/"app_target_edges.npy"); LE=np.log(ET); MID=(LE[:-1]+LE[1:])/2
CACHE=C.OUT/"app_percell_nll.parquet"
D=pd.read_parquet(C.OUT/"app_features.parquet")
TC=[f"t{j}" for j in range(NB)]
BC=[f"b{j}" for j in range(10)]; LAGS=(1,2,3,4)
FE=([f"o{c}_l{L}" for L in LAGS for c in BC]+[f"olgn_l{L}" for L in LAGS]
   +[f"ohas_l{L}" for L in LAGS]
   +[f"n{c}_l{L}" for L in LAGS for c in BC]+[f"nlgn_l{L}" for L in LAGS]
   +[f"nhas_l{L}" for L in LAGS]+["hour","dt"])
CA=pd.read_parquet(C.OUT/"app_cells.parquet")[["zone","date","hour","mu","sigma","n"]]
CA["date"]=pd.to_datetime(CA.date); CA["dt"]=C.day_type(CA.date.dt.dayofweek.values)
mo=CA.date.dt.strftime("%Y-%m")
CLIM=(CA[mo.isin(C.TRAIN_MONTHS)&(CA.n>=20)].groupby(["zone","hour","dt"],as_index=False)
      .agg(mu_c=("mu","mean"),sd_c=("sigma","mean")))
D=D.merge(CLIM,on=["zone","hour","dt"],how="left")
CNT=D[TC].values.astype(float)
D=D[D.target & D.mu_c.notna()].reset_index(drop=True); CNT=D[TC].values.astype(float)
D=D[CNT.sum(1)>=12].reset_index(drop=True); CNT=D[TC].values.astype(float)
X=D[FE].astype("float64").fillna(0.0).values
tr=(D.split=="train").values; te=(D.split=="test").values
mX,sX=X[tr].mean(0),X[tr].std(0)+1e-9; Z=(X-mX)/sX
MUC,SDC=D.mu_c.values,np.maximum(D.sd_c.values,1e-3); NF=Z.shape[1]

if not CACHE.exists():
    K=13; HID=(32,16); NOUT=3*K
    def shp():
        d=[NF]+list(HID)+[NOUT]; return [(d[i],d[i+1]) for i in range(len(d)-1)]
    def unpack(th):
        o=[];i=0
        for a,b in shp():
            W=th[i:i+a*b].reshape(a,b);i+=a*b; bb=th[i:i+b];i+=b; o.append((W,bb))
        return o
    def fwd(th,Zi):
        A=[Zi]
        for j,(W,b) in enumerate(unpack(th)):
            z=A[-1]@W+b; A.append(np.tanh(z) if j<len(HID) else z)
        return A[-1],A
    def binprobs(O,idx):
        lw=O[:,:K]; lw=lw-lw.max(1,keepdims=True); w=np.exp(lw); w/=w.sum(1,keepdims=True)
        mu=MUC[idx][:,None]+O[:,K:2*K]; sd=SDC[idx][:,None]*np.exp(np.clip(O[:,2*K:],-3,3))
        Fs=norm.cdf(LE[None,None,:],mu[:,:,None],sd[:,:,None])
        praw=np.maximum((w[:,:,None]*np.diff(Fs,axis=2)).sum(1),1e-12)
        return praw/praw.sum(1,keepdims=True),w,mu,sd,Fs,praw,praw.sum(1,keepdims=True)
    def obj(th,idx,lam):
        Zi=Z[idx]; O,A=fwd(th,Zi); pn,w,mu,sd,Fs,praw,S=binprobs(O,idx)
        C_=CNT[idx]; T=C_.sum(); N=C_.sum(1,keepdims=True); G=(-C_/praw+N/S)/T
        dens=np.diff(Fs,axis=2); comp=(G[:,None,:]*dens).sum(2)
        dlw=w*(comp-(w*comp).sum(1,keepdims=True))
        zs=(LE[None,None,:]-mu[:,:,None])/sd[:,:,None]; phi=norm.pdf(zs)
        dmu=w*(G[:,None,:]*np.diff(-phi/sd[:,:,None],axis=2)).sum(2)
        dsd=w*(G[:,None,:]*np.diff(-phi*zs/sd[:,:,None],axis=2)).sum(2)*sd
        dO=np.concatenate([dlw,dmu,dsd],axis=1)
        lay=unpack(th); gs=[]; dl=dO
        for j in range(len(lay)-1,-1,-1):
            W,_=lay[j]; gs.append((A[j].T@dl,dl.sum(0)))
            if j>0: dl=(dl@W.T)*(1-A[j]**2)
        g=np.concatenate([np.concatenate([a.ravel(),b]) for a,b in reversed(gs)])
        return -(C_*np.log(pn)).sum()/T+lam*np.sum(th**2), g+2*lam*th
    itr=np.where(tr)[0]; npar=sum(a*b+b for a,b in shp())
    th=np.random.default_rng(0).normal(0,.05,npar)
    import time; t0=time.time()
    for _ in range(30):
        r=minimize(obj,th,args=(itr,1e-5),jac=True,method="L-BFGS-B",options=dict(maxiter=40))
        if np.allclose(r.x,th,atol=1e-9): break
        th=r.x
        if time.time()-t0>130: break
    ite=np.where(te)[0]
    O,_=fwd(th,Z[ite]); P=binprobs(O,ite)[0]
    pred=-(CNT[ite]*np.log(P)).sum(1)
    # climatology K=3, 12 months
    def fit_binned(h,K2,iters=400):
        if K2==1:
            mu=(h*MID).sum()/h.sum(); return np.array([1.]),np.array([mu]),np.array([max(np.sqrt((h*(MID-mu)**2).sum()/h.sum()),.02)])
        w=np.full(K2,1./K2); cw=np.cumsum(h)/h.sum()
        mu=np.interp(np.linspace(.1,.9,K2),cw,MID)
        m0=(h*MID).sum()/h.sum(); sd=np.full(K2,max(np.sqrt((h*(MID-m0)**2).sum()/h.sum()),.05))
        for _ in range(iters):
            rr=w*norm.pdf(MID[:,None],mu,sd); rr/=np.maximum(rr.sum(1,keepdims=True),1e-300)
            rw=rr*h[:,None]; nk=np.maximum(rw.sum(0),1e-9)
            w=nk/nk.sum(); mu=(rw*MID[:,None]).sum(0)/nk
            sd=np.maximum(np.sqrt((rw*(MID[:,None]-mu)**2).sum(0)/nk),.02)
        return w,mu,sd
    def bp(w,mu,sd):
        F=norm.cdf(LE[None,:],mu[:,None],sd[:,None])
        p=(w[:,None]*np.diff(F,axis=1)).sum(0); return np.maximum(p,1e-12)/max(p.sum(),1e-12)
    istr=D.split.isin(["train","val"]).values
    H={}
    for k,row in zip(zip(D.zone[istr],D.dow[istr],D.hour[istr]),CNT[istr]): H[k]=H.get(k,0)+row
    H2={}
    for (z,dw,h_),v in H.items(): H2[(z,h_)]=H2.get((z,h_),0)+v
    HG=sum(H.values())
    P1={k:bp(*fit_binned(v,3)) for k,v in H.items() if v.sum()>=200}
    P2={k:bp(*fit_binned(v,3)) for k,v in H2.items() if v.sum()>=200}
    PG=bp(*fit_binned(HG,3))
    clim=[]
    for (z,dw,h_),c in zip(zip(D.zone[te],D.dow[te],D.hour[te]),CNT[te]):
        p=P1.get((z,dw,h_))
        if p is None: p=P2.get((z,h_))
        if p is None: p=PG
        clim.append(-(c*np.log(p)).sum())
    pd.DataFrame(dict(zone=D.zone[te].values,n=CNT[te].sum(1),
                      pred=pred,clim=np.array(clim))).to_parquet(CACHE,index=False)
S=pd.read_parquet(CACHE)
T=S.n.sum()
print(f"{len(S):,} test cells, {int(T):,} trips, {S.zone.nunique()} zones\n")
print(f"  DNN+MDN K=13  {S.pred.sum()/T:.4f}")
print(f"  climatology   {S.clim.sum()/T:.4f}")
d=(S.clim.sum()-S.pred.sum())/T
print(f"  gap           {d:+.4f} nats in favour of the predictor\n")
print(f"cells where the predictor wins: {100*(S.pred<S.clim).mean():.1f}%")
rng=np.random.default_rng(0); zs=S.zone.unique(); g={z:S[S.zone==z] for z in zs}
bs=[]
for _ in range(2000):
    pick=rng.choice(zs,len(zs),replace=True)
    sub=pd.concat([g[z] for z in pick])
    bs.append((sub.clim.sum()-sub.pred.sum())/sub.n.sum())
bs=np.array(bs)
lo,hi=np.percentile(bs,[2.5,97.5])
print(f"cluster bootstrap over zones (2,000 draws):")
print(f"  gap 95% CI  [{lo:+.4f}, {hi:+.4f}]")
print(f"  draws favouring the predictor: {100*(bs>0).mean():.1f}%")
