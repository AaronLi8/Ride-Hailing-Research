"""Cells where the DNN+MDN (K=5) beats 9-month climatology (K=5) by the most.
Trains once, caches theta, then writes per-cell NLL for both methods."""
import sys, pathlib, time, os
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
import config as C

K=5; HID=(32,16); NB=24
ET=np.load(C.OUT/"app_target_edges.npy"); LE=np.log(ET); MID=(LE[:-1]+LE[1:])/2
TH=C.OUT/"app_k5_theta.npy"; OUT=C.OUT/"app_k5_percell.parquet"
D=pd.read_parquet(C.OUT/"app_features.parquet")
TC=[f"t{j}" for j in range(NB)]; BC=[f"b{j}" for j in range(10)]; LAGS=(1,2,3,4)
FE=([f"o{c}_l{L}" for L in LAGS for c in BC]+[f"olgn_l{L}" for L in LAGS]
   +[f"ohas_l{L}" for L in LAGS]+[f"n{c}_l{L}" for L in LAGS for c in BC]
   +[f"nlgn_l{L}" for L in LAGS]+[f"nhas_l{L}" for L in LAGS]+["hour","dt"])
CA=pd.read_parquet(C.OUT/"app_cells.parquet")[["zone","date","hour","mu","sigma","n"]]
CA["date"]=pd.to_datetime(CA.date); CA["dt"]=C.day_type(CA.date.dt.dayofweek.values)
mo=CA.date.dt.strftime("%Y-%m")
CLIM=(CA[mo.isin(C.TRAIN_MONTHS)&(CA.n>=20)].groupby(["zone","hour","dt"],as_index=False)
      .agg(mu_c=("mu","mean"),sd_c=("sigma","mean")))
D=D.merge(CLIM,on=["zone","hour","dt"],how="left")
CNT=D[TC].values.astype(float)
D=D[D.target&D.mu_c.notna()].reset_index(drop=True); CNT=D[TC].values.astype(float)
D=D[CNT.sum(1)>=12].reset_index(drop=True); CNT=D[TC].values.astype(float)
X=D[FE].astype("float64").fillna(0.0).values
tr=(D.split=="train").values; te=(D.split=="test").values
mX,sX=X[tr].mean(0),X[tr].std(0)+1e-9; Z=(X-mX)/sX
MUC,SDC=D.mu_c.values,np.maximum(D.sd_c.values,1e-3); NF=Z.shape[1]; NOUT=3*K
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
def parts(O,idx):
    lw=O[:,:K]; lw=lw-lw.max(1,keepdims=True); w=np.exp(lw); w/=w.sum(1,keepdims=True)
    mu=MUC[idx][:,None]+O[:,K:2*K]; sd=SDC[idx][:,None]*np.exp(np.clip(O[:,2*K:],-3,3))
    return w,mu,sd
def binprobs(O,idx):
    w,mu,sd=parts(O,idx)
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
npar=sum(a*b+b for a,b in shp())
th=np.load(TH) if TH.exists() else np.random.default_rng(0).normal(0,.05,npar)
t0=time.time()
for _ in range(30):
    r=minimize(obj,th,args=(np.where(tr)[0],1e-5),jac=True,method="L-BFGS-B",
               options=dict(maxiter=40))
    if np.allclose(r.x,th,atol=1e-9): break
    th=r.x; np.save(TH,th)
    if time.time()-t0>120: break
np.save(TH,th)
ite=np.where(te)[0]
O,_=fwd(th,Z[ite]); P,w,mu,sd,_,_,_=binprobs(O,ite)
pred=-(CNT[ite]*np.log(P)).sum(1)
# climatology: 9 months (train split only), K=5
def fit_binned(h,K2,iters=400):
    w0=np.full(K2,1./K2); cw=np.cumsum(h)/h.sum()
    m0=(h*MID).sum()/h.sum()
    muv=np.interp(np.linspace(.1,.9,K2),cw,MID)
    sdv=np.full(K2,max(np.sqrt((h*(MID-m0)**2).sum()/h.sum()),.05))
    for _ in range(iters):
        rr=w0*norm.pdf(MID[:,None],muv,sdv); rr/=np.maximum(rr.sum(1,keepdims=True),1e-300)
        rw=rr*h[:,None]; nk=np.maximum(rw.sum(0),1e-9)
        w0=nk/nk.sum(); muv=(rw*MID[:,None]).sum(0)/nk
        sdv=np.maximum(np.sqrt((rw*(MID[:,None]-muv)**2).sum(0)/nk),.02)
    return w0,muv,sdv
def bp(w0,muv,sdv):
    F=norm.cdf(LE[None,:],muv[:,None],sdv[:,None])
    p=(w0[:,None]*np.diff(F,axis=1)).sum(0); return np.maximum(p,1e-12)/max(p.sum(),1e-12)
istr=(D.split=="train").values
H={}
for k,row in zip(zip(D.zone[istr],D.dow[istr],D.hour[istr]),CNT[istr]): H[k]=H.get(k,0)+row
H2={}
for (z,dw,h_),v in H.items(): H2[(z,h_)]=H2.get((z,h_),0)+v
HG=sum(H.values())
F1={k:fit_binned(v,K) for k,v in H.items() if v.sum()>=200}
F2={k:fit_binned(v,K) for k,v in H2.items() if v.sum()>=200}
FG=fit_binned(HG,K)
rows=[]
for i,(z,dw,h_) in enumerate(zip(D.zone[te],D.dow[te],D.hour[te])):
    f=F1.get((z,dw,h_))
    if f is None: f=F2.get((z,h_))
    if f is None: f=FG
    c=CNT[ite][i]
    rows.append(dict(zone=int(z),date=str(D.date[te].iloc[i])[:10],hour=int(h_),
        n=c.sum(), pred=pred[i], clim=-(c*np.log(bp(*f))).sum(),
        cw="|".join(f"{x:.6f}" for x in f[0]), cmu="|".join(f"{x:.6f}" for x in f[1]),
        csd="|".join(f"{x:.6f}" for x in f[2]),
        pw="|".join(f"{x:.6f}" for x in w[i]), pmu="|".join(f"{x:.6f}" for x in mu[i]),
        psd="|".join(f"{x:.6f}" for x in sd[i])))
R=pd.DataFrame(rows); R["gap"]=(R.clim-R.pred)/R.n
R.to_parquet(OUT,index=False)
T=R.n.sum()
print(f"K=5  DNN {R.pred.sum()/T:.4f}   clim-9mo {R.clim.sum()/T:.4f}   "
      f"gap {(R.clim.sum()-R.pred.sum())/T:+.4f}", flush=True)
print(f"predictor wins in {100*(R.pred<R.clim).mean():.1f}% of cells")
