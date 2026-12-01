"""Predict next hour's app-dispatched fare distribution.

Sweeps K = 1,3,5,7,9,11,13 (K=1 is a plain log-normal) against two
predictors -- linear, and a 2-layer 32/16 tanh net -- on identical features
and the identical 24-bin target grid. Resumable: results append to a CSV.
"""
import sys, pathlib, time, os
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
import config as C

NB = 24
ET = np.load(C.OUT/"app_target_edges.npy"); LE = np.log(ET)
import os as _os
KLIST = tuple(int(v) for v in _os.environ.get("KLIST","1,3,5,7,9,11,13").split(","))
RES = C.OUT/"app_mdn_results.csv"
D = pd.read_parquet(C.OUT/"app_features.parquet")
BC = [f"b{j}" for j in range(10)]; LAGS=(1,2,3,4)
FE = ([f"o{c}_l{L}" for L in LAGS for c in BC]+[f"olgn_l{L}" for L in LAGS]
     +[f"ohas_l{L}" for L in LAGS]
     +[f"n{c}_l{L}" for L in LAGS for c in BC]+[f"nlgn_l{L}" for L in LAGS]
     +[f"nhas_l{L}" for L in LAGS]+["hour","dt"])

C_ALL = pd.read_parquet(C.OUT/"app_cells.parquet")[["zone","date","hour","mu","sigma","n"]]
C_ALL["date"] = pd.to_datetime(C_ALL.date); C_ALL["dow"]=C_ALL.date.dt.dayofweek
C_ALL["dt"] = C.day_type(C_ALL.dow.values)
mo = C_ALL.date.dt.strftime("%Y-%m")
CLIM = (C_ALL[mo.isin(C.TRAIN_MONTHS) & (C_ALL.n>=20)]
        .groupby(["zone","hour","dt"], as_index=False)
        .agg(mu_c=("mu","mean"), sd_c=("sigma","mean")))
D = D.merge(CLIM, on=["zone","hour","dt"], how="left")
D = D[D.target & D.mu_c.notna()].reset_index(drop=True)
CNT = D[[f"t{j}" for j in range(NB)]].values.astype(float)
D = D[CNT.sum(1) >= 12].reset_index(drop=True); CNT = D[[f"t{j}" for j in range(NB)]].values.astype(float)
X = D[FE].astype("float64").fillna(0.0).values
tr=(D.split=="train").values; va=(D.split=="val").values; te=(D.split=="test").values
mX,sX = X[tr].mean(0), X[tr].std(0)+1e-9; Z=(X-mX)/sX
MUC, SDC = D.mu_c.values, np.maximum(D.sd_c.values, 1e-3)
NF = Z.shape[1]
print(f"{len(D):,} scorable target cells  (train {tr.sum():,} / val {va.sum():,} / test {te.sum():,})",
      flush=True)

def make(K, HID):
    NOUT = 3*K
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
    def binprobs(O, idx):
        lw=O[:,:K]; lw=lw-lw.max(1,keepdims=True)
        w=np.exp(lw); w/=w.sum(1,keepdims=True)
        mu=MUC[idx][:,None]+O[:,K:2*K]
        sd=SDC[idx][:,None]*np.exp(np.clip(O[:,2*K:],-3,3))
        Fs=norm.cdf(LE[None,None,:], mu[:,:,None], sd[:,:,None])
        praw=np.maximum((w[:,:,None]*np.diff(Fs,axis=2)).sum(1),1e-12)
        S=praw.sum(1,keepdims=True)
        return praw/S,w,mu,sd,Fs,praw,S
    def obj(th, idx, lam):
        Zi=Z[idx]; O,A=fwd(th,Zi)
        pn,w,mu,sd,Fs,praw,S=binprobs(O,idx)
        C_=CNT[idx]; T=C_.sum(); N=C_.sum(1,keepdims=True)
        G=(-C_/praw+N/S)/T
        dens=np.diff(Fs,axis=2)
        comp=(G[:,None,:]*dens).sum(2)
        dlw=w*(comp-(w*comp).sum(1,keepdims=True))
        zs=(LE[None,None,:]-mu[:,:,None])/sd[:,:,None]; phi=norm.pdf(zs)
        dmu=w*(G[:,None,:]*np.diff(-phi/sd[:,:,None],axis=2)).sum(2)
        dsd=w*(G[:,None,:]*np.diff(-phi*zs/sd[:,:,None],axis=2)).sum(2)*sd
        dO=np.concatenate([dlw,dmu,dsd],axis=1)
        lay=unpack(th); gs=[]; dl=dO
        for j in range(len(lay)-1,-1,-1):
            W,_=lay[j]; gs.append((A[j].T@dl, dl.sum(0)))
            if j>0: dl=(dl@W.T)*(1-A[j]**2)
        g=np.concatenate([np.concatenate([a.ravel(),b]) for a,b in reversed(gs)])
        val=-(C_*np.log(pn)).sum()/T + lam*np.sum(th**2)
        return val, g+2*lam*th
    def nll(th, idx):
        O,_=fwd(th,Z[idx]); p=binprobs(O,idx)[0]
        return -(CNT[idx]*np.log(p)).sum()/CNT[idx].sum()
    npar=sum(a*b+b for a,b in shp())
    return obj, nll, npar

itr,iva,ite = np.where(tr)[0], np.where(va)[0], np.where(te)[0]
done = set()
if RES.exists():
    r=pd.read_csv(RES); done={(int(a),str(b)) for a,b in zip(r.K,r.model)}
rows=[]
t0=time.time()
for HID,name in (((),"linear"), ((32,16),"DNN 32-16")):
    for K in KLIST:
        if (K,name) in done: continue
        obj,nll,npar = make(K,HID)
        rng=np.random.default_rng(0); th=rng.normal(0,.05,npar)
        for rnd in range(30):
            r=minimize(obj,th,args=(itr,1e-5),jac=True,method="L-BFGS-B",
                       options=dict(maxiter=40))
            if np.allclose(r.x,th,atol=1e-9): break
            th=r.x
            if time.time()-t0>120: break
        rows.append(dict(K=K,model=name,params=npar,numbers=3*K-1,
                         val=nll(th,iva),test=nll(th,ite)))
        print(f"  K={K:>2} {name:<10} npar={npar:>6}  val {rows[-1]['val']:.4f}  "
              f"test {rows[-1]['test']:.4f}  ({time.time()-t0:.0f}s)", flush=True)
        pd.DataFrame(rows + ([] if not RES.exists() else pd.read_csv(RES).to_dict("records"))
                     ).drop_duplicates(["K","model"]).to_csv(RES,index=False)
        if time.time()-t0>150: break
    if time.time()-t0>150: break
print("done", flush=True)
