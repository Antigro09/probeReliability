"""Exploratory test. Candidate outputs on held-out counterfactual twins are
an external criterion for behavior, not a test of erasure in a pretrained LM.
"""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
import numpy as np
from pathlib import Path
import csv
from scipy.stats import kendalltau, t
out=Path(__file__).resolve().parent
SEED=97
d=32
def run(rep, rho):
    rng=np.random.default_rng(SEED+rep)
    u,v,s=np.eye(d)[:3]
    s=rho*u+(1-rho**2)**.5*s
    def sample(n,p=.5):
        y,z=np.tile([[-1,-1],[-1,1],[1,-1],[1,1]],(n//4,1)).T
        w=y*np.where(rng.random(n)<p,1,-1)
        x=1.5*(y[:,None]*u+z[:,None]*v+w[:,None]*s)+rng.normal(size=(n,d))
        return x,y,z
    def ridge(x,y):
        return np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@y)
    xe,ye,ze=sample(1024)
    judges=ridge(xe,np.stack([ye,ze],axis=1))
    folds=[sample(52),sample(52)]
    # Matched counterfactual test: opposite target sign, identical
    # shortcut sign, control sign and Gaussian noise in each twin.
    test,yt,_=sample(2048)
    twin=test-3*yt[:,None]*u
    def score(fold,direction):
        x,y,z=fold
        a,b=((x@judges*np.column_stack([y,z]))>0).mean(axis=0)
        if min(a,b)<.55: raise ValueError('weak pre accuracy')
        edited=x-np.outer(x@direction,direction)
        ap,bp=((edited@judges*np.column_stack([y,z]))>0).mean(axis=0)
        c,h=np.clip([(a-ap)/(a-.5),(bp-.5)/(b-.5)],0,1)
        return 2*c*h/(c+h) if c+h else 0.
    for p in [.5,.65,.8,.9,.98]:
        for seed in range(6):
            x,y,_=sample(512,p)
            w=rng.normal(size=(d,128))/np.sqrt(d)
            a=ridge(np.maximum(0,x@w),y)
            def predict(x): return np.maximum(0,x@w)@a
            def direction(x):
                grad=((x@w>0)*a)@w.T
                return np.linalg.eigh(grad.T@grad)[1][:,-1]
            directions=[direction(f[0]) for f in folds]
            same,cross=[np.mean([score(folds[i],directions[i^swap]) for i in (0,1)])
                        for swap in (0,1)]
            hit=((predict(test)*yt>0)&(predict(twin)*yt<0)).mean()
            yield dict(rep=rep,rho=rho,p=p,seed=seed,same=same,cross=cross,hit=hit)
def summary(rows):
    tmp=[]
    for rep in range(40):
        s=[a for a in rows if a["rep"]==rep]
        same,cross,hit=(np.array([a[k] for a in s]) for k in ('same','cross','hit'))
        def tau(x,y):
            return kendalltau(x,y).statistic
        tmp.append([tau(same,hit),tau(cross,hit),tau(cross,hit)-tau(same,hit),
                    tau(same,cross), np.mean(abs(same-cross)),np.mean(same-cross),
                    np.mean([tau(cross[i:i+6],hit[i:i+6]) for i in range(0,30,6)])])
    x=np.array(tmp)
    assert np.isfinite(x).all()
    result={'rho':rows[0]['rho']}
    for k,arr in zip(['tau_same','tau_cross','diff_tau','same_cross','mae','bias','tau_cond_cross'],x.T):
        gap=t.ppf(.975,39)*arr.std(ddof=1)/np.sqrt(40)
        result.update({k:arr.mean(), k+'_lo':arr.mean()-gap,k+'_hi':arr.mean()+gap})
    return result
def write(name,rows):
    with (out/name).open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
if __name__=="__main__":
    rows=[r for rho in (0.,.3) for rep in range(40) for r in run(rep,rho)]
    write('paired.csv',rows)
    tab=[summary([r for r in rows if r['rho']==rho]) for rho in (0.,.3)]
    write('paired_summary.csv',tab)
    for r in tab: print({k:round(v,4) for k,v in r.items()})
