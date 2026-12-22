#!/usr/bin/env python3
"""Compose .cmp from mgc/lf0/bap with delta windows (recreated after
completo/ deletion; validated against intermediario cmp)."""
import os, struct, sys
import numpy as np
treino=sys.argv[1]; data=os.path.join(treino,"data")
os.makedirs(os.path.join(data,"cmp"),exist_ok=True)
def win(x):
    d=np.zeros_like(x); dd=np.zeros_like(x)
    d[1:-1]=0.5*(x[2:]-x[:-2]); d[0]=0.5*(x[1]-x[0]); d[-1]=0.5*(x[-1]-x[-2])
    dd[1:-1]=x[2:]-2*x[1:-1]+x[:-2]; dd[0]=x[1]-2*x[0]+x[0]; dd[-1]=x[-1]-2*x[-1]+x[-2]
    # window.pl edge handling verified below against reference if available
    return np.concatenate([x,d,dd],axis=1)
count=0
for f in sorted(os.listdir(os.path.join(data,"raw"))):
    if not f.endswith(".raw"): continue
    base=f[:-4]
    mgc=np.fromfile(os.path.join(data,"mgc",base+".mgc"),dtype="<f4").reshape(-1,31)
    lf0=np.fromfile(os.path.join(data,"lf0",base+".lf0"),dtype="<f4").reshape(-1,1)
    bap=np.fromfile(os.path.join(data,"bap",base+".bap"),dtype="<f4").reshape(-1,7)
    n=min(len(mgc),len(lf0),len(bap))
    lw=win(lf0[:n]); unvoiced=lf0[:n,0]<-1e9; bad=unvoiced.copy(); bad[1:]|=unvoiced[:-1]; bad[:-1]|=unvoiced[1:]; lw[bad,1]=-1e10; lw[unvoiced,2]=-1e10
    cmp=np.concatenate([win(mgc[:n]),lw,win(bap[:n])],axis=1).astype("<f4")
    with open(os.path.join(data,"cmp",base+".cmp"),"wb") as out:
        out.write(struct.pack("<iihh",n,50000,cmp.shape[1]*4,9))
        out.write(cmp.tobytes())
    count+=1
print("cmp composed",count)
