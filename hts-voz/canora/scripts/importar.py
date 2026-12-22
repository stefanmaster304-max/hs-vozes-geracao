#!/usr/bin/env python3
"""Generic version of piloto/importar.py (Praat CLI unreliable here)."""
import os, json, csv, sys
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
voice=sys.argv[1]; BASE=f"/home/hatch/workspace/hts-voz/canora/{voice}"; TREINO=os.path.join(BASE,"treino")
rows=list(csv.DictReader(open(os.path.join(BASE,"selecao.csv"),encoding="utf-8"),delimiter="|"))
rows.sort(key=lambda r:r["id"])
os.makedirs(os.path.join(TREINO,"data","raw"),exist_ok=True)
os.makedirs(os.path.join(TREINO,"data","wav"),exist_ok=True)
mapping,times={},{}
for i,r in enumerate(rows,1):
    sr,x=wavfile.read(os.path.join(BASE,"wav-src",r["id"]+".wav"))
    if x.ndim>1: x=x[:,0]
    x=x.astype(np.float64)/32768.0
    fl=sr//100; n=len(x)//fl
    rms=np.sqrt(np.mean(x[:n*fl].reshape(n,fl)**2,axis=1)+1e-12)
    db=20*np.log10(rms/rms.max()); voiced=np.where(db>-40)[0]
    start=max(0,voiced[0]*fl-int(0.2*sr)); end=min(len(x),(voiced[-1]+1)*fl+int(0.2*sr))
    y=x[start:end]; y=y-y.mean()
    peak=np.abs(y).max()
    if peak>0.99: y*=0.99/peak
    out=f"RHVoice_{voice}_{i:04d}"
    y24=resample_poly(y,24000,sr)
    (np.clip(y24,-1,1)*(2**31-1)).astype("<i4").tofile(os.path.join(TREINO,"data","raw",out+".raw"))
    y16=resample_poly(y,16000,sr); rms16=np.sqrt(np.mean(y16**2))
    y16=y16*(0.0632/rms16); peak=np.abs(y16).max()
    if peak>0.99: y16*=0.99/peak
    wavfile.write(os.path.join(TREINO,"data","wav",out+".wav"),16000,(y16*32767).astype(np.int16))
    mapping[out]=r["id"]; times[r["id"]]=[start/sr,end/sr]
    if i%200==0: print(i,"/",len(rows),flush=True)
json.dump(mapping,open(os.path.join(TREINO,"file_name_mapping.json"),"w"),indent=0)
json.dump(times,open(os.path.join(TREINO,"trim.json"),"w"),indent=0)
print("done",len(mapping))
