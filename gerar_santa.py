#!/usr/bin/env python3
"""Corpus Santa (Kokoro pm_santa Apache-2.0 no modelo Canora pt-BR) p/ HTS.
Uso: gerar_santa.py --shard N --shard-size 500 [--validate] | --misturas
"""
import argparse, csv, importlib, json, re, sys, unicodedata
from pathlib import Path
import numpy as np, soundfile as sf, torch
from huggingface_hub import hf_hub_download
from kokoro import KModel
CANORA="empiriolabsai/canora-portuguese"; HEX="hexgrad/Kokoro-82M"; SR=24000
FRASES=["Hoje de manhã eu fui à feira e comprei frutas frescas para toda a família.",
"O tamanho do áudio leve ficou perfeito para ouvir no celular.",
"Você já ouviu essa música nova? Ela é tão bonita que eu escuto todo dia!"]
def f0(x):
    fr,hop=int(.04*SR),int(.02*SR); lo,hi=int(SR/400),int(SR/70); v=[]
    for s in range(0,max(1,len(x)-fr),hop):
        g=x[s:s+fr].astype(np.float64)
        if np.sqrt(np.mean(g**2))<.01: continue
        g=g-g.mean(); ac=np.correlate(g,g,"full")[len(g)-1:]
        if ac[0]<=0: continue
        ac/=ac[0]; lag=lo+int(np.argmax(ac[lo:hi]))
        if ac[lag]>.35: v.append(SR/lag)
    return float(np.median(v)) if v else 0.0
def norm(t):
    t=unicodedata.normalize("NFKD",t.lower()); t="".join(c for c in t if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^a-z0-9 ]"," ",t).split())
def cer(r,h):
    r,h=norm(r),norm(h); dp=list(range(len(h)+1))
    for i,rc in enumerate(r,1):
        prev,dp[0]=dp[0],i
        for j,hc in enumerate(h,1):
            cur=dp[j]; dp[j]=min(dp[j]+1,dp[j-1]+1,prev+(rc!=hc)); prev=cur
    return dp[len(h)]/max(1,len(r))
def load():
    sys.path.insert(0,str(Path(hf_hub_download(CANORA,"g2p_pt.py")).parent))
    g2p=importlib.import_module("g2p_pt").PortugueseG2P()
    model=KModel(repo_id=CANORA,config=hf_hub_download(CANORA,"config.json"),
                 model=hf_hub_download(CANORA,"canora-portuguese.pth")).eval()
    packs={}
    for n,repo,p in [("beatriz",CANORA,"voices/beatriz.pt"),("rafael",CANORA,"voices/rafael.pt"),
                     ("dora",HEX,"voices/pf_dora.pt"),("alex",HEX,"voices/pm_alex.pt"),
                     ("santa",HEX,"voices/pm_santa.pt")]:
        packs[n]=torch.load(hf_hub_download(repo,p),weights_only=True)
    return g2p,model,packs
def synth(model,g2p,pack,texto):
    ph,_=g2p(texto)
    with torch.no_grad(): a=model(ph,pack[len(ph)-1],1.0).numpy()
    return np.asarray(a,dtype=np.float32).reshape(-1),ph
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--shard",type=int,default=0)
    ap.add_argument("--shard-size",type=int,default=500); ap.add_argument("--validate",action="store_true")
    ap.add_argument("--misturas",action="store_true"); a=ap.parse_args()
    g2p,model,packs=load()
    from faster_whisper import WhisperModel
    asr=WhisperModel("base",device="cpu",compute_type="int8")
    def valida(audio,texto):
        n16=int(len(audio)*16000/SR)
        a16=np.interp(np.linspace(0,len(audio)-1,n16),np.arange(len(audio)),audio).astype(np.float32)
        segs,_=asr.transcribe(a16,language="pt",beam_size=1,vad_filter=False)
        return cer(texto," ".join(s.text for s in segs))
    if a.misturas:
        B=lambda x,y,w: w*packs[x]+(1-w)*packs[y]
        combos=[("santa50-alex50",B("santa","alex",.5)),("santa70-rafael30",B("santa","rafael",.7)),
                ("alex70-santa30",B("alex","santa",.7)),("dora70-alex30",B("dora","alex",.7)),
                ("dora50-rafael50",B("dora","rafael",.5)),("beatriz40-alex60",B("beatriz","alex",.4)),
                ("dora80-beatriz20",B("dora","beatriz",.8)),("santa60-dora40",B("santa","dora",.6))]
        out=Path("misturas-novas"); out.mkdir(exist_ok=True); med={}
        for nome,pack in combos:
            med[nome]=[]
            for i,fr in enumerate(FRASES,1):
                audio,_=synth(model,g2p,pack,fr)
                sf.write(out/f"{nome}-frase{i}.wav",audio,SR,subtype="PCM_16")
                m={"duracao_s":round(len(audio)/SR,3),"f0_hz":round(f0(audio),1),
                   "pico":round(float(np.max(np.abs(audio))),4),
                   "rms_db":round(float(20*np.log10(np.sqrt(np.mean(audio**2))+1e-9)),2),
                   "cer":round(valida(audio,fr),4)}
                med[nome].append(m); print(nome,i,m,flush=True)
        (out/"medicoes.json").write_text(json.dumps(med,indent=1,ensure_ascii=False)); print("OK misturas"); return
    rows=list(csv.DictReader(open("frases.tsv",encoding="utf-8"),delimiter="\t"))
    lote=rows[a.shard*a.shard_size:(a.shard+1)*a.shard_size]
    print("santa shard",a.shard,len(lote),flush=True)
    out=Path("saida/santa")/f"shard{a.shard}"; out.mkdir(parents=True,exist_ok=True); meta=[]
    for i,r in enumerate(lote):
        audio,ph=synth(model,g2p,packs["santa"],r["texto"])
        if not ph or len(ph)>500: continue
        sf.write(out/f"{r['id']}.wav",audio,SR,subtype="PCM_16")
        m={"id":r["id"],"piloto":r["piloto"],"arquivo":f"{r['id']}.wav",
           "duracao_s":round(len(audio)/SR,3),"pico":round(float(np.max(np.abs(audio))),4),
           "rms_db":round(float(20*np.log10(np.sqrt(np.mean(audio**2))+1e-9)),2),
           "f0_hz":round(f0(audio),1),"cer":round(valida(audio,r["texto"]),4) if a.validate else "",
           "texto":r["texto"]}
        meta.append(m)
        if i%50==0: print(i,m,flush=True)
    with open(out/"metadata.csv","w",newline="",encoding="utf-8") as fh:
        w=csv.DictWriter(fh,fieldnames=list(meta[0].keys()),delimiter="|"); w.writeheader(); w.writerows(meta)
    print("OK",len(meta),"clipes",round(sum(m['duracao_s'] for m in meta)/3600,3),"h")
if __name__=="__main__": main()
