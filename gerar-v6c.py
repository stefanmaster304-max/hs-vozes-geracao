# V6c: cand2 mesma identidade (referencia original) continuacao VoxCPM2,
# frases com pontuacao alegre de locutora. Amostras apenas.
import gc,json,os,re,time,unicodedata
import numpy as np, soundfile as sf, torch
if not hasattr(torch.jit,"script"):
    torch.jit.script=lambda f=None,**k:(f if f else (lambda g:g))
torch.set_num_threads(4); torch.set_num_interop_threads(1)
REF_TEXT=("Good morning. Today is a beautiful day, and I am very happy "
          "to be here talking with you.")
CLIPES={
 "parte1":("Opção dois! Configurações, mensagens, três não lidas, "
           "não é brincadeira, não! O carro vermelho correu pela "
           "estrada de terra, com o cachorro atrás, até a porteira "
           "da fazenda!"),
 "parte2":("Quando a noite caiu sobre a cidade inteira, ela guardou "
           "os livros, fechou as janelas e ouviu, ao longe, o sino "
           "da igreja chamando para a missa de domingo. São mil "
           "duzentos e cinquenta reais e noventa centavos! "
           "Que notícia maravilhosa, Jardel!"),
}
os.makedirs("saida",exist_ok=True); meta={}
from voxcpm import VoxCPM
model=VoxCPM.from_pretrained("VoxCPM2",load_denoiser=False,optimize=False,device="cpu")
sr=model.tts_model.sample_rate
for i,(parte,texto) in enumerate(CLIPES.items()):
    torch.manual_seed(20261322+i*1000); t0=time.time()
    wav=model.generate(text=texto,prompt_wav_path="ref-cand2.wav",
        prompt_text=REF_TEXT,reference_wav_path="ref-cand2.wav",
        cfg_value=2.0,inference_timesteps=24)
    wav=np.asarray(wav,dtype=np.float32).reshape(-1)
    out=f"saida/v6c-cand2alegre-{parte}.wav"
    sf.write(out,wav,sr,subtype="PCM_16")
    meta[out]={"texto":texto,"sr":sr,"duracao_s":round(len(wav)/sr,2),
      "tempo_geracao_s":round(time.time()-t0,1),
      "pico":round(float(np.max(np.abs(wav))),4)}
    print(out,meta[out],flush=True)
del model; gc.collect()
def autocorr_stats(x,sr):
    frame,hop=int(0.04*sr),int(0.02*sr); lo,hi=int(sr/400),int(sr/70)
    f0s,hnrs=[],[]
    for s in range(0,max(1,len(x)-frame),hop):
        seg=x[s:s+frame].astype(np.float64)
        if np.sqrt(np.mean(seg**2))<0.01: continue
        seg=seg-seg.mean(); ac=np.correlate(seg,seg,"full")[len(seg)-1:]
        if ac[0]<=0: continue
        ac=ac/ac[0]; lag=lo+int(np.argmax(ac[lo:hi]))
        if ac[lag]>0.35:
            f0s.append(sr/lag); r=min(max(ac[lag],0.01),0.999)
            hnrs.append(10*np.log10(r/(1-r)))
    return (float(np.median(f0s)) if f0s else 0.0,
            float(np.median(hnrs)) if hnrs else 0.0)
def norm_txt(t):
    t=unicodedata.normalize("NFKD",t.lower())
    t="".join(c for c in t if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^a-z0-9 ]"," ",t).split())
def cer(ref,hyp):
    r,h=norm_txt(ref),norm_txt(hyp); dp=list(range(len(h)+1))
    for i,rc in enumerate(r,1):
        prev,dp[0]=dp[0],i
        for j,hc in enumerate(h,1):
            cur=dp[j]; dp[j]=min(dp[j]+1,dp[j-1]+1,prev+(rc!=hc)); prev=cur
    return dp[len(h)]/max(1,len(r))
from faster_whisper import WhisperModel
import scipy.signal as sig
asr=WhisperModel("base",device="cpu",compute_type="int8")
partes=[sf.read(f"saida/v6c-cand2alegre-parte{p}.wav",dtype="float32")[0] for p in (1,2)]
x=np.concatenate(partes); texto=" ".join(CLIPES.values())
f0,hnr=autocorr_stats(x,sr)
segs,_=asr.transcribe(sig.resample_poly(x,1,3).astype(np.float32),language="pt")
hyp=" ".join(s.text for s in segs)
med={"cand2alegre":{"duracao_s":round(len(x)/sr,2),"f0_mediano_hz":round(f0,1),
 "hnr_db":round(hnr,2),"pico":round(float(np.max(np.abs(x))),4),
 "cer":round(cer(texto,hyp),4),"asr":hyp.strip()}}
print(med,flush=True)
json.dump(meta,open("saida/v6c-meta.json","w"),ensure_ascii=False,indent=1)
json.dump(med,open("saida/v6c-medicoes.json","w"),ensure_ascii=False,indent=1)
print("fim")
