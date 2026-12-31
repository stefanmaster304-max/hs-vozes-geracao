#!/usr/bin/env python3
"""Amostra de referencia Marta (opcao 3 aprovada) com rotulo 'Opcao um.'
para o comparativo direto: mesmas frases da candidata, VoxCPM2 cfg 2.0/24."""
import json, os, time
import numpy as np, soundfile as sf, torch
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda f=None, **k: (f if f else (lambda g: g))
torch.set_num_threads(2); torch.set_num_interop_threads(1)
os.makedirs("saida-amostra", exist_ok=True)
REF_TEXT = open("referencia.txt").read().strip()
PARTES = [
 ("marta-referencia-parte1",
  "Opção um. Configurações, mensagens, três não lidas, não é brincadeira, não. "
  "O carro vermelho correu pela estrada de terra, com o cachorro atrás, até a porteira da fazenda.",
  20963203),
 ("marta-referencia-parte2",
  "Quando a noite caiu sobre a cidade inteira, ela guardou os livros, fechou as janelas e ouviu, "
  "ao longe, o sino da igreja chamando para a missa de domingo. São mil duzentos e cinquenta reais "
  "e noventa centavos! Que notícia maravilhosa, Jardel!",
  20964203),
]
from voxcpm import VoxCPM
_mp = "VoxCPM2" if os.path.isdir("VoxCPM2") else "../VoxCPM2"
model = VoxCPM.from_pretrained(_mp, load_denoiser=False, optimize=False, device="cpu")
sr = model.tts_model.sample_rate
meta = {}
for nome, texto, seed in PARTES:
    t0 = time.time()
    torch.manual_seed(seed)
    wav = model.generate(text=texto, prompt_wav_path="referencia.wav",
                         prompt_text=REF_TEXT, reference_wav_path="referencia.wav",
                         cfg_value=2.0, inference_timesteps=24)
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    sf.write(f"saida-amostra/{nome}.wav", wav, sr, subtype="PCM_16")
    meta[nome] = {"texto": texto, "seed": seed, "duracao_s": round(len(wav)/sr,2),
                  "tempo_s": round(time.time()-t0,1),
                  "pico": round(float(np.max(np.abs(wav))),4)}
    print(nome, meta[nome], flush=True)
json.dump(meta, open("saida-amostra/meta.json","w"), ensure_ascii=False, indent=1)
print("fim amostra referencia")
