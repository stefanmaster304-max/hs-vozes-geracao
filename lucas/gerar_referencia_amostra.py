#!/usr/bin/env python3
"""Referencia Lucas para amostras: mesma referencia.wav (opcao 2 candidatos
masculinos) e mesma rota VoxCPM2 cfg 2.0/24 passos, rotulo falado
'Opcao um.' (a tomada aprovada dizia 'Opcao dois.'). Parte do carro
vermelho em 3 tomadas para escolher a de pronuncia limpa no ASR."""
import json, os, time
import numpy as np, soundfile as sf, torch
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda f=None, **k: (f if f else (lambda g: g))
torch.set_num_threads(2); torch.set_num_interop_threads(1)
SAIDA = "saida-ref"
os.makedirs(SAIDA, exist_ok=True)
REF_TEXT = open("referencia.txt").read().strip()
PARTES = {
    "parte1": "Opção um. Configurações, mensagens, três não lidas, não é brincadeira, não.",
    "parte2": "O carro vermelho correu pela estrada de terra, com o cachorro atrás, até a porteira da fazenda.",
    "parte3": "Quando a noite caiu sobre a cidade inteira, ela guardou os livros, fechou as janelas e ouviu, ao longe, o sino da igreja chamando para a missa de domingo.",
    "parte4": "São mil duzentos e cinquenta reais e noventa centavos! Que notícia maravilhosa, Jardel!",
}
TAKES = {"parte1": 2, "parte2": 3, "parte3": 1, "parte4": 1}
from voxcpm import VoxCPM
_mp = "VoxCPM2" if os.path.isdir("VoxCPM2") else "../VoxCPM2"
model = VoxCPM.from_pretrained(_mp, load_denoiser=False, optimize=False, device="cpu")
sr = model.tts_model.sample_rate
print("modelo carregado sr", sr, flush=True)
meta = {}
for i, (parte, texto) in enumerate(PARTES.items()):
    for take in range(TAKES[parte]):
        nome = f"lucas-ref-{parte}-take{take}"
        if os.path.exists(f"{SAIDA}/{nome}.wav"):
            continue
        t0 = time.time()
        torch.manual_seed(20264302 + i * 1000 + take * 100000)
        wav = model.generate(text=texto, prompt_wav_path="referencia.wav",
                             prompt_text=REF_TEXT, reference_wav_path="referencia.wav",
                             cfg_value=2.0, inference_timesteps=24)
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        sf.write(f"{SAIDA}/{nome}.wav", wav, sr, subtype="PCM_16")
        meta[nome] = {"texto": texto, "duracao_s": round(len(wav) / sr, 2),
                      "tempo_s": round(time.time() - t0, 1),
                      "pico": round(float(np.max(np.abs(wav))), 4)}
        print(nome, meta[nome], flush=True)
        json.dump(meta, open(f"{SAIDA}/meta.json", "w"), ensure_ascii=False, indent=1)
print("fim", len(meta))
