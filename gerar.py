#!/usr/bin/env python3
"""VoxCPM2 continuacao (receita Luana) no GitHub Actions: 12 clipes pt-BR."""
import json, os, time
import numpy as np
import soundfile as sf
import torch
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda f=None, **k: (f if f else (lambda g: g))
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
REF_TEXT = ("Good morning. Today is a beautiful day, and I am very happy "
            "to be here talking with you.")
FRASES = {
    "frase1": "Hoje de manhã eu passei na feira, comprei frutas fresquinhas e voltei para casa bem contente.",
    "frase2": "Você já ouviu essa música nova? Ela é tão bonita que eu escuto todo dia!",
}
SEEDS = {("garota20", "a"): 20261241, ("garota20", "b"): 777031,
         ("garota23", "a"): 20261242, ("garota23", "b"): 777032,
         ("garoto", "a"): 20261243, ("garoto", "b"): 777033}
# seeds extras opcionais via env SEED_OFFSET para regerar reprovados
OFFSET = int(os.environ.get("SEED_OFFSET", "0"))
os.makedirs("saida", exist_ok=True)
print("carregando VoxCPM2...", flush=True)
from voxcpm import VoxCPM
model = VoxCPM.from_pretrained("VoxCPM2", load_denoiser=False,
                               optimize=False, device="cpu")
sr = model.tts_model.sample_rate
print("sr", sr, flush=True)
meta = {}
ONLY = os.environ.get("ONLY", "")
for (voz, var), seed0 in SEEDS.items():
    ref = f"referencias/v2-{voz}-{var}-referencia.wav"
    for frase, texto in FRASES.items():
        if ONLY and ONLY not in f"v2-{voz}-{var}-{frase}":
            continue
        seed = seed0 + (0 if frase == "frase1" else 1000) + OFFSET
        torch.manual_seed(seed)
        t0 = time.time()
        wav = model.generate(text=texto, prompt_wav_path=ref,
                             prompt_text=REF_TEXT, reference_wav_path=ref,
                             cfg_value=2.0, inference_timesteps=24)
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        nome = f"v2-{voz}-{var}-{frase}.wav"
        sf.write(f"saida/{nome}", wav, sr, subtype="PCM_16")
        meta[nome] = {"seed_voxcpm": seed, "frase": texto, "cfg": 2.0,
                      "passos": 24, "sr": sr,
                      "duracao_s": round(len(wav) / sr, 2),
                      "tempo_geracao_s": round(time.time() - t0, 1),
                      "pico": round(float(np.max(np.abs(wav))), 4)}
        print(nome, meta[nome], flush=True)
json.dump(meta, open("saida/v2-meta-geracao.json", "w"), ensure_ascii=False, indent=1)
print("fim")
