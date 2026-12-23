#!/usr/bin/env python3
import os, time, json
import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel

torch.set_num_threads(4)
PHRASES = [
    "Olá, tudo bem? Hoje o dia está bonito e tranquilo por aqui.",
    "Você sabia que o tempo passa depressa quando a gente está feliz?",
    "Amanhã de manhã eu vou ao mercado comprar frutas e pão fresquinho.",
]
VOICES = [
    ("voz1", "A young Brazilian woman in her twenties, calm and gentle voice, clear natural Brazilian Portuguese pronunciation, relaxed pace, warm and friendly."),
    ("voz2", "A mature Brazilian woman in her forties, warm and welcoming voice, clear natural Brazilian Portuguese pronunciation, steady confident pace."),
    ("voz3", "A young Brazilian man in his twenties, calm and gentle voice, clear natural Brazilian Portuguese pronunciation, relaxed pace, friendly."),
    ("voz4", "A mature Brazilian man in his forties, deep warm voice, clear natural Brazilian Portuguese pronunciation, steady confident pace."),
]
os.makedirs("saida", exist_ok=True)
t0 = time.time()
model = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
    device_map="cpu",
    dtype=torch.float32,
    attn_implementation="eager",
)
print("modelo carregado em", round(time.time()-t0), "s", flush=True)
meta = {}
for name, instruct in VOICES:
    for i, text in enumerate(PHRASES, 1):
        t = time.time()
        wavs, sr = model.generate_voice_design(text=text, language="Portuguese", instruct=instruct)
        path = f"saida/{name}-frase{i}.wav"
        sf.write(path, wavs[0], sr)
        dur = len(wavs[0]) / sr
        meta[path] = {"sr": sr, "dur_s": round(dur, 2), "gen_s": round(time.time()-t, 1)}
        print(path, meta[path], flush=True)
json.dump(meta, open("saida/meta.json", "w"), indent=1)
print("TOTAL", round(time.time()-t0), "s")
