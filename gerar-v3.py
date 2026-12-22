#!/usr/bin/env python3
"""V3 vozes FIRMES: VoiceDesign timbre (ingles) -> VoxCPM2 continuacao pt-BR.
Jardel v2: pronuncia perfeita, mas suave demais para HTS; precisa voz firme.
Descricoes sem soft/gentle/velvety/quiet: firm, clear, projected, resonant,
articulate, confident, present, chest resonance, full voice.
"""
import gc, json, os, time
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
VOZES = {
    "garota20": {
        "a": (20261251, "A woman in her early twenties with a firm, clear and well-projected voice. "
                        "Confident and present, she speaks with strong clear articulation and chest resonance, "
                        "in full voice, never breathy or whispery. Warm and friendly, a mature young adult woman "
                        "with a solid resonant timbre, medium pitch and a steady assured pace."),
        "b": (777041, "A woman in her early twenties with a firm, solid and well-projected voice. "
                      "Energetic and confident, she speaks with crisp articulation and strong chest resonance, "
                      "in full voice, never breathy or whispery. Cheerful and friendly, a mature young adult woman "
                      "with a solid resonant timbre, lower medium pitch, mature and grounded, and a steady assured pace."),
    },
    "garota23": {
        "a": (20261252, "A woman in her mid twenties with a firm, warm and resonant voice. "
                        "Confident and present like a kind older sister, she speaks with clear articulation and "
                        "chest resonance, in full voice, never breathy or whispery. A mature woman with a solid "
                        "rounded resonant timbre, medium pitch and a steady assured pace."),
        "b": (777042, "A woman in her mid twenties with a firm, clear and well-projected voice. "
                      "Assured and present, she speaks with strong articulation and chest resonance, "
                      "in full voice, never breathy or whispery. Warm and friendly, a mature woman with a solid "
                      "resonant timbre, medium pitch and a confident flowing pace."),
    },
    "garoto": {
        "a": (20261253, "A man in his early twenties with a firm, clear and well-projected voice. "
                        "Confident and present, he speaks with strong clear articulation and chest resonance, "
                        "in full voice, never breathy or whispery. Warm and friendly, a mature young adult man "
                        "with a solid resonant timbre, higher youthful tenor pitch, light and not deep, and a steady assured pace."),
        "b": (777043, "A man in his early twenties with a firm, resonant and well-projected voice. "
                      "Energetic and confident, he speaks with crisp articulation and strong chest resonance, "
                      "in full voice, never breathy or whispery. Cheerful and friendly, a mature young adult man "
                      "with a solid resonant timbre, medium pitch, not deep, and a lively assured pace."),
    },
    # Ana-inspirada: identidade propria, desenho por texto apenas (sem clone
    # de voz preset; nenhum audio de referencia da TTS da Ana)
    "ana": {
        "a": (20261254, "A woman in her mid twenties with a warm, welcoming and feminine voice, "
                        "firm and well-projected. Confident and present, she speaks with clear articulation "
                        "and chest resonance, in full voice, never breathy or whispery. Friendly and reassuring, "
                        "a mature young adult woman with a solid resonant timbre, medium pitch and a steady "
                        "assured pace, with a welcoming smile in her voice."),
        "b": (777044, "A woman in her mid twenties with a warm, welcoming and feminine voice, "
                      "firm and well-projected. Cheerful and confident, she speaks with crisp articulation "
                      "and strong chest resonance, in full voice, never breathy or whispery. Friendly and "
                      "reassuring, a mature young adult woman with a solid resonant timbre, medium pitch "
                      "and a lively assured pace, with a welcoming smile in her voice."),
    },
}
SEEDS_VOX = {("garota20", "a"): 20261261, ("garota20", "b"): 777051,
             ("garota23", "a"): 20261262, ("garota23", "b"): 777052,
             ("garoto", "a"): 20261263, ("garoto", "b"): 777053,
             ("ana", "a"): 20261264, ("ana", "b"): 777054}
ONLY_VOICE = os.environ.get("ONLY_VOICE", "")
if ONLY_VOICE:
    VOZES = {k: v for k, v in VOZES.items() if k == ONLY_VOICE}
    SEEDS_VOX = {k: v for k, v in SEEDS_VOX.items() if k[0] == ONLY_VOICE}
OFFSET = int(os.environ.get("SEED_OFFSET", "0"))
ONLY = os.environ.get("ONLY", "")
os.makedirs("saida", exist_ok=True)
meta = {}

# Etapa 1: referencias de timbre (VoiceDesign, frase em ingles)
print("carregando VoiceDesign...", flush=True)
from qwen_tts import Qwen3TTSModel
qmodel = Qwen3TTSModel.from_pretrained("Qwen3-TTS-12Hz-1.7B-VoiceDesign",
                                       device_map="cpu", dtype=torch.bfloat16)
for voz, variantes in VOZES.items():
    for var, (seed, descricao) in variantes.items():
        nome = f"v3-{voz}-{var}-referencia.wav"
        torch.manual_seed(seed + OFFSET)
        t0 = time.time()
        wavs, sr = qmodel.generate_voice_design(text=REF_TEXT, language="English",
                                                instruct=descricao)
        wav = np.asarray(wavs[0], dtype=np.float32)
        sf.write(f"saida/{nome}", wav, sr, subtype="PCM_16")
        meta[nome] = {"voz": voz, "variante": var, "seed": seed + OFFSET,
                      "descricao": descricao, "ref_text": REF_TEXT, "sr": sr,
                      "duracao_s": round(len(wav) / sr, 2),
                      "tempo_geracao_s": round(time.time() - t0, 1),
                      "pico": round(float(np.max(np.abs(wav))), 4)}
        print(nome, meta[nome]["duracao_s"], "s pico", meta[nome]["pico"], flush=True)
del qmodel
gc.collect()

# Etapa 2: fala pt-BR (VoxCPM2 continuacao, receita Luana)
print("carregando VoxCPM2...", flush=True)
from voxcpm import VoxCPM
model = VoxCPM.from_pretrained("VoxCPM2", load_denoiser=False,
                               optimize=False, device="cpu")
sr = model.tts_model.sample_rate
for (voz, var), seed0 in SEEDS_VOX.items():
    ref = f"saida/v3-{voz}-{var}-referencia.wav"
    for frase, texto in FRASES.items():
        nome = f"v3-{voz}-{var}-{frase}.wav"
        if ONLY and ONLY not in nome:
            continue
        seed = seed0 + (0 if frase == "frase1" else 1000) + OFFSET
        torch.manual_seed(seed)
        t0 = time.time()
        wav = model.generate(text=texto, prompt_wav_path=ref,
                             prompt_text=REF_TEXT, reference_wav_path=ref,
                             cfg_value=2.0, inference_timesteps=24)
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        sf.write(f"saida/{nome}", wav, sr, subtype="PCM_16")
        meta[nome] = {"seed_voxcpm": seed, "frase": texto, "cfg": 2.0,
                      "passos": 24, "sr": sr,
                      "duracao_s": round(len(wav) / sr, 2),
                      "tempo_geracao_s": round(time.time() - t0, 1),
                      "pico": round(float(np.max(np.abs(wav))), 4)}
        print(nome, meta[nome], flush=True)
json.dump(meta, open("saida/v3-meta.json", "w"), ensure_ascii=False, indent=1)
print("fim")
