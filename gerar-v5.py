#!/usr/bin/env python3
"""V5: 3 NOVAS candidatas futuras DISTINTAS de Alice/Ana/Sara e firmes, fonte unica, secas.
Receita Luna: VoiceDesign desenha timbre (frase em ingles) -> VoxCPM2
continuacao pt-BR (cfg 2.0, 24 passos, 48 kHz). Sem Kokoro/Canora
(duplicacao de fundo mesmo em fonte unica), sem misturas.
Amostras apenas: nenhum corpus, nenhum treinamento.
"""
import gc, json, os, re, time, unicodedata
import numpy as np
import soundfile as sf
import torch
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda f=None, **k: (f if f else (lambda g: g))
torch.set_num_threads(4)
torch.set_num_interop_threads(1)

REF_TEXT = ("Good morning. Today is a beautiful day, and I am very happy "
            "to be here talking with you.")
# Mesmas frases de prova para todas: navegacao de leitor de tela,
# nasais/ao, lh, nh, r forte, sibilantes, numeros/dinheiro, pergunta,
# exclamacao. Dois clipes por candidata para nao alongar a geracao.
CLIPES = {
    "parte1": ("{anuncio} Configurações, mensagens, três não lidas, "
               "não é brincadeira, não. O carro vermelho correu pela "
               "estrada de terra, com o cachorro atrás, até a porteira "
               "da fazenda."),
    "parte2": ("Quando a noite caiu sobre a cidade inteira, ela guardou "
               "os livros, fechou as janelas e ouviu, ao longe, o sino "
               "da igreja chamando para a missa de domingo. São mil "
               "duzentos e cinquenta reais e noventa centavos! "
               "Que notícia maravilhosa, Jardel!"),
}
VOZES = {
    "candidata1": {
        "anuncio": "Candidata número um.",
        "seed_design": 20261291, "seed_vox": 20261301,
        "descricao": ("A woman of twenty-five with a bright, high, silvery "
                      "and firm voice, clearly an adult and never childlike. "
                      "Light sparkling timbre with strong clear projection, "
                      "crisp articulation, full voice, never breathy or "
                      "whispery. High pitch for a woman, lively quick rhythm, "
                      "energetic and cheerful like a young morning-show host."),
    },
    "candidata2": {
        "anuncio": "Candidata número dois.",
        "seed_design": 20261292, "seed_vox": 20261302,
        "descricao": ("A woman of fifty-two with a low, husky, smoky and "
                      "firm voice. Mature textured grain in the timbre, deep "
                      "chest resonance, full voice, never breathy, whispery "
                      "or frail. Low pitch for a woman, slow deliberate "
                      "rhythm, calm authority like an experienced storyteller "
                      "who has lived a lot."),
    },
    "candidata3": {
        "anuncio": "Candidata número três.",
        "seed_design": 20261293, "seed_vox": 20261303,
        "descricao": ("A woman of thirty-six with a dry, crisp, staccato "
                      "news-anchor voice, firm and well-projected. Slightly "
                      "nasal-forward resonance, very precise clipped "
                      "consonants, clean hard-edged timbre, full voice, never "
                      "breathy or whispery. Medium-high pitch, measured brisk "
                      "rhythm with short clean pauses, serious and exact."),
    },
}
OFFSET = int(os.environ.get("SEED_OFFSET", "0"))
ONLY = os.environ.get("ONLY", "")
os.makedirs("saida", exist_ok=True)
meta = {}

print("carregando VoiceDesign...", flush=True)
from qwen_tts import Qwen3TTSModel
qmodel = Qwen3TTSModel.from_pretrained("Qwen3-TTS-12Hz-1.7B-VoiceDesign",
                                       device_map="cpu", dtype=torch.bfloat16)
for nome, v in VOZES.items():
    if ONLY and ONLY not in nome:
        continue
    ref = f"saida/v5-{nome}-referencia.wav"
    torch.manual_seed(v["seed_design"] + OFFSET)
    t0 = time.time()
    wavs, sr = qmodel.generate_voice_design(text=REF_TEXT, language="English",
                                            instruct=v["descricao"])
    wav = np.asarray(wavs[0], dtype=np.float32)
    sf.write(ref, wav, sr, subtype="PCM_16")
    meta[ref] = {"descricao": v["descricao"], "seed": v["seed_design"] + OFFSET,
                 "duracao_s": round(len(wav) / sr, 2),
                 "pico": round(float(np.max(np.abs(wav))), 4)}
    print(ref, meta[ref], flush=True)
del qmodel
gc.collect()

print("carregando VoxCPM2...", flush=True)
from voxcpm import VoxCPM
model = VoxCPM.from_pretrained("VoxCPM2", load_denoiser=False,
                               optimize=False, device="cpu")
sr = model.tts_model.sample_rate
for nome, v in VOZES.items():
    if ONLY and ONLY not in nome:
        continue
    ref = f"saida/v5-{nome}-referencia.wav"
    for i, (parte, tpl) in enumerate(CLIPES.items()):
        texto = tpl.format(anuncio=v["anuncio"])
        out = f"saida/v5-{nome}-{parte}.wav"
        torch.manual_seed(v["seed_vox"] + i * 1000 + OFFSET)
        t0 = time.time()
        wav = model.generate(text=texto, prompt_wav_path=ref,
                             prompt_text=REF_TEXT, reference_wav_path=ref,
                             cfg_value=2.0, inference_timesteps=24)
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        sf.write(out, wav, sr, subtype="PCM_16")
        meta[out] = {"texto": texto, "seed_voxcpm": v["seed_vox"] + i * 1000 + OFFSET,
                     "sr": sr, "duracao_s": round(len(wav) / sr, 2),
                     "tempo_geracao_s": round(time.time() - t0, 1),
                     "pico": round(float(np.max(np.abs(wav))), 4)}
        print(out, meta[out], flush=True)
del model
gc.collect()

# Medicoes: F0 mediano/HNR por autocorrelacao, onset, CER via ASR base.
def autocorr_stats(x, sr):
    frame, hop = int(0.04 * sr), int(0.02 * sr)
    lo, hi = int(sr / 400), int(sr / 70)
    f0s, hnrs = [], []
    for s in range(0, max(1, len(x) - frame), hop):
        seg = x[s:s + frame].astype(np.float64)
        if np.sqrt(np.mean(seg ** 2)) < 0.01:
            continue
        seg = seg - seg.mean()
        ac = np.correlate(seg, seg, "full")[len(seg) - 1:]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        lag = lo + int(np.argmax(ac[lo:hi]))
        if ac[lag] > 0.35:
            f0s.append(sr / lag)
            r = min(max(ac[lag], 0.01), 0.999)
            hnrs.append(10 * np.log10(r / (1 - r)))
    return (float(np.median(f0s)) if f0s else 0.0,
            float(np.median(hnrs)) if hnrs else 0.0)

def onset_ms(x, sr):
    frame = int(0.005 * sr)
    for s in range(0, max(1, len(x) - frame), frame):
        if np.sqrt(np.mean(x[s:s + frame].astype(np.float64) ** 2)) > 0.01:
            return round(1000 * s / sr, 1)
    return -1.0

def norm_txt(t):
    t = unicodedata.normalize("NFKD", t.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", t).split())

def cer(ref, hyp):
    r, h = norm_txt(ref), norm_txt(hyp)
    dp = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        prev, dp[0] = dp[0], i
        for j, hc in enumerate(h, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (rc != hc))
            prev = cur
    return dp[len(h)] / max(1, len(r))

from faster_whisper import WhisperModel
asr = WhisperModel("base", device="cpu", compute_type="int8")
medicoes = {}
for nome, v in VOZES.items():
    if ONLY and ONLY not in nome:
        continue
    partes, textos = [], []
    for parte, tpl in CLIPES.items():
        x, sr2 = sf.read(f"saida/v5-{nome}-{parte}.wav", dtype="float32")
        partes.append(x)
        textos.append(tpl.format(anuncio=v["anuncio"]))
    x = np.concatenate(partes)
    texto = " ".join(textos)
    f0, hnr = autocorr_stats(x, sr2)
    import scipy.signal as sig
    a16 = sig.resample_poly(x, 1, 3).astype(np.float32)
    segs, _ = asr.transcribe(a16, language="pt")
    hyp = " ".join(s.text for s in segs)
    medicoes[nome] = {
        "descricao": v["descricao"], "texto": texto,
        "duracao_s": round(len(x) / sr2, 2),
        "f0_mediano_hz": round(f0, 1), "hnr_db": round(hnr, 2),
        "pico": round(float(np.max(np.abs(x))), 4),
        "onset_parte1_ms": onset_ms(partes[0], sr2),
        "onset_parte2_ms": onset_ms(partes[1], sr2),
        "cer": round(cer(texto, hyp), 4), "asr": hyp.strip(),
    }
    print(nome, medicoes[nome], flush=True)

json.dump(meta, open("saida/v5-meta.json", "w"), ensure_ascii=False, indent=1)
json.dump(medicoes, open("saida/v5-medicoes.json", "w"), ensure_ascii=False, indent=1)
print("fim")
