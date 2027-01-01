#!/usr/bin/env python3
"""Candidatas NOVAS 2026-12-31: 4 timbres adultos firmes e alegres, distintos
entre si e de Alice/Leticia/Sara/Elisa/Julie/Anne/Luna e das rodadas antigas
(v5: 25 aguda prateada / 52 grave rouca fumacenta / 36 ancora seca nasal).
Receita v5 (referencia): Qwen3-TTS VoiceDesign desenha o timbre (frase em
ingles) -> VoxCPM2 continuacao pt-BR (cfg 2.0, 24 passos, 48 kHz).
Fonte unica, seca, sem misturas. Amostras apenas: sem corpus, sem treino."""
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
if os.environ.get("CLIPES_CURTOS") == "1":
    CLIPES = {
        "parte1": ("{anuncio} Configurações, mensagens, três não lidas, "
                   "não é brincadeira, não."),
        "parte2": ("O carro vermelho correu pela estrada de terra, com o "
                   "cachorro atrás, até a porteira da fazenda."),
        "parte3": ("Quando a noite caiu sobre a cidade inteira, ela guardou "
                   "os livros, fechou as janelas e ouviu, ao longe, o sino "
                   "da igreja chamando para a missa de domingo."),
        "parte4": ("São mil duzentos e cinquenta reais e noventa centavos! "
                   "Que notícia maravilhosa, Jardel!"),
    }
VOZES = {
    "opcao1": {
        "anuncio": "Opção um.",
        "seed_design": 20263301, "seed_vox": 20263401,
        "personagem": "apresentador jovem caloroso, cerca de 24 anos",
        "descricao": ("A Brazilian man of twenty-four with a warm, friendly young presenter voice. "
                      "Young adult male timbre, medium-low pitch around one hundred and twenty hertz, "
                      "smooth rounded chest resonance, firm and well-projected, full voice, never breathy "
                      "or whispery, never childlike. Cheerful smiling tone, flowing confident rhythm, "
                      "clear diction, like a beloved young radio host greeting his listeners."),
    },
    "opcao2": {
        "anuncio": "Opção dois.",
        "seed_design": 20263302, "seed_vox": 20263402,
        "personagem": "locutor firme, cerca de 28 anos",
        "descricao": ("A Brazilian man of twenty-eight with a firm, polished announcer voice. "
                      "Adult male timbre, low pitch around one hundred and five hertz, deep smooth "
                      "strength without huskiness, strong clear projection, full voice, never breathy "
                      "or whispery. Confident and cheerful, warm authority, steady brisk rhythm, precise "
                      "diction, like an experienced announcer who smiles while he speaks."),
    },
    "opcao3": {
        "anuncio": "Opção três.",
        "seed_design": 20263303, "seed_vox": 20263403,
        "personagem": "voz jovem suave e amigavel, cerca de 22 anos",
        "descricao": ("A Brazilian man of twenty-two with a soft, friendly, gentle young voice. "
                      "Young adult male timbre, medium pitch around one hundred and thirty-five hertz, "
                      "never high or childlike, gentle rounded velvety tone that is still firm, clear "
                      "and well-projected, full voice, never breathy or whispery. Warm smiling delivery, "
                      "relaxed happy rhythm, clear diction, like a kind young presenter welcoming a dear friend."),
    },
    "opcao4": {
        "anuncio": "Opção quatro.",
        "seed_design": 20264304, "seed_vox": 20264404,
        "personagem": "narrador jovem grave estilo TikTok, cerca de 25 anos",
        "descricao": ("A Brazilian man of twenty-five with a very deep, resonant young TikTok narrator voice. "
                      "Clearly masculine young adult bass-baritone timbre, extremely low bass pitch around eighty-five hertz, the deepest voice in the room, "
                      "rich chest resonance and close-microphone warmth, deep and powerful but youthful and "
                      "energetic, never old, never elderly, never husky or smoky. Firm, cheerful and confident, "
                      "full voice, never breathy or whispery, never high, shrill, feminine or childlike. "
                      "Steady engaging narrator rhythm, crisp clear diction, like a popular young Brazilian "
                      "social-media storyteller speaking close to the microphone with a smile."),
    },
}

VOZES["opcao5"] = dict(VOZES["opcao4"], seed_design=20265305, seed_vox=20265405,
    descricao=("A young Brazilian man of twenty-five with an extremely deep bass narrator voice, like a viral "
               "TikTok storyteller. Very low pitch around eighty hertz, huge chest resonance, dark warm "
               "masculine timbre, youthful energy and smile, never old or elderly, never feminine or high. "
               "Firm cheerful confident delivery, full voice close to the microphone, crisp clear diction."))
VOZES["opcao6"] = dict(VOZES["opcao4"], seed_design=20266306, seed_vox=20266406,
    descricao=("Deep young male Brazilian voice, twenty-six years old, bass-baritone TikTok narrator. "
               "Pitch near ninety hertz, resonant and powerful, smooth dark tone, young and lively, "
               "never elderly, never husky, never high or feminine. Cheerful firm projection, clear diction, "
               "engaging social-media storytelling rhythm."))
VOZES["opcao7"] = dict(VOZES["opcao4"], seed_design=20267307, seed_vox=20267407,
    descricao=("A twenty-four year old Brazilian man with a profoundly deep, warm bass voice for short-video "
               "narration. Around eighty-five hertz, rich low harmonics, masculine and youthful, energetic "
               "and smiling, never old, never shrill or feminine. Strong clear full voice, precise diction."))

OFFSET = int(os.environ.get("SEED_OFFSET", "0"))
ONLY = os.environ.get("ONLY", "")
os.makedirs("saida", exist_ok=True)
meta = {}

print("carregando VoiceDesign...", flush=True)
from qwen_tts import Qwen3TTSModel
qmodel = Qwen3TTSModel.from_pretrained("Qwen3-TTS-12Hz-1.7B-VoiceDesign",
                                       device_map="cpu", dtype=torch.bfloat16)
for nome, v in VOZES.items():
    if ONLY and ONLY != nome:
        continue
    ref = f"saida/masc-{nome}-referencia.wav"
    torch.manual_seed(v["seed_design"] + OFFSET)
    t0 = time.time()
    wavs, sr = qmodel.generate_voice_design(text=REF_TEXT, language="English",
                                            instruct=v["descricao"])
    wav = np.asarray(wavs[0], dtype=np.float32)
    sf.write(ref, wav, sr, subtype="PCM_16")
    meta[ref] = {"personagem": v["personagem"], "descricao": v["descricao"],
                 "seed": v["seed_design"] + OFFSET,
                 "duracao_s": round(len(wav) / sr, 2),
                 "tempo_geracao_s": round(time.time() - t0, 1),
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
    if ONLY and ONLY != nome:
        continue
    ref = f"saida/masc-{nome}-referencia.wav"
    for i, (parte, tpl) in enumerate(CLIPES.items()):
        texto = tpl.format(anuncio=v["anuncio"])
        out = f"saida/masc-{nome}-{parte}.wav"
        torch.manual_seed(v["seed_vox"] + i * 1000 + OFFSET)
        t0 = time.time()
        wav = model.generate(text=texto, prompt_wav_path=ref,
                             prompt_text=REF_TEXT, reference_wav_path=ref,
                             cfg_value=2.0, inference_timesteps=24,
                             retry_badcase=False, max_len=700)
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        sf.write(out, wav, sr, subtype="PCM_16")
        meta[out] = {"texto": texto, "seed_voxcpm": v["seed_vox"] + i * 1000 + OFFSET,
                     "sr": sr, "duracao_s": round(len(wav) / sr, 2),
                     "tempo_geracao_s": round(time.time() - t0, 1),
                     "pico": round(float(np.max(np.abs(wav))), 4)}
        print(out, meta[out], flush=True)
del model
gc.collect()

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
    if not f0s:
        return 0.0, 0.0, 0.0
    f0s = np.array(f0s)
    semis = 12 * np.log2(f0s / np.median(f0s))
    return (float(np.median(f0s)), float(np.median(hnrs)),
            float(np.percentile(semis, 75) - np.percentile(semis, 25)))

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
    if ONLY and ONLY != nome:
        continue
    partes, textos = [], []
    for parte, tpl in CLIPES.items():
        x, sr2 = sf.read(f"saida/masc-{nome}-{parte}.wav", dtype="float32")
        partes.append(x)
        textos.append(tpl.format(anuncio=v["anuncio"]))
    x = np.concatenate(partes)
    texto = " ".join(textos)
    f0, hnr, iqr = autocorr_stats(x, sr2)
    import scipy.signal as sig
    a16 = sig.resample_poly(x, 1, 3).astype(np.float32)
    segs, _ = asr.transcribe(a16, language="pt")
    hyp = " ".join(s.text for s in segs)
    medicoes[nome] = {
        "personagem": v["personagem"], "descricao": v["descricao"],
        "texto": texto, "duracao_s": round(len(x) / sr2, 2),
        "f0_mediano_hz": round(f0, 1), "f0_iqr_semitons": round(iqr, 2),
        "hnr_db": round(hnr, 2),
        "pico": round(float(np.max(np.abs(x))), 4),
        "rms_db": round(float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)), 2),
        "onset_parte1_ms": onset_ms(partes[0], sr2),
        "onset_parte2_ms": onset_ms(partes[1], sr2),
        "cer": round(cer(texto, hyp), 4), "asr": hyp.strip(),
    }
    print(nome, medicoes[nome], flush=True)

json.dump(meta, open(f"saida/masc-meta-{ONLY or 'todas'}.json", "w"),
          ensure_ascii=False, indent=1)
json.dump(medicoes, open(f"saida/masc-medicoes-{ONLY or 'todas'}.json", "w"),
          ensure_ascii=False, indent=1)
print("fim")
