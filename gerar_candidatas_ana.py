#!/usr/bin/env python3
"""Candidatas de voz feminina adulta (inspirada na Ana, identidade propria).

Gerador aberto nativo pt-BR: Kokoro/Canora (Apache-2.0), misturas de
vetores de estilo Beatriz/Dora/Rafael. Somente amostras para o ouvido de
Jardel: nenhum corpus, nenhum treinamento.
Saida: candidatas/*.wav + candidatas/medicoes.json
(F0 mediano, HNR, pico, RMS, onset, CER via ASR).
"""
import importlib, json, re, sys, unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from kokoro import KModel

CANORA = "empiriolabsai/canora-portuguese"
HEXGRAD = "hexgrad/Kokoro-82M"
SR = 24000

# Mesmas frases para todas: navegacao de leitor de tela, nasais/ao, lh, nh,
# r forte, sibilantes, numeros/dinheiro, pergunta e exclamacao.
FRASE = (
    "Configurações, mensagens, três não lidas. "
    "Bom dia, Jardel! Você já tomou café da manhã? "
    "O coração da minha filha bateu forte quando o cachorro correu pelo quintal. "
    "São vinte e cinco reais e cinquenta centavos, não é caro, não!"
)
NUMEROS = ["um", "dois", "três", "quatro"]


def f0_mediano(x, sr=SR):
    frame, hop = int(0.04 * sr), int(0.02 * sr)
    lo, hi = int(sr / 400), int(sr / 70)
    vals = []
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
            vals.append(sr / lag)
    return float(np.median(vals)) if vals else 0.0


def hnr_db(x, sr=SR):
    frame, hop = int(0.04 * sr), int(0.02 * sr)
    lo, hi = int(sr / 400), int(sr / 70)
    vals = []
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
        r = min(max(ac[lag], 0.01), 0.999)
        if r > 0.35:
            vals.append(10 * np.log10(r / (1 - r)))
    return float(np.median(vals)) if vals else 0.0


def onset_ms(x, sr=SR):
    """Tempo ate o primeiro trecho acima de -40 dBFS (corte no inicio?)."""
    frame = int(0.005 * sr)
    for s in range(0, max(1, len(x) - frame), frame):
        seg = x[s:s + frame].astype(np.float64)
        if np.sqrt(np.mean(seg ** 2)) > 0.01:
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


def load_pack(repo, path):
    return torch.load(hf_hub_download(repo, path), weights_only=True)


def main():
    sys.path.insert(0, str(Path(hf_hub_download(CANORA, "g2p_pt.py")).parent))
    g2p = importlib.import_module("g2p_pt").PortugueseG2P()

    canora = KModel(repo_id=CANORA, config=hf_hub_download(CANORA, "config.json"),
                    model=hf_hub_download(CANORA, "canora-portuguese.pth")).eval()

    beatriz = load_pack(CANORA, "voices/beatriz.pt")
    rafael = load_pack(CANORA, "voices/rafael.pt")
    dora = load_pack(HEXGRAD, "voices/pf_dora.pt")

    # Receitas adultas e firmes, distintas de Beatriz/Luna. A candidata 1
    # reaproveita a receita ja medida/aprovada no catalogo adulto
    # (Beatriz30/Dora70, F0 ~195-198); as demais sao proporcoes novas
    # na mesma faixa adulta, sem as misturas agudas rejeitadas.
    candidatas = [
        ("candidata1-beatriz30-dora70", 0.30 * beatriz + 0.70 * dora),
        ("candidata2-beatriz40-dora60", 0.40 * beatriz + 0.60 * dora),
        ("candidata3-beatriz35-dora45-rafael20",
         0.35 * beatriz + 0.45 * dora + 0.20 * rafael),
        ("candidata4-beatriz60-rafael40", 0.60 * beatriz + 0.40 * rafael),
    ]

    from faster_whisper import WhisperModel
    asr = WhisperModel("base", device="cpu", compute_type="int8")

    out = Path("candidatas")
    out.mkdir(exist_ok=True)
    medicoes = {}
    for idx, (nome, pack) in enumerate(candidatas):
        texto = f"Candidata {NUMEROS[idx]}. {FRASE}"
        ph = g2p(texto)[0]
        print(nome, "fonemas", len(ph), flush=True)
        with torch.no_grad():
            audio = canora(ph, pack[len(ph) - 1], 1.0).numpy()
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        sf.write(out / f"{nome}.wav", audio, SR, subtype="PCM_16")
        import scipy.signal as sig
        a16 = sig.resample_poly(audio, 2, 3).astype(np.float32)
        segs, _ = asr.transcribe(a16, language="pt")
        hyp = " ".join(s.text for s in segs)
        m = {
            "texto": texto,
            "duracao_s": round(len(audio) / SR, 3),
            "f0_mediano_hz": round(f0_mediano(audio), 1),
            "hnr_db": round(hnr_db(audio), 2),
            "pico": round(float(np.max(np.abs(audio))), 4),
            "rms_db": round(float(20 * np.log10(np.sqrt(np.mean(audio ** 2)) + 1e-9)), 2),
            "onset_ms": onset_ms(audio),
            "cer": round(cer(texto, hyp), 4),
            "asr": hyp.strip(),
        }
        medicoes[nome] = m
        print(nome, m, flush=True)
    (out / "medicoes.json").write_text(
        json.dumps(medicoes, indent=1, ensure_ascii=False))
    print("OK", len(candidatas), "candidatas")


if __name__ == "__main__":
    main()
