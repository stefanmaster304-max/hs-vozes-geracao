#!/usr/bin/env python3
"""Misturas de vetores de estilo Kokoro/Canora (vozes novas nativas pt-BR).
Teste cruzado de packs + matriz Beatriz x Dora, Rafael x Alex/santa.
Saida: misturas/*.wav + misturas/medicoes.json (F0, pico, RMS, CER ASR).
"""
import csv, importlib, json, re, sys, unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from kokoro import KModel

CANORA = "empiriolabsai/canora-portuguese"
HEXGRAD = "hexgrad/Kokoro-82M"
SR = 24000
FRASES = [
    "Hoje de manhã eu fui à feira e comprei frutas frescas para toda a família.",
    "Você já ouviu essa música nova? Ela é tão bonita que eu escuto todo dia!",
]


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
    """HNR aproximado via autocorrelacao no lag do pitch, quadros vozeados."""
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
    phon = [g2p(f)[0] for f in FRASES]
    print("fonemas:", [len(p) for p in phon], flush=True)

    canora = KModel(repo_id=CANORA, config=hf_hub_download(CANORA, "config.json"),
                    model=hf_hub_download(CANORA, "canora-portuguese.pth")).eval()
    hexgrad = KModel(repo_id=HEXGRAD).eval()

    beatriz = load_pack(CANORA, "voices/beatriz.pt")
    rafael = load_pack(CANORA, "voices/rafael.pt")
    dora = load_pack(HEXGRAD, "voices/pf_dora.pt")
    alex = load_pack(HEXGRAD, "voices/pm_alex.pt")
    santa = load_pack(HEXGRAD, "voices/pm_santa.pt")
    for n, p in [("beatriz", beatriz), ("rafael", rafael), ("dora", dora),
                 ("alex", alex), ("santa", santa)]:
        print(n, tuple(p.shape), float(p.float().norm()), flush=True)

    def blend(a, b, wa):
        return wa * a + (1 - wa) * b

    def halves(timbre, prosodia):
        out = timbre.clone()
        out[..., 128:] = prosodia[..., 128:]
        return out

    # (nome, modelo, pack) — cruzadas no Canora (fonemizacao pt-BR nativa)
    testes = [
        ("cruzado-dora-no-canora", canora, dora),
        ("cruzado-alex-no-canora", canora, alex),
        ("cruzado-santa-no-canora", canora, santa),
        ("cruzado-beatriz-no-hexgrad", hexgrad, beatriz),
        ("beatriz-pura", canora, beatriz),
        ("rafael-puro", canora, rafael),
        ("fem-beatriz70-dora30", canora, blend(beatriz, dora, 0.7)),
        ("fem-beatriz50-dora50", canora, blend(beatriz, dora, 0.5)),
        ("fem-beatriz30-dora70", canora, blend(beatriz, dora, 0.3)),
        ("fem-extrap-beatriz125-dora-25", canora, 1.25 * beatriz - 0.25 * dora),
        ("fem-timbre-beatriz-prosodia-dora", canora, halves(beatriz, dora)),
        ("fem-timbre-dora-prosodia-beatriz", canora, halves(dora, beatriz)),
        ("masc-rafael70-alex30", canora, blend(rafael, alex, 0.7)),
        ("masc-rafael50-alex50", canora, blend(rafael, alex, 0.5)),
        ("masc-rafael70-santa30", canora, blend(rafael, santa, 0.7)),
        ("masc-extrap-rafael125-alex-25", canora, 1.25 * rafael - 0.25 * alex),
        ("mesmo-beatriz75-rafael25", canora, blend(beatriz, rafael, 0.75)),
        ("mesmo-beatriz25-rafael75", canora, blend(beatriz, rafael, 0.25)),
    ]

    from faster_whisper import WhisperModel
    asr = WhisperModel("base", device="cpu", compute_type="int8")

    out = Path("misturas")
    out.mkdir(exist_ok=True)
    medicoes = {}
    for nome, model, pack in testes:
        medicoes[nome] = []
        for i, (frase, ph) in enumerate(zip(FRASES, phon), 1):
            with torch.no_grad():
                audio = model(ph, pack[len(ph) - 1], 1.0).numpy()
            audio = np.asarray(audio, dtype=np.float32).reshape(-1)
            sf.write(out / f"{nome}-frase{i}.wav", audio, SR, subtype="PCM_16")
            # ASR em array 16k (PyAV incompativel com wav direto, licao anterior)
            import scipy.signal as sig
            a16 = sig.resample_poly(audio, 2, 3).astype(np.float32)
            segs, _ = asr.transcribe(a16, language="pt")
            hyp = " ".join(s.text for s in segs)
            m = {
                "duracao_s": round(len(audio) / SR, 3),
                "f0_hz": round(f0_mediano(audio), 1),
                "hnr_db": round(hnr_db(audio), 2),
                "pico": round(float(np.max(np.abs(audio))), 4),
                "rms_db": round(float(20 * np.log10(np.sqrt(np.mean(audio ** 2)) + 1e-9)), 2),
                "cer": round(cer(frase, hyp), 4),
                "asr": hyp.strip(),
            }
            medicoes[nome].append(m)
            print(nome, i, m, flush=True)
    (out / "medicoes.json").write_text(json.dumps(medicoes, indent=1, ensure_ascii=False))
    print("OK", len(testes), "variantes")


if __name__ == "__main__":
    main()
