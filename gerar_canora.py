#!/usr/bin/env python3
"""Gera corpus Canora (Beatriz/Rafael, Apache-2.0) para treino HTS.
Frases: frases.tsv (5.312 frases da selecao Luna, piloto 500 primeiro).
Uso: python gerar_canora.py --voice beatriz --shard 0 --shard-size 500 [--validate]
Saida: saida/<voice>/shard<N>/NNNNNN.wav + metadata.csv
"""
import argparse, csv, importlib, os, re, sys, unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from kokoro import KModel

REPO = "empiriolabsai/canora-portuguese"
SR = 24000


def f0_mediano(x, sr=SR):
    """Autocorrelacao por quadros; mediana dos quadros vozeados."""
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


def norm_txt(t):
    t = unicodedata.normalize("NFKD", t.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9 ]", " ", t).split()


def cer(ref, hyp):
    r, h = " ".join(norm_txt(ref)), " ".join(norm_txt(hyp))
    # Levenshtein em caracteres
    dp = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        prev, dp[0] = dp[0], i
        for j, hc in enumerate(h, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (rc != hc))
            prev = cur
    return dp[len(h)] / max(1, len(r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", choices=["beatriz", "rafael"], required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shard-size", type=int, default=500)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--frases", default="frases.tsv")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.frases, encoding="utf-8"), delimiter="\t"))
    ini, fim = a.shard * a.shard_size, (a.shard + 1) * a.shard_size
    lote = rows[ini:fim]
    print(f"{a.voice} shard {a.shard}: {len(lote)} frases ({ini}-{fim})", flush=True)

    sys.path.insert(0, str(Path(hf_hub_download(REPO, "g2p_pt.py")).parent))
    g2p = importlib.import_module("g2p_pt").PortugueseG2P()
    model = KModel(repo_id=REPO, config=hf_hub_download(REPO, "config.json"),
                   model=hf_hub_download(REPO, "canora-portuguese.pth")).eval()
    voice = torch.load(hf_hub_download(REPO, f"voices/{a.voice}.pt"),
                       weights_only=True)

    asr = None
    if a.validate:
        from faster_whisper import WhisperModel
        asr = WhisperModel("base", device="cpu", compute_type="int8")

    out = Path("saida") / a.voice / f"shard{a.shard}"
    out.mkdir(parents=True, exist_ok=True)
    meta = []
    for i, r in enumerate(lote):
        phonemes, _ = g2p(r["texto"])
        if not phonemes or len(phonemes) > 500:
            print("PULA fonemas", r["id"], len(phonemes or ""), flush=True)
            continue
        with torch.no_grad():
            audio = model(phonemes, voice[len(phonemes) - 1], 1.0).numpy()
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        nome = f"{r['id']}.wav"
        sf.write(out / nome, audio, SR, subtype="PCM_16")
        m = {
            "id": r["id"], "piloto": r["piloto"], "arquivo": nome,
            "duracao_s": round(len(audio) / SR, 3),
            "pico": round(float(np.max(np.abs(audio))), 4),
            "rms_db": round(float(20 * np.log10(np.sqrt(np.mean(audio ** 2)) + 1e-9)), 2),
            "f0_hz": round(f0_mediano(audio), 1),
            "cer": "", "texto": r["texto"],
        }
        if asr is not None:
            # array 16k direto (evita decode via PyAV, incompativel aqui)
            n16 = int(len(audio) * 16000 / SR)
            audio16 = np.interp(np.linspace(0, len(audio) - 1, n16),
                                np.arange(len(audio)), audio).astype(np.float32)
            segs, _ = asr.transcribe(audio16, language="pt",
                                     beam_size=1, vad_filter=False)
            hyp = " ".join(s.text for s in segs)
            m["cer"] = round(cer(r["texto"], hyp), 4)
        meta.append(m)
        if i % 50 == 0:
            print(i, r["id"], m["duracao_s"], "s f0", m["f0_hz"],
                  "cer", m["cer"], flush=True)

    with open(out / "metadata.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0].keys()), delimiter="|")
        w.writeheader(); w.writerows(meta)
    tot = sum(m["duracao_s"] for m in meta) / 3600
    f0s = [m["f0_hz"] for m in meta if m["f0_hz"] > 0]
    print(f"OK {len(meta)} clipes, {tot:.3f} h, F0 mediano "
          f"{np.median(f0s):.0f} Hz, pico max {max(m['pico'] for m in meta)}")
    if a.validate:
        cers = [m["cer"] for m in meta if m["cer"] != ""]
        print(f"CER medio {np.mean(cers):.4f}, CER<=0.10: "
              f"{sum(c <= 0.10 for c in cers)}/{len(cers)}")


if __name__ == "__main__":
    main()
