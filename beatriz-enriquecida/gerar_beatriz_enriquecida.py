#!/usr/bin/env python3
"""Corpus enriquecido piloto (400 frases) da Beatriz: Kokoro/Canora Apache-2.0,
mesmo metodo de gerar_canora.py (Beatriz/Rafael/Fabio). Saida saida/shard<N>/."""
import argparse, csv, importlib, re, sys, unicodedata
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from kokoro import KModel

REPO = "empiriolabsai/canora-portuguese"
SR = 24000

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

def norm_txt(t):
    t = unicodedata.normalize("NFKD", t.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9 ]", " ", t).split()

def cer(ref, hyp):
    r, h = " ".join(norm_txt(ref)), " ".join(norm_txt(hyp))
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
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shard-size", type=int, default=100)
    ap.add_argument("--frases", default="frases-piloto.tsv")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.frases, encoding="utf-8"), delimiter="\t"))
    lote = rows[a.shard * a.shard_size:(a.shard + 1) * a.shard_size]
    print(f"beatriz enriquecida shard {a.shard}: {len(lote)} frases", flush=True)
    sys.path.insert(0, str(Path(hf_hub_download(REPO, "g2p_pt.py")).parent))
    g2p = importlib.import_module("g2p_pt").PortugueseG2P()
    model = KModel(repo_id=REPO, config=hf_hub_download(REPO, "config.json"),
                   model=hf_hub_download(REPO, "canora-portuguese.pth")).eval()
    voice = torch.load(hf_hub_download(REPO, "voices/beatriz.pt"), weights_only=True)
    from faster_whisper import WhisperModel
    asr = WhisperModel("base", device="cpu", compute_type="int8")
    out = Path("saida") / f"shard{a.shard}"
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
        n16 = int(len(audio) * 16000 / SR)
        audio16 = np.interp(np.linspace(0, len(audio) - 1, n16),
                            np.arange(len(audio)), audio).astype(np.float32)
        segs, _ = asr.transcribe(audio16, language="pt", beam_size=1, vad_filter=False)
        hyp = " ".join(s.text for s in segs)
        meta.append({"id": r["id"], "arquivo": nome,
                     "duracao_s": round(len(audio) / SR, 3),
                     "pico": round(float(np.max(np.abs(audio))), 4),
                     "rms_db": round(float(20 * np.log10(np.sqrt(np.mean(audio ** 2)) + 1e-9)), 2),
                     "f0_hz": round(f0_mediano(audio), 1),
                     "cer": round(cer(r["texto"], hyp), 4), "texto": r["texto"]})
        if i % 25 == 0:
            print(i, r["id"], meta[-1]["duracao_s"], "cer", meta[-1]["cer"], flush=True)
    with open(out / "metadata.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0].keys()), delimiter="|")
        w.writeheader(); w.writerows(meta)
    cers = [m["cer"] for m in meta]
    print(f"OK {len(meta)} clipes {sum(m['duracao_s'] for m in meta)/3600:.3f}h "
          f"CER medio {np.mean(cers):.4f} CER<=0.10 {sum(c<=0.10 for c in cers)}/{len(cers)}")

if __name__ == "__main__":
    main()
