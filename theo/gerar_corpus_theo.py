#!/usr/bin/env python3
"""Corpus Theo (opcao 1 candidatos masculinos 2026-12-31, apresentador jovem caloroso ~24 anos, F0 mediano 137-139 Hz) corpus direto, receita Helena/Clara.
Frase-isca + corte na pausa + 400ms silencio nas pontas (anticorte plano B).
VoxCPM2 continuacao cfg 2.0, 24 passos, 2 threads. Referencia sintetica
desenhada (sem pessoa real), em claro no repo de geracao."""
import csv, json, os, time
import numpy as np, soundfile as sf, torch
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda f=None, **k: (f if f else (lambda g: g))
torch.set_num_threads(2); torch.set_num_interop_threads(1)
INICIO = int(os.environ.get("INICIO", "0"))
QTD = int(os.environ.get("QUANTIDADE", "20"))
ISCA = "Muito bem. "
SAIDA = "saida"
os.makedirs(SAIDA, exist_ok=True)
REF_TEXT = open("referencia.txt").read().strip()
rows = list(csv.DictReader(open("frases.tsv"), delimiter="\t"))
rows.sort(key=lambda r: int(r["ordem"]))
sel = rows[INICIO:INICIO + QTD]
print(f"frases ordem {INICIO}..{INICIO+len(sel)-1}", flush=True)
from voxcpm import VoxCPM
_mp = "VoxCPM2" if os.path.isdir("VoxCPM2") else "../VoxCPM2"
model = VoxCPM.from_pretrained(_mp, load_denoiser=False, optimize=False, device="cpu")
sr = model.tts_model.sample_rate
print("modelo carregado sr", sr, flush=True)

def cortar_isca(wav):
    win = int(sr * 0.010)
    n = len(wav) // win
    rms = np.sqrt(np.mean(wav[:n * win].reshape(n, win) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms + 1e-9)
    quieto = db < -45
    i = int(0.3 / 0.010)
    while i < n:
        if quieto[i]:
            j = i
            while j < n and quieto[j]:
                j += 1
            if (j - i) * 10 >= 80 and j < n - 20:
                return wav[j * win:], True, round(j * win / sr, 2)
            i = j
        else:
            i += 1
    return wav, False, 0.0

meta = {}
if os.path.exists(f"{SAIDA}/meta.json"):
    meta = json.load(open(f"{SAIDA}/meta.json"))
for r in sel:
    nome = f"theo-{r['id']}"
    if nome in meta and os.path.exists(f"{SAIDA}/{nome}.wav"):
        continue
    t0 = time.time(); ok = False; cortado = None; corte_s = 0.0
    for tentativa in range(2):
        torch.manual_seed(20273480 + int(os.environ.get("SEED_OFFSET","0")) + int(r["ordem"]) + tentativa * 100000)
        wav = model.generate(text=ISCA + r["texto"],
                             prompt_wav_path="referencia.wav",
                             prompt_text=REF_TEXT,
                             reference_wav_path="referencia.wav",
                             cfg_value=2.0, inference_timesteps=24)
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        cortado, ok, corte_s = cortar_isca(wav)
        if ok:
            break
    pad = np.zeros(int(sr * 0.4), dtype=np.float32)
    final = np.concatenate([pad, cortado, pad])
    sf.write(f"{SAIDA}/{nome}.wav", final, sr, subtype="PCM_16")
    meta[nome] = {"texto": r["texto"], "ordem": int(r["ordem"]),
                  "categoria": r["categoria"], "corte_ok": ok, "corte_s": corte_s,
                  "duracao_s": round(len(final) / sr, 2),
                  "tempo_s": round(time.time() - t0, 1),
                  "pico": round(float(np.max(np.abs(final))), 4)}
    print(nome, "corte_ok", ok, "tempo", meta[nome]["tempo_s"], flush=True)
    json.dump(meta, open(f"{SAIDA}/meta.json", "w"), ensure_ascii=False, indent=1)
print("fim", len(meta), "corte_ok", sum(1 for m in meta.values() if m["corte_ok"]))
