#!/usr/bin/env python3
"""Download LuaNovaDataset (MIT, public) shards and extract the selected
5312 clips (6.5 h) as 24 kHz wav into canora/luna/wav-src/."""
import csv, os, subprocess, sys
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

BASE = "/home/hatch/workspace/hts-voz/canora/luna"
rows = list(csv.DictReader(open(os.path.join(BASE, "selecao.csv"), encoding="utf-8"), delimiter="|"))
want = {r["id"] for r in rows}
outdir = os.path.join(BASE, "wav-src")
os.makedirs(outdir, exist_ok=True)
found = 0
for i in range(12):
    name = f"data/train-{i:05d}.parquet"
    p = hf_hub_download("oProfM/LuaNovaDataset", name, repo_type="dataset",
                        local_dir="/tmp/luanova")
    t = pq.read_table(p, columns=["id", "audio"])
    for r in t.to_pylist():
        if r["id"] in want:
            flac = f"/tmp/{r['id']}.flac"
            with open(flac, "wb") as f:
                f.write(r["audio"]["bytes"])
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", flac,
                            "-ar", "24000", "-ac", "1",
                            os.path.join(outdir, r["id"] + ".wav")], check=True)
            os.remove(flac)
            found += 1
    os.remove(p)
    print("shard", i, "found so far", found, flush=True)
print("extracted", found, "of", len(want))
if found != len(want):
    sys.exit(1)
