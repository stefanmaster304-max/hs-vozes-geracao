#!/usr/bin/env python3
"""Copy selected clips from downloaded corpus artifacts into wav-src/."""
import csv, os, shutil, sys
voice, dl = sys.argv[1], sys.argv[2]
BASE = f"/home/hatch/workspace/hts-voz/canora/{voice}"
rows = list(csv.DictReader(open(os.path.join(BASE, "selecao.csv"), encoding="utf-8"), delimiter="|"))
index = {}
for root, _, files in os.walk(dl):
    for f in files:
        if f.endswith(".wav"):
            index[f[:-4]] = os.path.join(root, f)
os.makedirs(os.path.join(BASE, "wav-src"), exist_ok=True)
missing = []
for r in rows:
    src = index.get(r["id"])
    if not src:
        missing.append(r["id"]); continue
    shutil.copy(src, os.path.join(BASE, "wav-src", r["id"] + ".wav"))
print(voice, "selected", len(rows), "copied", len(rows) - len(missing), "missing", len(missing))
if missing:
    print("missing ids:", missing[:20]); sys.exit(1)
