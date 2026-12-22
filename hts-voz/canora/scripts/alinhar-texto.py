#!/usr/bin/env python3
import csv, json, os, sys
from xml.etree.ElementTree import Element, SubElement, tostring
voice=sys.argv[1]; BASE=f"/home/hatch/workspace/hts-voz/canora/{voice}"
rows=list(csv.DictReader(open(os.path.join(BASE,"selecao.csv"),encoding="utf-8"),delimiter="|"))
mapping=json.load(open(os.path.join(BASE,"treino","file_name_mapping.json")))
mono=sorted(f[:-4] for f in os.listdir(os.path.join(BASE,"treino","data","labels","mono")) if f.endswith(".lab"))
aligned=[mapping[n] for n in mono]; by_id={r["id"]:r for r in rows}
root=Element("speak"); root.attrib["xml:lang"]="pt-BR"
for cid in aligned:
    s=SubElement(root,"s"); s.attrib["{http://www.w3.org/XML/1998/namespace}id"]=cid; s.text=by_id[cid]["text"]
open(os.path.join(BASE,"text-aligned.ssml"),"wb").write(tostring(root,encoding="UTF-8"))
cfgp=os.path.join(BASE,"treino","training.cfg"); cfg=json.load(open(cfgp))
cfg["text"]=os.path.join(BASE,"text-aligned.ssml"); json.dump(cfg,open(cfgp,"w"),indent=2,sort_keys=True)
hours=sum(float(by_id[c]["duration"]) for c in aligned)/3600
print(f"aligned {len(aligned)}/{len(rows)} {100*len(aligned)/len(rows):.1f}% {hours:.2f}h")
json.dump({"aligned":len(aligned),"total":len(rows),"aligned_hours":round(hours,2)},
          open(os.path.join(BASE,"alinhamento-stats.json"),"w"),indent=2)
