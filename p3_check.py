"""
p3_check.py — lembar periksa hasil pass3_match.py: satu gambar per identitas.

Baris atas (bingkai HIJAU) = wajah yang sudah bernama identitas itu (pembanding).
Baris berikutnya (bingkai MERAH, bernomor) = wajah noise yang ditebak pass 3 sebagai identitas itu.

  python p3_check.py
  start p3_check
"""
import argparse, csv, json
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

import link_speakers as L

ap = argparse.ArgumentParser()
ap.add_argument("--index", default="output/pass1/index.json")
ap.add_argument("--crops", default="output/pass1/crops")
ap.add_argument("--clusters", default="output/pass2/clusters.json")
ap.add_argument("--names", default="output/pass2/names_auto.json")
ap.add_argument("--assign", default="output/pass2/pass3_assignments.csv")
ap.add_argument("--out", default="p3_check")
ap.add_argument("--n-ref", type=int, default=6)
ap.add_argument("--max", type=int, default=30, help="maksimal tebakan yang ditampilkan per identitas")
a = ap.parse_args()

d = json.loads(Path(a.index).read_text(encoding="utf-8"))
if isinstance(d, dict) and all(k.isdigit() for k in d):
    items = [(int(k), v) for k, v in d.items()]
else:
    rows = d if isinstance(d, list) else next(v for v in d.values() if isinstance(v, list))
    items = list(enumerate(rows))
src = {r: str(v.get("src") or v.get("crop") or v.get("path")) for r, v in items}

name_of = L.load_names(a.clusters, a.names)
by_name = defaultdict(list)
for r in src:
    n = name_of(r)[0]
    if n and not n.startswith("UNK"):
        by_name[n].append(r)
guess = defaultdict(list)
for r in csv.DictReader(open(a.assign, encoding="utf-8-sig")):
    guess[r["identitas"]].append(int(r["row"]))

def tile(row, color, label, h=150):
    p = Path(a.crops) / src[row]
    im = Image.open(p).convert("RGB") if p.exists() else Image.new("RGB", (h, h), "gray")
    im = im.resize((max(1, int(im.width * h / im.height)), h))
    t = Image.new("RGB", (im.width + 8, h + 8), color); t.paste(im, (4, 4))
    if label:
        dr = ImageDraw.Draw(t); dr.rectangle([4, 4, 40, 26], fill=color); dr.text((8, 8), label, fill="white")
    return t

out = Path(a.out); out.mkdir(exist_ok=True)
for name, rows in sorted(guess.items(), key=lambda kv: -len(kv[1])):
    refs = by_name[name][:: max(1, len(by_name[name]) // a.n_ref)][: a.n_ref]
    lines = [[tile(r, (20, 150, 60), "") for r in refs]]
    gs = [tile(r, (210, 30, 30), str(i + 1)) for i, r in enumerate(rows[: a.max])]
    lines += [gs[i:i + 6] for i in range(0, len(gs), 6)]
    W = max(sum(t.width for t in ln) + 8 * (len(ln) + 1) for ln in lines if ln)
    H = sum(158 + 8 for ln in lines) + 8
    sheet = Image.new("RGB", (W, H), "white"); y = 8
    for ln in lines:
        x = 8
        for t in ln:
            sheet.paste(t, (x, y)); x += t.width + 8
        y += 158 + 8
    sheet.save(out / f"{name}.png")
    print(f"{name}: {len(rows)} tebakan (ditampilkan {min(len(rows), a.max)}) -> {out / (name + '.png')}")
print("Hijau = pembanding bernama, merah = tebakan pass 3. Kalau banyak yang merah bukan orang yang sama, jangan pakai names_p3.json.")
