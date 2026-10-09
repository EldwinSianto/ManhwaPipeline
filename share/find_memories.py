"""
find_memories.py — cari kotak narasi / pikiran yang isinya kutipan ucapan tokoh di bagian cerita sebelumnya (ingatan).

Membandingkan setiap teks bertipe pikiran/narasi dengan semua UCAPAN yang muncul lebih awal (urutan baca),
memakai kemiripan karakter (n-gram) + rasio difflib. Hasil: annotations/kandidat_ingatan.csv untuk dicek.
Tidak mengubah label apa pun.

  python find_memories.py
"""
import csv, difflib, re
from collections import defaultdict
from pathlib import Path

R = list(csv.DictReader(open("dataset_final/dialog_final.csv", encoding="utf-8-sig")))
norm = lambda t: re.sub(r"[^가-힣a-zA-Z0-9]", "", t)
MIN_LEN = 5          # teks sangat pendek (응, 뭐?) terlalu umum untuk dianggap kutipan


def grams(t, n=2):
    return {t[i:i + n] for i in range(len(t) - n + 1)}


speech = [(int(r["urutan"]), r, norm(r["teks"])) for r in R if r["tipe"] == "ucapan" and r["pembicara"] not in ("Unknown",)]
index = defaultdict(set)
for i, (_, r, t) in enumerate(speech):
    if len(t) >= MIN_LEN:
        for g in grams(t):
            index[g].add(i)

out = []
for r in R:
    if r["tipe"] not in ("pikiran", "narasi") or r.get("layar") == "1":
        continue
    q = norm(r["teks"])
    if len(q) < MIN_LEN:
        continue
    u = int(r["urutan"])
    qg = grams(q)
    cand = defaultdict(int)
    for g in qg:
        for i in index.get(g, ()):
            cand[i] += 1
    best = None
    for i, hits in cand.items():
        su, sr, st = speech[i]
        if su >= u or hits / max(1, len(qg)) < 0.5:
            continue
        ratio = difflib.SequenceMatcher(None, q, st).ratio()
        cover = difflib.SequenceMatcher(None, q, st).find_longest_match(0, len(q), 0, len(st)).size / len(q)
        score = max(ratio, cover if len(q) >= 8 else 0)
        if score >= 0.75 and (best is None or score > best[0]):
            best = (score, sr)
    if best:
        score, sr = best
        out.append({"bubble_id": r["bubble_id"], "chapter": r["chapter"], "teks": r["teks"],
                    "label_sekarang": r["pembicara"], "tipe_sekarang": r["tipe"],
                    "usulan_pembicara": sr["pembicara"], "usulan_tipe": "ingatan",
                    "diingat_oleh": r["pembicara"] if r["pembicara"] not in ("Narration", "Unknown") else "",
                    "mirip_dengan": sr["bubble_id"], "teks_asli": sr["teks"], "chapter_asli": sr["chapter"],
                    "skor": round(score, 2)})

F = list(out[0].keys()) if out else ["bubble_id"]
with open("annotations/kandidat_ingatan.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=F); w.writeheader(); w.writerows(out)
print(f"kandidat ingatan: {len(out)} -> annotations/kandidat_ingatan.csv")
for x in sorted(out, key=lambda x: -x["skor"])[:25]:
    print(f"{x['bubble_id']} [{x['label_sekarang']}/{x['tipe_sekarang']}] {x['teks'][:28]!r} <= {x['usulan_pembicara']} "
          f"{x['chapter_asli']} {x['teks_asli'][:28]!r} ({x['skor']})")
