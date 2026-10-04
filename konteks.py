"""Tampilkan konteks (bubble sebelum/sesudah) untuk setiap kemunculan sebuah kata.
Contoh: python konteks.py 붕신 --ocr output_all --n 2
"""
import argparse, json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("kata")
ap.add_argument("--ocr", default="output_all")
ap.add_argument("--n", type=int, default=2, help="jumlah bubble sebelum/sesudah")
a = ap.parse_args()

for f in sorted(Path(a.ocr).glob("ch*.json")):
    d = json.loads(f.read_text(encoding="utf-8"))
    seq = [(p["panel"], b.get("text", "")) for p in d["panels"] for b in p["bubbles"]
           if b["class"] == "dialog_bubble" and b.get("text")]
    for i, (panel, t) in enumerate(seq):
        if a.kata in t:
            print(f"── {d['chapter']} {panel}")
            for j in range(max(0, i - a.n), min(len(seq), i + a.n + 1)):
                print(("  >> " if j == i else "     ") + seq[j][1])
