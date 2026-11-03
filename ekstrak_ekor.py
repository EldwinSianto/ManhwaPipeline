"""
ekstrak_ekor.py — ekor balon dari Magi v2 untuk setiap balon di output_speaker_vf (link_speakers.py membuangnya).

Magi dijalankan persis seperti link_speakers.py (gambar abu-abu, magiv2), teks Magi dicocokkan ke balon kita lewat
containment >= 0,5 (sama), lalu ekor yang dikaitkan Magi ke teks itu disimpan. output_speaker_vf tidak disentuh.

  .venv-magi\\Scripts\\python ekstrak_ekor.py                     # semua chapter (~45 menit); yang sudah ada dilewati
  .venv-magi\\Scripts\\python ekstrak_ekor.py --chapters ch100-ch110 --overwrite
-> assoc_data/ekor/<ch>.json:
   {"balon": {bubble_id: {"ekor": [x1,y1,x2,y2], "ujung": [x, y], "teks_magi": [..], "cocok": containment}},
    "panel": {panel: {"ekor": [...semua ekor...], "cocok_tokoh": bool}}}
   ujung / pangkal = perkiraan ujung ekor dan pangkalnya (tempat menempel ke balon), dari garis tepi gambar di dalam
   kotak ekor: piksel tepi paling jauh / paling dekat dari pusat balon searah pusat balon -> pusat kotak ekor.
   Arah tunjuk ekor = pangkal -> ujung. (Versi awal memakai sudut kotak terjauh; garisnya tidak mengikuti bentuk ekor.)
  .venv-magi\\Scripts\\python ekstrak_ekor.py --ujung_saja    # hitung ulang ujung/pangkal dari kotak ekor tersimpan
   cocok_tokoh = kotak tokoh Magi sekarang sama dengan magi_characters (urutan deteksi tetap; kalau False, jangan
   pakai indeks tokoh panel itu; null = panel tanpa balon dialog, link_speakers tidak menyimpan magi_characters).
"""
import argparse, json
from pathlib import Path

import numpy as np

from link_speakers import containment, read_image_np

OUT = Path("assoc_data/ekor")


def ujung(gray, tail, bubble):
    """(ujung, pangkal) ekor dari piksel tepi di kotak ekor. gray: panel abu-abu (numpy)."""
    cx, cy = (bubble[0] + bubble[2]) / 2, (bubble[1] + bubble[3]) / 2
    tx, ty = (tail[0] + tail[2]) / 2, (tail[1] + tail[3]) / 2
    v = np.array([tx - cx, ty - cy]); nv = np.linalg.norm(v)
    x1, y1 = max(0, int(tail[0])), max(0, int(tail[1]))
    x2, y2 = min(gray.shape[1], int(tail[2]) + 1), min(gray.shape[0], int(tail[3]) + 1)
    if nv < 1 or x2 - x1 < 3 or y2 - y1 < 3:
        return [round(tx), round(ty)], [round(tx), round(ty)]
    v /= nv
    gy, gx = np.gradient(gray[y1:y2, x1:x2].astype(np.float32))
    g = np.hypot(gx, gy)
    ys, xs = np.nonzero(g > max(30.0, np.percentile(g, 80)))
    if len(xs) < 3:                                  # tanpa garis jelas: tepi kotak yang menjauhi balon
        far = np.array([tx, ty]) + v * np.abs(v) @ np.array([(tail[2] - tail[0]) / 2, (tail[3] - tail[1]) / 2])
        return [round(far[0]), round(far[1])], [round(tx), round(ty)]
    P = np.stack([xs + x1, ys + y1], 1).astype(np.float32)
    sp = (P - [cx, cy]) @ v
    lo, hi = sp.min(), sp.max(); rg = max(hi - lo, 1.0)
    tip = P[sp >= hi - 0.15 * rg].mean(0); base = P[sp <= lo + 0.3 * rg].mean(0)
    return [round(float(tip[0])), round(float(tip[1]))], [round(float(base[0])), round(float(base[1]))]


def ujung_saja():
    """hitung ulang ujung/pangkal untuk semua chapter di assoc_data/ekor dari kotak ekor tersimpan."""
    n = 0
    for f in sorted(OUT.glob("ch*.json")):
        e = json.loads(f.read_text(encoding="utf-8"))
        boxes = {b["id"]: (p["panel"], b["box"]) for p in json.loads((Path("output_speaker_vf") / f.name).read_text(
            encoding="utf-8"))["panels"] for b in p["bubbles"]}
        cache = {}
        for bid, x in e["balon"].items():
            if not x["ekor"]:
                continue
            pn, bb = boxes[bid]
            if pn not in cache:
                cache[pn] = read_image_np(Path("panels") / f.stem / pn)[..., 0]
            x["ujung"], x["pangkal"] = ujung(cache[pn], x["ekor"], bb)
            n += 1
        f.write_text(json.dumps(e, ensure_ascii=False), encoding="utf-8")
    print(f"{n} ekor dihitung ulang", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chapters", default="", help="mis. ch100-ch110 (kosong = semua di output_speaker_vf)")
    ap.add_argument("--match-thresh", type=float, default=0.5, help="containment teks Magi ke balon (sama dengan link_speakers)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--ujung_saja", action="store_true", help="hanya hitung ulang ujung/pangkal dari kotak ekor tersimpan")
    a = ap.parse_args()
    if a.ujung_saja:
        ujung_saja()
        return
    files = sorted(Path("output_speaker_vf").glob("ch*.json"))
    if a.chapters:
        lo, hi = a.chapters.split("-")
        files = [f for f in files if lo <= f.stem <= hi]
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [f for f in files if a.overwrite or not (OUT / f"{f.stem}.json").exists()]
    print(f"{len(files)} chapter, {len(todo)} perlu diproses", flush=True)
    if not todo:
        return
    import torch
    from transformers import AutoModel
    magi = AutoModel.from_pretrained("ragavsachdeva/magiv2", trust_remote_code=True).cuda().eval()
    tot = {"balon": 0, "dicocokkan": 0, "berekor": 0, "panel": 0, "panel_beda_tokoh": 0}
    for f in todo:
        d = json.loads(f.read_text(encoding="utf-8"))
        out = {"balon": {}, "panel": {}}
        for p in d["panels"]:
            if not p["bubbles"]:
                continue
            img = read_image_np(Path("panels") / f.stem / p["panel"]); gray = img[..., 0]
            with torch.no_grad():
                r = magi.predict_detections_and_associations([img])[0]
            chars = [[round(float(v)) for v in c[:4]] for c in r["characters"]]
            same = None if "magi_characters" not in p else chars == [m["box"] for m in p["magi_characters"]]
            texts, tails = r["texts"], [[round(float(v)) for v in t[:4]] for t in r["tails"]]
            out["panel"][p["panel"]] = {"ekor": tails, "cocok_tokoh": same}
            tot["panel"] += same is not None; tot["panel_beda_tokoh"] += same is False
            tail_of = {int(t): int(k) for t, k in r["text_tail_associations"]}
            best = {}                                     # balon -> (containment, indeks teks Magi)
            for t_idx, tb in enumerate(texts):
                tb = [float(v) for v in tb[:4]]
                bi, s = None, 0.0
                for i, b in enumerate(p["bubbles"]):
                    c = containment(tb, b["box"])
                    if c > s:
                        bi, s = i, c
                if bi is not None and s >= a.match_thresh and s > best.get(bi, (0, None))[0]:
                    best[bi] = (s, t_idx)
            tot["balon"] += len(p["bubbles"])
            for bi, (s, t_idx) in best.items():
                b = p["bubbles"][bi]
                e = {"teks_magi": [round(float(v)) for v in texts[t_idx][:4]], "cocok": round(s, 3), "ekor": None, "ujung": None, "pangkal": None}
                if t_idx in tail_of:
                    e["ekor"] = tails[tail_of[t_idx]]
                    e["ujung"], e["pangkal"] = ujung(gray, e["ekor"], b["box"])
                    tot["berekor"] += 1
                out["balon"][b["id"]] = e
                tot["dicocokkan"] += 1
        (OUT / f"{f.stem}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        nb = sum(len(p["bubbles"]) for p in d["panels"])
        print(f"{f.stem}: {nb} balon, dicocokkan {len(out['balon'])}, berekor "
              f"{sum(e['ekor'] is not None for e in out['balon'].values())}", flush=True)
    print(f"\nselesai: {tot['balon']} balon | dicocokkan ke teks Magi {tot['dicocokkan']} | berekor {tot['berekor']} | "
          f"panel dengan kotak tokoh berbeda dari magi_characters {tot['panel_beda_tokoh']}/{tot['panel']}", flush=True)


if __name__ == "__main__":
    main()
