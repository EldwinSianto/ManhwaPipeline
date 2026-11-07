"""
deteksi_kepala.py — kepala di setiap kotak tokoh MAGI (output_speaker_vf), untuk pengenal tokoh "kepala dulu, baru badan".

Detektor: imgutils detect_heads (deepghs, head_detect_v2.0_s, YOLO gaya anime), dijalankan pada crop kotak + 10%.
Cek 72 kotak acak ch191-217 (annotations/cek_kepala): 45 terdeteksi, 1 salah (balon dikira kepala), ~88% kepala yang
tampak tertangkap; kotak tanpa kepala (kaki, siluet, potongan) umumnya benar "tidak ada".
Kotak MAGI sering memuat orang di sebelahnya -> "pilih" = kepala milik kotak itu: pusatnya di dalam kotak (x) dan di
70% atas kotak (y), skor = yakin * sqrt(luas). Tidak ada yang lolos -> null (pakai badan saja).

  .venv-head\\Scripts\\python deteksi_kepala.py          # semua chapter; yang sudah ada dilewati
  (.venv-head: pip install dghs-imgutils "onnxruntime-gpu[cuda,cudnn]" — tanpa paket onnxruntime CPU, yang menutupi GPU)
-> assoc_data/kepala.json {"ch|panel|i": {"kepala": [[x1,y1,x2,y2,yakin], ...], "pilih": [x1,y1,x2,y2] | null}}
   (koordinat panel). Dipakai train_ident.py --kepala assoc_data/kepala.json.
"""
import argparse, json, time
from pathlib import Path

import onnxruntime
from PIL import Image

onnxruntime.preload_dlls()          # CUDA/cuDNN dari paket onnxruntime-gpu[cuda,cudnn]; tanpa ini jatuh ke CPU
from imgutils.detect import detect_heads  # noqa: E402

OUT = Path("assoc_data/kepala.json")


def pilih(dets, box):
    x1, y1, x2, y2 = box
    best, bs = None, 0.0
    for a, b, c, d, s in dets:
        cx, cy = (a + c) / 2, (b + d) / 2
        if x1 <= cx <= x2 and cy <= y1 + 0.7 * (y2 - y1):
            sc = s * ((c - a) * (d - b)) ** 0.5
            if sc > bs:
                best, bs = [a, b, c, d], sc
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="head_detect_v2.0_s")
    ap.add_argument("--yakin", type=float, default=0.4)
    a = ap.parse_args()
    hasil = json.load(open(OUT, encoding="utf-8")) if OUT.exists() else {}
    files = sorted(Path("output_speaker_vf").glob("ch*.json"))
    t0, n0 = time.time(), len(hasil)
    for f in files:
        P = json.loads(f.read_text(encoding="utf-8"))["panels"]
        todo = [(j, p, i, m["box"]) for j, p in enumerate(P) for i, m in enumerate(p.get("magi_characters") or [])
                if f"{f.stem}|{j}|{i}" not in hasil]
        if not todo:
            continue
        cache = {}
        for j, p, i, (x1, y1, x2, y2) in todo:
            if j not in cache:
                cache = {j: Image.open(Path("panels") / f.stem / p["panel"]).convert("RGB")}
            im = cache[j]
            px, py = (x2 - x1) * 0.1, (y2 - y1) * 0.1
            bx = (max(0, int(x1 - px)), max(0, int(y1 - py)), min(im.width, int(x2 + px)), min(im.height, int(y2 + py)))
            dets = []
            if bx[2] - bx[0] >= 8 and bx[3] - bx[1] >= 8:
                for (a_, b_, c_, d_), _, s in detect_heads(im.crop(bx), model_name=a.model, conf_threshold=a.yakin):
                    dets.append([a_ + bx[0], b_ + bx[1], c_ + bx[0], d_ + bx[1], round(float(s), 3)])
            hasil[f"{f.stem}|{j}|{i}"] = {"kepala": dets, "pilih": pilih(dets, (x1, y1, x2, y2))}
        json.dump(hasil, open(OUT, "w", encoding="utf-8"))
        n = len(hasil) - n0
        print(f"{f.stem}: {len(todo)} kotak | total {len(hasil)} | {n / max(1, time.time() - t0):.1f} kotak/dtk", flush=True)
    ada = sum(v["pilih"] is not None for v in hasil.values())
    print(f"selesai: {len(hasil)} kotak, kepala terpilih {ada} ({ada / max(1, len(hasil)):.0%})", flush=True)


if __name__ == "__main__":
    main()
