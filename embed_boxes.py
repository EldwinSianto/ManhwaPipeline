"""
embed_boxes.py — embedding magiv2-crop-embedder untuk SEMUA kotak tokoh MAGI di output_speaker_vf + gambar galeri.

Crop = kotak tubuh penuh (sama dengan characters/galeri), tanpa deteksi ulang dan tanpa face filter: kotaknya sudah ada
di magi_characters tiap panel. Dipakai weak_assoc.py untuk label asosiasi otomatis ch061-217.

  .venv-magi/Scripts/python.exe embed_boxes.py
  .venv-magi/Scripts/python.exe embed_boxes.py --galeri     # hanya galeri (setelah menambah gambar tokoh baru)
  -> assoc_data/box_emb.npy [N,768] (L2) + box_index.json [[chapter, panel, indeks magi_characters], ...]
     assoc_data/gal_emb.npy [M,768] (L2) + gal_index.json [[nama, chapter, img], ...]
"""
import argparse, json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel

OUT = Path("assoc_data")
BS = 128


def crop(im, box):
    x1, y1, x2, y2 = box
    c = im.crop((max(0, int(x1)), max(0, int(y1)), min(im.width, int(x2)), min(im.height, int(y2))))
    if c.width < 8 or c.height < 8:
        return None
    c.thumbnail((400, 400))
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--galeri", action="store_true", help="hanya embed ulang galeri, kotak MAGI tidak disentuh")
    a = ap.parse_args()
    emb = AutoModel.from_pretrained("ragavsachdeva/magiv2-crop-embedder", trust_remote_code=True).cuda().eval()

    def run(imgs):
        with torch.no_grad():
            e = emb(imgs, batch_size=BS).float().cpu().numpy()
        n = np.linalg.norm(e, axis=1, keepdims=True); n[n == 0] = 1
        return e / n

    idx, chunks, buf, kbuf = [], [], [], []

    def flush():
        if buf:
            chunks.append(run(buf)); idx.extend(kbuf); buf.clear(); kbuf.clear()

    files = [] if a.galeri else sorted(Path("output_speaker_vf").glob("ch*.json"))
    for fi, f in enumerate(files):
        d = json.loads(f.read_text(encoding="utf-8"))
        for j, p in enumerate(d["panels"]):
            ms = p.get("magi_characters") or []
            if not ms:
                continue
            path = Path("panels") / f.stem / p["panel"]
            if not path.exists():
                continue
            im = Image.open(path).convert("RGB")
            for i, m in enumerate(ms):
                c = crop(im, m["box"])
                if c is not None:
                    buf.append(c); kbuf.append([f.stem, j, i])
            if len(buf) >= BS:
                flush()
        if fi % 20 == 0:
            print(f"{f.stem}: {len(idx) + len(buf)} kotak", flush=True)
    flush()
    if not a.galeri:
        np.save(OUT / "box_emb.npy", np.vstack(chunks).astype(np.float32))
        json.dump(idx, open(OUT / "box_index.json", "w", encoding="utf-8"))
        print(f"kotak: {len(idx)}", flush=True)

    gal = json.load(open("characters/galeri.json", encoding="utf-8"))
    gidx, gim = [], []
    for nm, items in gal.items():
        for it in items:
            if it["src"] == "wiki" or not Path(it["img"]).exists():   # potret wiki beda gaya gambar, tidak dipakai
                continue
            gim.append(Image.open(it["img"]).convert("RGB")); gidx.append([nm, it["chapter"], it["img"]])
    np.save(OUT / "gal_emb.npy", run(gim).astype(np.float32))
    json.dump(gidx, open(OUT / "gal_index.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"galeri: {len(gidx)} gambar, {len({g[0] for g in gidx})} tokoh", flush=True)


if __name__ == "__main__":
    main()
