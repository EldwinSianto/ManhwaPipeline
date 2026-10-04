"""
Cek key apa saja yang dikeluarkan Magi dari predict_detections_and_associations.
Tujuan: memastikan ada/tidaknya face/head bbox.

Pakai:
    python check_magi_keys.py path\\ke\\panel.jpg
    python check_magi_keys.py path\\ke\\panel.jpg --model ragavsachdeva/magiv2
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel

DEFAULT_MODEL = "ragavsachdeva/magiv2"


def detect_model_id(source="magi_online.py"):
    """Ambil model id detector dari magi_online.py kalau ada."""
    p = Path(source)
    if not p.exists():
        return None
    text = p.read_text(encoding="utf-8", errors="ignore")
    ids = re.findall(r'from_pretrained\(\s*["\']([^"\']+)["\']', text)
    for i in ids:
        if "magi" in i.lower():
            return i
    return ids[-1] if ids else None


def describe(value, indent=2):
    pad = " " * indent
    if isinstance(value, dict):
        print(f"{pad}dict dengan key: {list(value.keys())}")
        return
    if isinstance(value, (list, tuple)):
        print(f"{pad}{type(value).__name__}, panjang {len(value)}")
        if value:
            first = value[0]
            print(f"{pad}  elemen[0]: {type(first).__name__} = {repr(first)[:200]}")
        return
    if isinstance(value, np.ndarray):
        print(f"{pad}ndarray shape={value.shape} dtype={value.dtype}")
        print(f"{pad}  contoh: {repr(value.flatten()[:8])}")
        return
    if torch.is_tensor(value):
        print(f"{pad}tensor shape={tuple(value.shape)} dtype={value.dtype}")
        return
    print(f"{pad}{type(value).__name__} = {repr(value)[:200]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", help="path ke satu panel (jpg/png)")
    ap.add_argument("--model", default=None, help="model id Magi")
    ap.add_argument("--source", default="magi_online.py",
                    help="file yang dibaca untuk auto-deteksi model id")
    args = ap.parse_args()

    img_path = Path(args.image)
    if not img_path.exists():
        sys.exit(f"File tidak ditemukan: {img_path}")

    model_id = args.model or detect_model_id(args.source) or DEFAULT_MODEL
    print(f"Model    : {model_id}")
    print(f"Panel    : {img_path}")
    print(f"CUDA     : {torch.cuda.is_available()}")
    print("-" * 60)

    model = AutoModel.from_pretrained(model_id, trust_remote_code=True).eval()
    if torch.cuda.is_available():
        model = model.cuda()

    img = np.array(Image.open(img_path).convert("L").convert("RGB"))

    with torch.no_grad():
        out = model.predict_detections_and_associations([img])

    res = out[0]
    print(f"Tipe hasil: {type(res).__name__}")

    if not isinstance(res, dict):
        print("Bukan dict. Atribut publik:")
        for name in [a for a in dir(res) if not a.startswith("_")]:
            print("  -", name)
        return

    keys = list(res.keys())
    print(f"\nJumlah key: {len(keys)}")
    print("KEYS:", keys)
    print("-" * 60)

    for k in keys:
        print(f"\n[{k}]")
        describe(res[k])

    print("\n" + "=" * 60)
    face_like = [k for k in keys
                 if any(t in k.lower() for t in ("face", "head", "portrait"))]
    if face_like:
        print(f"Ada key mirip wajah: {face_like}")
    else:
        print("Tidak ada key face/head. Opsi face box dari Magi tidak tersedia.")


if __name__ == "__main__":
    main()
