"""
check_face_filter.py — uji apakah face detector mampu memisahkan karakter
asli (berwajah) dari figuran kerumunan (wajah kosong / tanpa kepala).

JANGAN dipasang ke pipeline sebelum script ini menunjukkan pemisahan yang
bersih. Model face detector dilatih di ilustrasi anime berwarna; manhwa
grayscale bergaya realis adalah domain yang berbeda dan bisa gagal.

Install sekali:
    pip install dghs-imgutils

Pakai:
    python check_face_filter.py output\\test_crops
    python check_face_filter.py output\\test_crops --conf 0.15
    python check_face_filter.py output\\test_crops --save-sheet
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXT = {".png", ".jpg", ".jpeg", ".webp"}

# Aturan geometri dari analisis 39 crop ch006 (5 panel).
# Sengaja dipisah supaya bisa dibandingkan dengan hasil face detector.
AREA_HARD_KPX = 40.0     # di atas ini: lolos tanpa syarat ink
AREA_SOFT_KPX = 20.0     # antara soft dan hard: butuh ink tinggi
INK_MIN = 0.60


def ink_ratio(pil_img):
    g = np.asarray(pil_img.convert("L"))
    return float((g < 240).mean())


def geometry_keep(w, h, ink):
    kpx = w * h / 1000.0
    if kpx >= AREA_HARD_KPX:
        return True
    if kpx >= AREA_SOFT_KPX and ink >= INK_MIN:
        return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("crops_dir", help="folder crop (berisi subfolder per identitas)")
    ap.add_argument("--conf", type=float, default=0.25,
                    help="conf_threshold face detector (turunkan kalau tidak ada "
                         "wajah terdeteksi sama sekali)")
    ap.add_argument("--level", default="s", choices=["n", "s", "m", "x"],
                    help="ukuran model imgutils")
    ap.add_argument("--save-sheet", action="store_true",
                    help="simpan contact sheet crop yang DITOLAK face detector "
                         "supaya bisa dicek manual")
    args = ap.parse_args()

    root = Path(args.crops_dir)
    if not root.exists():
        sys.exit(f"Folder tidak ada: {root}")

    try:
        from imgutils.detect import detect_faces
    except ImportError:
        sys.exit("Belum terpasang. Jalankan: pip install dghs-imgutils")

    files = sorted(f for f in root.rglob("*") if f.suffix.lower() in IMG_EXT)
    if not files:
        sys.exit(f"Tidak ada gambar di {root}")

    print(f"Model     : imgutils anime_face_detection (level={args.level})")
    print(f"conf      : {args.conf}")
    print(f"Crop      : {len(files)} file\n")

    rows = []
    for f in files:
        img = Image.open(f).convert("RGB")
        w, h = img.size
        ink = ink_ratio(img)

        try:
            dets = detect_faces(img, level=args.level, conf_threshold=args.conf)
        except Exception as e:
            sys.exit(f"Face detector gagal di {f.name}: {e}")

        if dets:
            best = max(dets, key=lambda d: d[2])
            (fx1, fy1, fx2, fy2), _, score = best
            face_frac = ((fx2 - fx1) * (fy2 - fy1)) / (w * h)
        else:
            score, face_frac = 0.0, 0.0

        rows.append({
            "ident": f.parent.name,
            "file": f.name,
            "path": f,
            "w": w, "h": h,
            "kpx": w * h / 1000.0,
            "ink": ink,
            "nface": len(dets),
            "score": float(score),
            "face_frac": float(face_frac),
            "geo": geometry_keep(w, h, ink),
        })

    hdr = (f'{"ident":<9}{"file":<22}{"w":>5}{"h":>6}{"kpx":>8}{"ink":>6}'
           f'{"nface":>7}{"score":>7}{"face%":>7}{"geo":>5}')
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f'{r["ident"]:<9}{r["file"]:<22}{r["w"]:>5}{r["h"]:>6}'
              f'{r["kpx"]:>8.1f}{r["ink"]:>6.2f}{r["nface"]:>7}'
              f'{r["score"]:>7.2f}{r["face_frac"]*100:>6.1f}%'
              f'{"Y" if r["geo"] else "n":>5}')

    n = len(rows)
    with_face = [r for r in rows if r["nface"] > 0]
    print("\n" + "=" * 60)
    print(f"crop dengan wajah terdeteksi : {len(with_face)}/{n}")
    print(f"crop lolos aturan geometri   : {sum(r['geo'] for r in rows)}/{n}")

    if not with_face:
        print("\nTIDAK ADA wajah terdeteksi sama sekali.")
        print("Coba --conf 0.1. Kalau tetap nol, detektor ini tidak cocok untuk")
        print("gaya gambar manhwa-mu dan opsi face filter gugur.")
        return

    scores = sorted((r["score"] for r in with_face), reverse=True)
    print(f"\nsebaran score wajah (tertinggi -> terendah):")
    print("  " + ", ".join(f"{s:.2f}" for s in scores))

    # Silang antara dua metode: di sinilah ketidaksepakatan terlihat.
    both = [r for r in rows if r["nface"] > 0 and r["geo"]]
    face_only = [r for r in rows if r["nface"] > 0 and not r["geo"]]
    geo_only = [r for r in rows if r["nface"] == 0 and r["geo"]]
    neither = [r for r in rows if r["nface"] == 0 and not r["geo"]]

    print(f"\nsilang face-detector vs geometri:")
    print(f"  lolos keduanya        : {len(both)}")
    print(f"  hanya face detector   : {len(face_only)}")
    print(f"  hanya geometri        : {len(geo_only)}")
    print(f"  ditolak keduanya      : {len(neither)}")

    if geo_only:
        print("\n  Lolos geometri tapi TANPA wajah (kandidat crop badan/tangan):")
        for r in geo_only:
            print(f"    {r['ident']}/{r['file']}  {r['w']}x{r['h']}")
    if face_only:
        print("\n  Ada wajah tapi gagal geometri (geometri mungkin terlalu ketat):")
        for r in face_only:
            print(f"    {r['ident']}/{r['file']}  {r['w']}x{r['h']} score={r['score']:.2f}")

    if args.save_sheet:
        rejected = [r for r in rows if r["nface"] == 0]
        if rejected:
            H = 260
            ims = []
            for r in rejected[:24]:
                im = Image.open(r["path"]).convert("RGB")
                ims.append(im.resize((max(1, int(im.width * H / im.height)), H)))
            W = sum(i.width + 8 for i in ims)
            sheet = Image.new("RGB", (W, H), (255, 0, 0))
            x = 0
            for i in ims:
                sheet.paste(i, (x, 0))
                x += i.width + 8
            out = root.parent / "rejected_sheet.png"
            sheet.save(out)
            print(f"\ncontact sheet crop TANPA wajah -> {out.resolve()}")
            print("Cek manual: kalau di situ ada karakter asli, detektornya meleset.")


if __name__ == "__main__":
    main()
