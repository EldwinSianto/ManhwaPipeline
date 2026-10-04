"""
compare_embed_region.py — bandingkan hasil clustering identitas dari
beberapa run magi_online.py dengan --embed-region berbeda.

Tanpa label kebenaran, satu-satunya cara jujur menilai adalah melihat
mana crop yang dikelompokkan bersama, lalu memutuskan dengan mata.
Script ini menyusun contact sheet berdampingan supaya keputusan itu
cepat, bukan menggantikannya.

Pakai:
    python compare_embed_region.py output\\crops_full output\\crops_face output\\crops_facepad
    python compare_embed_region.py output\\crops_* --out banding.png
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

IMG_EXT = {".png", ".jpg", ".jpeg", ".webp"}
ROW_H = 150
PAD = 5
LABEL_H = 22
HEADER_H = 30


def load_groups(root: Path):
    """{identitas: [path, ...]} dari folder crop."""
    groups = defaultdict(list)
    for f in sorted(root.rglob("*")):
        if f.suffix.lower() in IMG_EXT and f.parent != root:
            groups[f.parent.name].append(f)
    return dict(groups)


def render_run(root: Path, max_idents=14):
    groups = load_groups(root)
    if not groups:
        return None, {}

    # Identitas dengan crop terbanyak ditaruh dulu — di situlah
    # pencampuran identitas paling mungkin terlihat.
    order = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    shown = order[:max_idents]

    rows = []
    for ident, files in shown:
        ims = []
        for f in files[:8]:
            im = Image.open(f).convert("RGB")
            w = max(1, int(im.width * ROW_H / im.height))
            ims.append(im.resize((w, ROW_H)))
        width = sum(i.width + PAD for i in ims) + PAD
        row = Image.new("RGB", (width, ROW_H + LABEL_H), (28, 28, 30))
        d = ImageDraw.Draw(row)
        flag = "  <-- CEK" if len(files) > 1 else ""
        d.text((PAD, 5), f"{ident}  ({len(files)}){flag}",
               fill=(255, 210, 90) if len(files) > 1 else (170, 170, 170))
        x = PAD
        for im in ims:
            row.paste(im, (x, LABEL_H))
            x += im.width + PAD
        rows.append(row)

    W = max(r.width for r in rows)
    H = sum(r.height + PAD for r in rows) + HEADER_H
    panel = Image.new("RGB", (W, H), (18, 18, 20))
    d = ImageDraw.Draw(panel)
    n_multi = sum(1 for _, f in groups.items() if len(f) > 1)
    n_crop = sum(len(f) for f in groups.values())
    d.text((PAD, 8),
           f"{root.name}   identitas={len(groups)}  crop={n_crop}  "
           f"identitas>1crop={n_multi}",
           fill=(120, 220, 255))
    y = HEADER_H
    for r in rows:
        panel.paste(r, (0, y))
        y += r.height + PAD

    stats = {"identitas": len(groups), "crop": n_crop, "multi": n_multi,
             "groups": groups}
    return panel, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="folder crop dari tiap run")
    ap.add_argument("--out", default="banding_embed_region.png")
    ap.add_argument("--max-idents", type=int, default=14)
    args = ap.parse_args()

    roots = [Path(d) for d in args.dirs]
    missing = [r for r in roots if not r.exists()]
    if missing:
        sys.exit("Folder tidak ada: " + ", ".join(str(m) for m in missing))

    panels, all_stats = [], []
    for r in roots:
        p, s = render_run(r, args.max_idents)
        if p is None:
            print(f"  {r.name}: kosong, dilewati")
            continue
        panels.append(p)
        all_stats.append((r.name, s))

    if not panels:
        sys.exit("Tidak ada crop di folder mana pun.")

    print(f'{"run":<24}{"identitas":>11}{"crop":>7}{"crop/identitas":>16}')
    print("-" * 58)
    for name, s in all_stats:
        ratio = s["crop"] / s["identitas"] if s["identitas"] else 0
        print(f'{name:<24}{s["identitas"]:>11}{s["crop"]:>7}{ratio:>16.2f}')

    print("\nCatatan membaca angka di atas:")
    print("  crop/identitas TINGGI belum tentu bagus — bisa berarti banyak")
    print("  orang berbeda tergabung jadi satu. Angka RENDAH juga belum tentu")
    print("  buruk — bisa berarti tiap crop jadi identitas sendiri. Angka ini")
    print("  tidak bisa memutuskan; contact sheet-nya yang memutuskan.")

    W = max(p.width for p in panels)
    H = sum(p.height + 16 for p in panels)
    sheet = Image.new("RGB", (W, H), (60, 60, 70))
    y = 0
    for p in panels:
        sheet.paste(p, (0, y))
        y += p.height + 16
    sheet.save(args.out)
    print(f"\ncontact sheet -> {Path(args.out).resolve()}")
    print("Baris bertanda 'CEK' berisi >1 crop: pastikan semuanya orang yang sama.")


if __name__ == "__main__":
    main()
