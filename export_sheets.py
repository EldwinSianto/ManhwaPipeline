"""
export_sheets.py — buat lembar kontak per cluster (satu PNG per cluster)
lalu bungkus jadi satu zip kecil untuk dikirim dan diperiksa.

Tiap lembar berisi crop TERDEKAT ke pusat cluster (untuk mengenali siapa
orangnya) dan crop TERJAUH (tempat crop salah orang biasanya bersembunyi).
Bagian tengah dilewati karena paling aman.

Pakai:
    python export_sheets.py --pass1 output\\pass1 --pass2 output\\pass2
    python export_sheets.py --pass1 output\\pass1 --pass2 output\\pass2 --top 30
    python export_sheets.py ... --clusters 0 3 17      (cluster tertentu saja)
"""

import argparse
import json
import sys
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

THUMB_H = 110
PAD = 6
HEADER = 34
MAX_W = 1600


def font(size):
    for name in ("malgun.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def thumb(path, sim, far):
    try:
        im = Image.open(path).convert("RGB")
    except Exception:
        im = Image.new("RGB", (80, THUMB_H), (200, 60, 60))
    w = max(1, int(im.width * THUMB_H / im.height))
    im = im.resize((min(w, 260), THUMB_H))
    d = ImageDraw.Draw(im)
    label = f"{sim:.2f}"
    d.rectangle((0, THUMB_H - 15, im.width, THUMB_H), fill=(22, 24, 27))
    d.text((3, THUMB_H - 14), label, fill=(255, 255, 255), font=font(11))
    if far:
        d.rectangle((0, THUMB_H - 3, im.width, THUMB_H), fill=(74, 168, 219))
    return im


def sheet(title, items):
    """items: list of (PIL.Image) ; baris dibungkus pada MAX_W."""
    rows, cur, cur_w = [], [], PAD
    for im in items:
        if im is None:                      # penanda celah
            if cur:
                rows.append(cur)
            rows.append(None)
            cur, cur_w = [], PAD
            continue
        if cur and cur_w + im.width + PAD > MAX_W:
            rows.append(cur)
            cur, cur_w = [], PAD
        cur.append(im)
        cur_w += im.width + PAD
    if cur:
        rows.append(cur)

    GAP_H = 22
    H = HEADER + sum((THUMB_H + PAD) if r else GAP_H for r in rows) + PAD
    W = max([PAD + sum(i.width + PAD for i in r) for r in rows if r] + [600])
    out = Image.new("RGB", (W, H), (238, 240, 242))
    d = ImageDraw.Draw(out)
    d.rectangle((0, 0, W, HEADER - 6), fill=(22, 24, 27))
    d.text((PAD, 7), title, fill=(255, 255, 255), font=font(15))
    y = HEADER
    for r in rows:
        if r is None:
            d.text((PAD, y + 3), "... bagian tengah dilewati ... (di bawah ini: TERJAUH dari pusat)",
                   fill=(91, 97, 104), font=font(12))
            y += GAP_H
            continue
        x = PAD
        for im in r:
            out.paste(im, (x, y))
            x += im.width + PAD
        y += THUMB_H + PAD
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pass1", required=True)
    ap.add_argument("--pass2", required=True)
    ap.add_argument("--top", type=int, default=20, help="jumlah cluster terbesar")
    ap.add_argument("--clusters", type=int, nargs="*", default=None,
                    help="id cluster tertentu (menggantikan --top)")
    ap.add_argument("--head", type=int, default=10, help="crop terdekat per cluster")
    ap.add_argument("--tail", type=int, default=30, help="crop terjauh per cluster")
    ap.add_argument("--out", default=None, help="folder output (default: <pass2>/sheets)")
    args = ap.parse_args()

    p1, p2 = Path(args.pass1), Path(args.pass2)
    cl_path = p2 / "clusters.json"
    if not cl_path.exists():
        sys.exit(f"Tidak ada {cl_path}. Jalankan pass2_cluster.py dulu.")
    cl = json.loads(cl_path.read_text(encoding="utf-8"))
    rows = json.loads((p1 / "index.json").read_text(encoding="utf-8"))["rows"]
    crops = p1 / "crops"

    clusters = cl["clusters"]
    if args.clusters:
        wanted = set(args.clusters)
        clusters = [c for c in clusters if c["id"] in wanted]
    else:
        clusters = clusters[: args.top]
    if not clusters:
        sys.exit("Tidak ada cluster yang cocok.")

    out = Path(args.out) if args.out else p2 / "sheets"
    out.mkdir(parents=True, exist_ok=True)
    written = []

    for c in clusters:
        r, s = c["rows"], c["sims"]
        n = len(r)
        far_cut = sorted(s)[max(0, int(n * 0.15) - 1)] if n > 3 else -9
        if n <= args.head + args.tail:
            pick = list(range(n))
            gap_at = None
        else:
            pick = list(range(args.head)) + list(range(n - args.tail, n))
            gap_at = args.head
        items = []
        for k, i in enumerate(pick):
            if gap_at is not None and k == gap_at:
                items.append(None)
            src = crops / rows[r[i]].get("crop", "")
            items.append(thumb(src, s[i], s[i] <= far_cut))
        name = f" | nama: {c['name']}" if c.get("name") else ""
        chaps = c["chapters"]
        span = f"{chaps[0]}..{chaps[-1]}" if len(chaps) > 2 else ", ".join(chaps)
        title = (f"cluster {c['id']} | {n} crop | {len(chaps)} chapter ({span}){name}")
        path = out / f"cluster_{c['id']:03d}.png"
        sheet(title, items).save(path, optimize=True)
        written.append(path)
        print(f"  {path.name}  ({n} crop)")

    # sampel noise, supaya bisa dicek apakah karakter utama banyak tertinggal
    noise = cl.get("noise", [])
    if noise:
        step = max(1, len(noise) // 40)
        sample = noise[::step][:40]
        items = [thumb(crops / rows[i].get("crop", ""), 0.0, False) for i in sample]
        path = out / "noise_sample.png"
        sheet(f"sampel noise | {len(sample)} dari {len(noise)} crop tak ter-cluster",
              items).save(path, optimize=True)
        written.append(path)
        print(f"  {path.name}")

    zpath = out.parent / "sheets.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in written:
            z.write(p, p.name)
    mb = zpath.stat().st_size / 1e6
    print(f"\n{len(written)} lembar -> {zpath.resolve()}  ({mb:.1f} MB)")
    print("Angka di bawah tiap crop = kemiripan ke pusat cluster.")
    print("Garis biru = 15% terjauh dari pusat.")


if __name__ == "__main__":
    main()
