"""
make_cards.py — buat kartu gambar per bubble untuk memeriksa label speaker satu chapter.

Tiap kartu: potongan strip webtoon di sekitar bubble (potongan sebelum/sesudahnya ikut ditumpuk, jadi
speaker di potongan lain tetap terlihat). Kotak BIRU = bubble yang dicek, kotak HIJAU = speaker yang
sekarang tertulis di JSON, kotak MERAH = karakter lain hasil Magi (nama dari names.json; 'noface' = wajah
tidak terdeteksi). Header kartu: ID bubble, speaker di JSON [sumber], teks.
Kartu disusun --per-sheet buah per gambar: OUT/<chapter>_cards/sheet_NN.png

  python make_cards.py ch007
  python make_cards.py ch007 --dir output_speaker_vf --panels panels --out cards
  python make_cards.py ch007 --only-unnamed        # hanya bubble UNK / tanpa speaker
"""
import argparse, json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONTS = ("malgunbd.ttf", "NanumGothicBold.ttf", "NotoSansCJK-Bold.ttc",
         "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
         "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
         "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf", "DejaVuSans-Bold.ttf")

GREEN, RED, BLUE = (0, 170, 0), (230, 0, 0), (20, 90, 230)


def load_font(size):
    for f in FONTS:
        try:
            return ImageFont.truetype(f, size)
        except Exception:
            pass
    print("PERINGATAN: font Korea tidak ditemukan; huruf Hangul akan tampil sebagai kotak. "
          "Pasang NanumGothic / Noto Sans CJK atau isi FONTS di make_cards.py.")
    return ImageFont.load_default()


def is_named(name):
    return bool(name) and not str(name).startswith("UNK")


def build_card(panels, k, bubble, root, chapter, margin, width, fonts, label=None):
    """Satu kartu untuk bubble di potongan k. label: fungsi opsional untuk mengubah teks nama di kotak."""
    layers, y, off = [], 0, 0
    for j in (k - 1, k, k + 1):
        if 0 <= j < len(panels):
            h = panels[j].get("height", 1600)
            layers.append((j, y, panels[j]))
            if j == k:
                off = y
            y += h
    bx = [bubble["box"][0], bubble["box"][1] + off, bubble["box"][2], bubble["box"][3] + off]
    y0, y1 = max(0, bx[1] - margin), min(y, bx[3] + margin)

    canvas = Image.new("RGB", (690, int(y1 - y0)), "white")
    for j, ly, q in layers:
        path = root / chapter / q["panel"]
        if path.exists() and ly + q.get("height", 1600) > y0 and ly < y1:
            canvas.paste(Image.open(path).convert("RGB"), (0, int(ly - y0)))
    d = ImageDraw.Draw(canvas)

    sb = bubble.get("speaker_box")
    for j, ly, q in layers:
        for c in q.get("magi_characters", []):
            x1, a, x2, e = c["box"]
            a, e = a + ly - y0, e + ly - y0
            if e < 0 or a > canvas.height:
                continue
            is_json = bool(sb) and j == k and sum(abs(u - v) for u, v in zip(c["box"], sb)) <= 12
            col = GREEN if is_json else RED
            d.rectangle([x1, a, x2, e], outline=col, width=6 if is_json else 3)
            name = str(c["name"]).replace("UNK_noface", "noface")
            if label:
                name = label(name)
            d.rectangle([x1, a, x1 + d.textlength(name, font=fonts[0]) + 8, a + 30], fill=col)
            d.text((x1 + 4, a), name, fill="white", font=fonts[0])
    if sb:   # speaker di JSON yang bukan kotak Magi (mis. di potongan lain): garis tipis hijau
        d.rectangle([sb[0], sb[1] + off - y0, sb[2], sb[3] + off - y0], outline=GREEN, width=2)
    d.rectangle([bx[0], bx[1] - y0, bx[2], bx[3] - y0], outline=BLUE, width=5)
    for j, ly, q in layers[1:]:
        d.line([0, ly - y0, 690, ly - y0], fill=(120, 120, 120), width=3)

    canvas = canvas.resize((width, int(canvas.height * width / 690)))
    head = Image.new("RGB", (width, 92), (25, 25, 35))
    hd = ImageDraw.Draw(head)
    sp = bubble.get("speaker")
    text = (bubble.get("text") or "").replace("\n", " ")
    hd.text((6, 2), bubble["id"].replace(chapter + "_", ""), fill="yellow", font=fonts[1])
    hd.text((6, 26), f"JSON: {sp}  [{bubble.get('speaker_source')}]",
            fill=(120, 255, 120) if is_named(sp) else (255, 160, 160), font=fonts[1])
    hd.text((6, 52), text[:30], fill="white", font=fonts[1])
    if len(text) > 30:
        hd.text((6, 72), text[30:60], fill="white", font=fonts[2])
    card = Image.new("RGB", (width + 8, head.height + canvas.height + 8), "white")
    card.paste(head, (4, 4))
    card.paste(canvas, (4, head.height + 4))
    return card


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("chapter", help="mis. ch007")
    ap.add_argument("--dir", default="output_speaker_vf")
    ap.add_argument("--panels", default="panels")
    ap.add_argument("--out", default="cards")
    ap.add_argument("--margin", type=int, default=330, help="konteks atas/bawah bubble (px, skala asli)")
    ap.add_argument("--width", type=int, default=520, help="lebar tiap kartu (px)")
    ap.add_argument("--per-sheet", type=int, default=3)
    ap.add_argument("--only-unnamed", action="store_true", help="hanya bubble tanpa speaker bernama")
    a = ap.parse_args()

    data = json.loads((Path(a.dir) / f"{a.chapter}.json").read_text(encoding="utf-8"))
    panels, root = data["panels"], Path(a.panels)
    fonts = (load_font(26), load_font(20), load_font(18))

    cards = []
    for k, p in enumerate(panels):
        for b in p["bubbles"]:
            if b["class"] != "dialog_bubble" or not (b.get("text") or "").strip():
                continue
            if a.only_unnamed and is_named(b.get("speaker")):
                continue
            cards.append(build_card(panels, k, b, root, a.chapter, a.margin, a.width, fonts))

    out = Path(a.out) / f"{a.chapter}_cards"
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for i in range(0, len(cards), a.per_sheet):
        grp = cards[i:i + a.per_sheet]
        sheet = Image.new("RGB", ((a.width + 8) * a.per_sheet, max(c.height for c in grp)), (240, 240, 240))
        for q, c in enumerate(grp):
            sheet.paste(c, (q * (a.width + 8), 0))
        sheet.save(out / f"sheet_{n:02d}.png")
        n += 1
    print(f"{len(cards)} kartu, {n} lembar -> {out}")


if __name__ == "__main__":
    main()
