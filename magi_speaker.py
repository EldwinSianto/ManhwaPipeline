"""
magi_speaker.py — uji Magi v2 untuk speaker attribution di webtoon Korea.

Magi dipakai HANYA untuk: deteksi karakter, pencocokan identitas lewat
character bank, dan asosiasi teks->penutur.
OCR tetap punya lu (do_ocr=False), karena OCR Magi untuk bahasa Jepang.

Hasil Magi dicocokkan ke bbox YOLO di JSON pipeline lu, lalu field
`speaker` diisi.

Struktur folder character bank:
    characters/
      Yongjin/   img1.png img2.png img3.png
      Rina/      img1.png img2.png

Contoh pakai (Colab, butuh GPU):
    python magi_speaker.py \
        --pages    panels/ch006 \
        --chars    characters \
        --ocr-json output/ch006.json \
        --out      output/ch006_magi.json \
        --vis      output/vis_ch006

Mode evaluasi (bandingkan dengan chapter yang sudah dilabeli manual):
    python magi_speaker.py ... --gold output/ch006_manual.json
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}


def read_image(path):
    """Magi mengharapkan grayscale->RGB. Warna memang dibuang di sini."""
    with open(path, "rb") as f:
        return np.array(Image.open(f).convert("L").convert("RGB"))


def load_character_bank(chars_dir: Path):
    images, names = [], []
    for person in sorted(d for d in chars_dir.iterdir() if d.is_dir()):
        crops = [f for f in sorted(person.iterdir()) if f.suffix.lower() in IMG_EXT]
        if not crops:
            print(f"  ! {person.name}: tidak ada gambar, dilewati")
            continue
        for c in crops:
            images.append(read_image(c))
            names.append(person.name)
        print(f"  {person.name}: {len(crops)} gambar")
    if not images:
        raise SystemExit(f"Character bank kosong di {chars_dir}")
    return {"images": images, "names": names}


def containment(inner, outer):
    """Berapa bagian kotak `inner` yang berada di dalam `outer` (0..1).

    Dipakai karena kotak teks Magi lebih kecil dari kotak bubble YOLO,
    jadi IoU akan selalu rendah dan menyesatkan.
    """
    ax1, ay1, ax2, ay2 = inner
    bx1, by1, bx2, by2 = outer
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area = (ax2 - ax1) * (ay2 - ay1)
    return inter / area if area > 0 else 0.0


def match_speakers(page_result, bubbles, thresh):
    """
    Cocokkan kotak teks Magi -> bbox YOLO lu, lalu kembalikan
    {index_bubble: nama_penutur}.
    """
    texts = page_result.get("texts", [])
    names = page_result.get("character_names", [])
    assoc = page_result.get("text_character_associations", [])

    text_to_name = {}
    for pair in assoc:
        t_idx, c_idx = int(pair[0]), int(pair[1])
        if 0 <= c_idx < len(names):
            text_to_name[t_idx] = names[c_idx]

    out = {}
    for t_idx, tbox in enumerate(texts):
        name = text_to_name.get(t_idx)
        if name is None:
            continue
        tb = [float(v) for v in tbox[:4]]
        best_i, best_score = None, 0.0
        for i, b in enumerate(bubbles):
            score = containment(tb, b["box"])
            if score > best_score:
                best_i, best_score = i, score
        if best_i is not None and best_score >= thresh:
            # kalau satu bubble kena dua kotak teks, ambil yang paling nempel
            prev = out.get(best_i)
            if prev is None or best_score > prev[1]:
                out[best_i] = (name, best_score)
    return {i: v[0] for i, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", required=True, help="folder panel satu chapter")
    ap.add_argument("--chars", required=True, help="folder character bank")
    ap.add_argument("--ocr-json", required=True, help="JSON hasil pipeline_ocr.py")
    ap.add_argument("--out", required=True, help="JSON keluaran dengan speaker terisi")
    ap.add_argument("--vis", default=None, help="folder untuk gambar visualisasi Magi")
    ap.add_argument("--gold", default=None, help="JSON berlabel manual, untuk evaluasi")
    ap.add_argument("--match-thresh", type=float, default=0.5,
                    help="ambang containment kotak teks Magi di dalam bbox YOLO")
    ap.add_argument("--max-pages", type=int, default=0,
                    help="batasi jumlah halaman (0 = semua). Pakai kalau VRAM kurang.")
    args = ap.parse_args()

    pages_dir = Path(args.pages)
    page_files = sorted(f for f in pages_dir.iterdir() if f.suffix.lower() in IMG_EXT)
    if args.max_pages:
        page_files = page_files[: args.max_pages]
    if not page_files:
        raise SystemExit(f"Tidak ada gambar di {pages_dir}")

    ocr_data = json.loads(Path(args.ocr_json).read_text(encoding="utf-8"))
    by_panel = {p["panel"]: p for p in ocr_data["panels"]}

    print(f"Character bank dari {args.chars}:")
    char_bank = load_character_bank(Path(args.chars))
    print(f"\n{len(page_files)} halaman. Memuat Magi v2 (unduhan pertama ~1 GB)...")

    import torch
    from transformers import AutoModel

    model = AutoModel.from_pretrained(
        "ragavsachdeva/magiv2", trust_remote_code=True
    ).cuda().eval()

    pages = [read_image(f) for f in page_files]

    with torch.no_grad():
        results = model.do_chapter_wide_prediction(
            pages, char_bank, use_tqdm=True, do_ocr=False
        )

    if args.vis:
        vis_dir = Path(args.vis)
        vis_dir.mkdir(parents=True, exist_ok=True)

    stats = Counter()
    per_char = Counter()

    for page_img, page_file, res in zip(pages, page_files, results):
        panel = by_panel.get(page_file.name)
        if panel is None:
            stats["panel_tak_ada_di_json"] += 1
            continue

        # Magi hanya relevan untuk bubble dialog
        idx_map = [i for i, b in enumerate(panel["bubbles"])
                   if b["class"] == "dialog_bubble"]
        bubbles = [panel["bubbles"][i] for i in idx_map]
        stats["dialog_bubble"] += len(bubbles)

        if bubbles:
            matched = match_speakers(res, bubbles, args.match_thresh)
            for local_i, name in matched.items():
                panel["bubbles"][idx_map[local_i]]["speaker"] = name
                panel["bubbles"][idx_map[local_i]]["speaker_source"] = "magiv2"
                stats["terisi"] += 1
                per_char[name] += 1

        if args.vis:
            try:
                model.visualise_single_image_prediction(
                    page_img, res, str(Path(args.vis) / f"{page_file.stem}.png")
                )
            except Exception as e:
                stats["vis_gagal"] += 1

    Path(args.out).write_text(
        json.dumps(ocr_data, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    total = stats["dialog_bubble"]
    filled = stats["terisi"]
    cov = filled / total * 100 if total else 0
    print("\n─── Hasil ───")
    print(f"dialog_bubble   : {total}")
    print(f"dapat speaker   : {filled} ({cov:.1f}%)")
    print(f"tidak terisi    : {total - filled}")
    print("\nsebaran penutur :")
    for name, n in per_char.most_common():
        print(f"  {name:20} {n}")
    if stats["panel_tak_ada_di_json"]:
        print(f"\n! {stats['panel_tak_ada_di_json']} panel tidak ada di JSON OCR")

    # ── Evaluasi kalau ada label manual ──
    if args.gold:
        gold = json.loads(Path(args.gold).read_text(encoding="utf-8"))
        gold_map = {}
        for p in gold["panels"]:
            for b in p["bubbles"]:
                if b.get("speaker"):
                    gold_map[b["id"]] = b["speaker"]

        benar = salah = tak_terisi = 0
        confusion = defaultdict(Counter)
        for p in ocr_data["panels"]:
            for b in p["bubbles"]:
                truth = gold_map.get(b["id"])
                if truth is None:
                    continue
                pred = b.get("speaker")
                if pred is None:
                    tak_terisi += 1
                elif pred == truth:
                    benar += 1
                else:
                    salah += 1
                    confusion[truth][pred] += 1

        dinilai = benar + salah
        print("\n─── Evaluasi vs label manual ───")
        print(f"punya label manual : {benar + salah + tak_terisi}")
        print(f"ditebak Magi       : {dinilai}")
        if dinilai:
            akurasi = benar / dinilai * 100
            print(f"benar              : {benar} ({akurasi:.1f}% dari yang ditebak)")
            print(f"salah              : {salah}")
            print(f"dilewat Magi       : {tak_terisi}")
            print("\nSalah yang sering terjadi (asli -> tebakan):")
            rows = [(a, b, n) for a, c in confusion.items() for b, n in c.items()]
            for a, b, n in sorted(rows, key=lambda r: -r[2])[:8]:
                print(f"  {a} -> {b}: {n}")
            print("\nPenilaian:")
            if akurasi >= 70:
                print("  >=70%: layak dipakai sebagai tebakan awal, lu tinggal koreksi.")
            else:
                print("  <70%: mengoreksi kemungkinan lebih lambat daripada label")
                print("  dari nol. Ini temuan sah untuk laporan (celah domain).")

    print(f"\nJSON -> {Path(args.out).resolve()}")
    if args.vis:
        print(f"visualisasi -> {Path(args.vis).resolve()}")


if __name__ == "__main__":
    main()
