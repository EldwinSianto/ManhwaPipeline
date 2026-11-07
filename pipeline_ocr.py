"""
pipeline_ocr.py — YOLO bubble detection -> crop -> PaddleOCR recognition -> JSON

Alur:
  1. YOLO (best.pt) deteksi dialog_bubble / sfx / narration_box di tiap panel
  2. Crop tiap region (dengan padding)
  3. PaddleOCR (det+rec, model korean_rec hasil fine-tune) baca teks di dalam crop
  4. Susun jadi JSON terstruktur per chapter

Contoh pakai (semua path sudah default ke folder ini):
  python pipeline_ocr.py

Taruh panel di panels/ch006/, panels/ch007/, dst.
Hasil JSON keluar di output/.

Catatan: dibuat untuk PaddleOCR 2.9/2.10 (API sama dengan server.py).
PaddleOCR 3.x mengubah API dan akan error di sini.
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

CLASS_NAMES = ["dialog_bubble", "sfx", "narration_box"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}


# ─── PaddleOCR ────────────────────────────────────────────────────────────

def build_ocr(rec_dir: Path, use_gpu: bool):
    """Konfigurasi identik dengan server.py supaya hasilnya konsisten."""
    from paddleocr import PaddleOCR

    return PaddleOCR(
        rec_model_dir=str(rec_dir),
        rec_char_dict_path=str(rec_dir / "ppocrv5_korean_dict.txt"),
        rec_algorithm="SVTR_LCNet",
        rec_image_shape="3,48,320",
        det_db_unclip_ratio=2.0,
        det_db_thresh=0.3,
        det_db_box_thresh=0.5,
        use_angle_cls=False,
        lang="korean",
        use_gpu=use_gpu,
        show_log=False,
    )


def ocr_crop(ocr, pil_img):
    """
    Jalankan det+rec di dalam satu crop.
    Return (teks_gabungan, rata2_confidence, daftar_baris_mentah).
    Baris diurutkan atas->bawah, lalu kiri->kanan.
    """
    result = ocr.ocr(np.array(pil_img), cls=False)
    if not result or not result[0]:
        return "", 0.0, []

    rows = []
    for line in result[0]:
        if not line or len(line) < 2:
            continue
        box, info = line[0], line[1]
        if not box or not info:
            continue
        text = info[0] if isinstance(info, (list, tuple)) else str(info)
        conf = float(info[1]) if isinstance(info, (list, tuple)) and len(info) > 1 else 0.0
        ys = [p[1] for p in box]
        xs = [p[0] for p in box]
        rows.append({
            "text": text,
            "confidence": round(conf, 3),
            "_y": sum(ys) / len(ys),
            "_x": min(xs),
            "_h": max(ys) - min(ys),
        })

    if not rows:
        return "", 0.0, []

    # Urutkan per baris visual: kelompokkan yang tinggi-y-nya berdekatan
    band = max(r["_h"] for r in rows) * 0.6
    rows.sort(key=lambda r: r["_y"])
    ordered, current, base = [], [rows[0]], rows[0]["_y"]
    for r in rows[1:]:
        if abs(r["_y"] - base) <= band:
            current.append(r)
        else:
            ordered += sorted(current, key=lambda r: r["_x"])
            current, base = [r], r["_y"]
    ordered += sorted(current, key=lambda r: r["_x"])

    text = " ".join(r["text"] for r in ordered).strip()
    conf = sum(r["confidence"] for r in ordered) / len(ordered)
    raw = [{"text": r["text"], "confidence": r["confidence"]} for r in ordered]
    return text, round(conf, 3), raw


# ─── Urutan baca panel ────────────────────────────────────────────────────

def sort_reading_order(dets):
    """
    Webtoon dibaca atas->bawah; bubble yang sejajar dibaca kiri->kanan.
    dets: list dict dengan key 'box' = [x1, y1, x2, y2].
    """
    if not dets:
        return dets
    for d in dets:
        x1, y1, x2, y2 = d["box"]
        d["_cy"] = (y1 + y2) / 2
        d["_x1"] = x1
        d["_h"] = y2 - y1

    band = max(d["_h"] for d in dets) * 0.5
    dets.sort(key=lambda d: d["_cy"])
    out, current, base = [], [dets[0]], dets[0]["_cy"]
    for d in dets[1:]:
        if abs(d["_cy"] - base) <= band:
            current.append(d)
        else:
            out += sorted(current, key=lambda d: d["_x1"])
            current, base = [d], d["_cy"]
    out += sorted(current, key=lambda d: d["_x1"])

    for d in out:
        for k in ("_cy", "_x1", "_h"):
            d.pop(k, None)
    return out


# ─── Pipeline ─────────────────────────────────────────────────────────────

def process_chapter(chapter_dir, model, ocr, args, crops_root):
    panels = sorted(p for p in chapter_dir.iterdir() if p.suffix.lower() in IMG_EXT)
    chapter = chapter_dir.name
    out_panels, stats = [], Counter()

    for panel_path in panels:
        image = Image.open(panel_path).convert("RGB")
        W, H = image.size

        res = model.predict(
            str(panel_path), imgsz=args.imgsz, conf=args.conf,
            verbose=False, device=args.device,
        )[0]

        dets = []
        for b in res.boxes:
            x1, y1, x2, y2 = (float(v) for v in b.xyxy[0].tolist())
            dets.append({
                "class": CLASS_NAMES[int(b.cls)],
                "det_confidence": round(float(b.conf), 3),
                "box": [round(x1), round(y1), round(x2), round(y2)],
            })
        dets = sort_reading_order(dets)

        bubbles = []
        for i, d in enumerate(dets):
            x1, y1, x2, y2 = d["box"]
            pad = args.padding
            crop = image.crop((
                max(0, x1 - pad), max(0, y1 - pad),
                min(W, x2 + pad), min(H, y2 + pad),
            ))

            # Crop terlalu kecil bikin recognition ngawur — upscale dulu
            if crop.height < args.min_crop_h:
                scale = args.min_crop_h / crop.height
                crop = crop.resize(
                    (max(1, int(crop.width * scale)), args.min_crop_h),
                    Image.LANCZOS,
                )

            text, conf, raw_lines = ocr_crop(ocr, crop)

            # Tandai yang perlu dicek mata manusia, jangan dibuang
            needs_visual = (
                not text
                or conf < args.low_conf
                or d["det_confidence"] < args.low_det_conf
            )

            entry = {
                "id": f"{chapter}_{panel_path.stem}_{i:02d}",
                "class": d["class"],
                "box": d["box"],
                "det_confidence": d["det_confidence"],
                "text": text,
                "ocr_confidence": conf,
                "raw_lines": raw_lines,
                "speaker": None,          # diisi manual di tahap speaker ID
                "needs_visual": needs_visual,
            }
            bubbles.append(entry)

            stats[d["class"]] += 1
            if needs_visual:
                stats["needs_visual"] += 1

            if crops_root is not None:
                sub = crops_root / chapter / ("flagged" if needs_visual else d["class"])
                sub.mkdir(parents=True, exist_ok=True)
                crop.save(sub / f"{panel_path.stem}_{i:02d}.png")

        out_panels.append({
            "panel": panel_path.name,
            "width": W,
            "height": H,
            "bubbles": bubbles,
        })
        stats["panels"] += 1
        if not bubbles:
            stats["panel_kosong"] += 1

    return {"chapter": chapter, "panels": out_panels}, stats


def main():
    HERE = Path(__file__).resolve().parent

    ap = argparse.ArgumentParser()
    ap.add_argument("--panels", default=str(HERE / "panels"),
                    help="folder berisi subfolder ch006/, ch007/, ...")
    ap.add_argument("--yolo", default=str(HERE / "best.pt"), help="path best.pt")
    ap.add_argument("--rec-dir", default=str(HERE / "models" / "korean_rec"),
                    help="folder models/korean_rec")
    ap.add_argument("--out", default=str(HERE / "output"), help="folder output JSON")
    ap.add_argument("--save-crops", action="store_true", default=True,
                    help="simpan crop untuk review manual (default: aktif)")
    ap.add_argument("--no-crops", dest="save_crops", action="store_false",
                    help="jangan simpan crop")
    ap.add_argument("--imgsz", type=int, default=1280, help="HARUS sama dengan waktu training")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="", help="'0' untuk GPU, 'cpu' untuk CPU")
    ap.add_argument("--padding", type=int, default=6)
    ap.add_argument("--min-crop-h", type=int, default=48, help="tinggi minimum crop sebelum OCR")
    ap.add_argument("--low-conf", type=float, default=0.75, help="di bawah ini ditandai needs_visual")
    ap.add_argument("--low-det-conf", type=float, default=0.45)
    ap.add_argument("--cpu-ocr", action="store_true", help="paksa PaddleOCR pakai CPU")
    ap.add_argument("--chapters", default="",
                    help="rentang chapter, mis. ch061-ch217 (kosong = semua subfolder)")
    ap.add_argument("--overwrite", action="store_true",
                    help="proses ulang chapter yang JSON-nya sudah ada (default: dilewati)")
    args = ap.parse_args()

    # Validasi dulu sebelum import library berat, biar error-nya cepat muncul
    panels_root = Path(args.panels)
    yolo_path = Path(args.yolo)
    rec_dir = Path(args.rec_dir)

    if not yolo_path.exists():
        raise SystemExit(f"File YOLO tidak ada: {yolo_path}")
    if not (rec_dir / "ppocrv5_korean_dict.txt").exists():
        raise SystemExit(f"Model recognition tidak lengkap di: {rec_dir}")
    if not panels_root.exists():
        raise SystemExit(f"Folder panel tidak ada: {panels_root}")

    chapters = sorted(d for d in panels_root.iterdir() if d.is_dir())
    if args.chapters:
        lo, _, hi = args.chapters.partition("-")
        hi = hi or lo
        chapters = [d for d in chapters if lo <= d.name <= hi]
    if not args.overwrite:
        # Chapter yang sudah punya JSON dilewati: aman dihentikan lalu dijalankan lagi
        done = [d for d in chapters if (Path(args.out) / f"{d.name}.json").exists()]
        if done:
            print(f"Dilewati (JSON sudah ada): {', '.join(d.name for d in done)}")
        chapters = [d for d in chapters if d not in done]
    if not chapters:
        raise SystemExit(
            f"Tidak ada subfolder chapter di {panels_root}\n"
            f"Taruh gambar panel seperti ini:\n"
            f"  {panels_root}/ch006/panel_001.jpg\n"
            f"  {panels_root}/ch007/panel_001.jpg"
        )

    n_img = sum(1 for d in chapters for f in d.iterdir() if f.suffix.lower() in IMG_EXT)
    print(f"{len(chapters)} chapter, {n_img} panel. Memuat model...")

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    crops_root = (out_root / "crops") if args.save_crops else None

    from ultralytics import YOLO
    model = YOLO(args.yolo)
    ocr = build_ocr(Path(args.rec_dir), use_gpu=not args.cpu_ocr)

    total = Counter()
    for ch_dir in chapters:
        data, stats = process_chapter(ch_dir, model, ocr, args, crops_root)
        out_path = out_root / f"{ch_dir.name}.json"
        out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        total.update(stats)
        n = sum(stats[c] for c in CLASS_NAMES)
        print(f"{ch_dir.name}: {stats['panels']} panel, {n} region, "
              f"{stats['needs_visual']} perlu dicek -> {out_path.name}")

    print("\n─── Ringkasan ───")
    print(f"panel           : {total['panels']} ({total['panel_kosong']} tanpa deteksi)")
    for c in CLASS_NAMES:
        print(f"{c:16}: {total[c]}")
    flagged = total["needs_visual"]
    grand = sum(total[c] for c in CLASS_NAMES)
    pct = (flagged / grand * 100) if grand else 0
    print(f"perlu dicek     : {flagged} ({pct:.1f}%)")
    print(f"\nJSON -> {out_root.resolve()}")
    if crops_root:
        print(f"crop -> {crops_root.resolve()}")


if __name__ == "__main__":
    main()
