"""
pass1_collect.py — kumpulkan embedding wajah dari BANYAK chapter ke satu
file, tanpa memberi nama identitas apa pun.

Kenapa terpisah dari magi_online.py: di situ identitas diputuskan satu
per satu secara berurutan, jadi setiap keputusan bergantung pada apa yang
kebetulan sudah terdaftar lebih dulu dan tidak pernah bisa direvisi. Di 60
chapter kesalahan seperti itu menumpuk dan tidak bisa dibatalkan. Di sini
tidak ada keputusan identitas sama sekali — hanya pengumpulan. Clustering
dilakukan sekali di pass 2, dengan seluruh data terlihat.

Deteksi dan penyaringannya sengaja sama persis dengan magi_online.py
(face filter, min-face-px, embed-region) supaya hasilnya sebanding.

Output:
  <out>/embeddings.npy   float32 [N, D], sudah dinormalisasi L2
  <out>/index.json       metadata per baris, urutannya sejajar dgn .npy
  <out>/crops/<chapter>/<panel>_<i>.png    (kalau --save-crops)

Pakai:
  python pass1_collect.py --pages-root panels --out output\\pass1
  python pass1_collect.py --pages-root panels --out output\\pass1 \\
      --chapters ch006 ch007 --save-crops
  python pass1_collect.py --pages-root panels --out output\\pass1 --resume
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}


# ── Fungsi berikut disalin dari magi_online.py agar kedua script ────────
# ── memproses crop dengan cara yang benar-benar identik. ────────────────

def read_image_np(path):
    with open(path, "rb") as f:
        return np.array(Image.open(f).convert("L").convert("RGB"))


def crop_box(image_arr, box, pad=8):
    H, W = image_arr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box[:4]]
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(W, x2 + pad), min(H, y2 + pad)
    if x2 <= x1 or y2 <= y1:
        return None
    return Image.fromarray(image_arr[y1:y2, x1:x2])


def face_region(crop, fbox, scale):
    if fbox is None:
        return crop
    W, H = crop.size
    x1, y1, x2, y2 = fbox
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    hw, hh = (x2 - x1) * scale / 2.0, (y2 - y1) * scale / 2.0
    nx1, ny1 = int(max(0, cx - hw)), int(max(0, cy - hh))
    nx2, ny2 = int(min(W, cx + hw)), int(min(H, cy + hh))
    if nx2 - nx1 < 8 or ny2 - ny1 < 8:
        return crop
    return crop.crop((nx1, ny1, nx2, ny2))


def build_face_gate(conf, level):
    try:
        from imgutils.detect import detect_faces
    except ImportError:
        sys.exit("dghs-imgutils belum terpasang. Jalankan: pip install dghs-imgutils\n"
                 "Pass 1 tanpa face filter akan mengumpulkan ribuan figuran "
                 "kerumunan, jadi ini wajib.")

    def gate(pil_img):
        try:
            dets = detect_faces(pil_img, level=level, conf_threshold=conf)
        except Exception as e:
            print(f"    face detector error ({e}), crop dilewati")
            return False, None
        if not dets:
            return False, None
        best = max(dets, key=lambda d: d[2])
        return True, [float(v) for v in best[0][:4]]

    return gate


def find_chapters(pages_root: Path, only):
    subs = sorted(d for d in pages_root.iterdir() if d.is_dir())
    if only:
        wanted = set(only)
        subs = [d for d in subs if d.name in wanted]
        missing = wanted - {d.name for d in subs}
        if missing:
            sys.exit(f"Chapter tidak ditemukan di {pages_root}: {sorted(missing)}")
    if not subs:
        sys.exit(f"Tidak ada subfolder chapter di {pages_root}")
    return subs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages-root", required=True,
                    help="folder induk berisi satu subfolder per chapter, mis. panels/")
    ap.add_argument("--out", required=True, help="folder output pass 1")
    ap.add_argument("--chapters", nargs="*", default=None,
                    help="batasi ke chapter tertentu (nama folder). Kosong = semua.")
    ap.add_argument("--save-crops", action="store_true",
                    help="simpan crop yang di-embed. Perlu untuk meninjau cluster "
                         "di pass 2 — sangat disarankan.")
    ap.add_argument("--embed-region", default="face-pad",
                    choices=["full", "face", "face-pad"])
    ap.add_argument("--face-pad-scale", type=float, default=1.6)
    ap.add_argument("--face-conf", type=float, default=0.15)
    ap.add_argument("--face-level", default="s", choices=["n", "s", "m", "x"])
    ap.add_argument("--face-min-kpx", type=float, default=15.0)
    ap.add_argument("--min-face-px", type=int, default=40)
    ap.add_argument("--char-score-thresh", type=float, default=0.55)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--max-pages", type=int, default=0,
                    help="batasi panel per chapter (untuk uji cepat)")
    ap.add_argument("--resume", action="store_true",
                    help="lewati chapter yang sudah ada di index.json dan tambahkan "
                         "sisanya. 60 chapter butuh berjam-jam; ini membuat proses "
                         "bisa dihentikan dan dilanjutkan.")
    args = ap.parse_args()

    pages_root = Path(args.pages_root)
    if not pages_root.exists():
        sys.exit(f"Tidak ada: {pages_root}")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    emb_path = out_dir / "embeddings.npy"
    idx_path = out_dir / "index.json"
    crops_root = out_dir / "crops"

    # ── Resume ──
    done_chapters, prev_rows, prev_embs = set(), [], None
    if args.resume and idx_path.exists() and emb_path.exists():
        prev = json.loads(idx_path.read_text(encoding="utf-8"))
        prev_rows = prev["rows"]
        prev_embs = np.load(emb_path)
        if len(prev_rows) != len(prev_embs):
            sys.exit(f"index.json ({len(prev_rows)} baris) dan embeddings.npy "
                     f"({len(prev_embs)}) tidak sinkron. Hapus keduanya dan ulangi.")
        done_chapters = {r["chapter"] for r in prev_rows}
        print(f"Resume: {len(done_chapters)} chapter sudah ada "
              f"({len(prev_rows)} embedding).")

    chapters = [c for c in find_chapters(pages_root, args.chapters)
                if c.name not in done_chapters]
    if not chapters:
        print("Semua chapter sudah terkumpul. Tidak ada yang dikerjakan.")
        return

    import torch
    from transformers import AutoModel

    if args.device == "cuda" and not torch.cuda.is_available():
        sys.exit("GPU tidak tersedia. Pakai --device cpu.")

    print("Memuat magiv2-crop-embedder...")
    embedder = AutoModel.from_pretrained(
        "ragavsachdeva/magiv2-crop-embedder", trust_remote_code=True
    ).to(args.device).eval()

    print("Memuat Magi v2...")
    detector = AutoModel.from_pretrained(
        "ragavsachdeva/magiv2", trust_remote_code=True
    ).to(args.device).eval()

    print(f"Memuat face detector (conf={args.face_conf})...")
    face_gate = build_face_gate(args.face_conf, args.face_level)

    def embed(pil_images):
        if not pil_images:
            return np.zeros((0, 768), dtype=np.float32)
        with torch.no_grad():
            out = embedder(pil_images)
        return out.cpu().numpy().astype(np.float32)

    print(f"\n{len(chapters)} chapter akan diproses.\n")

    rows, emb_chunks = [], []
    n_detected = n_noface = n_tiny = 0
    t0 = time.time()

    for ci, chap_dir in enumerate(chapters, 1):
        page_files = sorted(f for f in chap_dir.iterdir()
                            if f.suffix.lower() in IMG_EXT)
        if args.max_pages:
            page_files = page_files[: args.max_pages]
        if not page_files:
            print(f"[{ci}/{len(chapters)}] {chap_dir.name}: kosong, dilewati")
            continue

        chap_kept = 0
        for page_file in page_files:
            img_arr = read_image_np(page_file)

            with torch.no_grad():
                res = detector.predict_detections_and_associations([img_arr])[0]

            boxes = res.get("characters", [])
            scores = res.get("character_scores", [1.0] * len(boxes))
            n_detected += len(boxes)

            keep_crops, keep_meta = [], []
            for i, box in enumerate(boxes):
                if scores[i] < args.char_score_thresh:
                    continue
                c = crop_box(img_arr, box)
                if c is None:
                    continue
                if (c.size[0] * c.size[1] / 1000.0) < args.face_min_kpx:
                    n_noface += 1
                    continue

                ok, fbox = face_gate(c)
                if not ok:
                    n_noface += 1
                    continue
                if fbox is not None and args.min_face_px > 0:
                    fw, fh = fbox[2] - fbox[0], fbox[3] - fbox[1]
                    if min(fw, fh) < args.min_face_px:
                        n_tiny += 1
                        continue

                if args.embed_region != "full":
                    scale = 1.0 if args.embed_region == "face" else args.face_pad_scale
                    c = face_region(c, fbox, scale)

                keep_crops.append(c)
                keep_meta.append({
                    "chapter": chap_dir.name,
                    "panel": page_file.name,
                    "det_index": i,
                    "char_box": [float(v) for v in box[:4]],
                    "char_score": float(scores[i]),
                    "face_box": fbox,
                    "crop_wh": [c.size[0], c.size[1]],
                })

            if not keep_crops:
                continue

            embs = embed(keep_crops)
            # Normalisasi di sini sekali saja, supaya pass 2 bisa memakai
            # dot product langsung sebagai cosine similarity.
            norms = np.linalg.norm(embs, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            embs = embs / norms

            for j, (m, c) in enumerate(zip(keep_meta, keep_crops)):
                m["row"] = len(prev_rows) + len(rows)
                if args.save_crops:
                    sub = crops_root / chap_dir.name
                    sub.mkdir(parents=True, exist_ok=True)
                    fn = f"{page_file.stem}_{m['det_index']:02d}.png"
                    c.save(sub / fn)
                    m["crop"] = f"{chap_dir.name}/{fn}"
                rows.append(m)

            emb_chunks.append(embs)
            chap_kept += len(keep_crops)

        el = time.time() - t0
        print(f"[{ci}/{len(chapters)}] {chap_dir.name}: {chap_kept} embedding "
              f"({len(page_files)} panel, {el/60:.1f} menit berjalan)")

    if not emb_chunks:
        print("\nTidak ada embedding terkumpul.")
        return

    new_embs = np.vstack(emb_chunks)
    all_embs = new_embs if prev_embs is None else np.vstack([prev_embs, new_embs])
    all_rows = prev_rows + rows

    np.save(emb_path, all_embs)
    idx_path.write_text(json.dumps({
        "config": {
            "embed_region": args.embed_region,
            "face_pad_scale": args.face_pad_scale,
            "face_conf": args.face_conf,
            "face_level": args.face_level,
            "min_face_px": args.min_face_px,
            "face_min_kpx": args.face_min_kpx,
            "char_score_thresh": args.char_score_thresh,
        },
        "dim": int(all_embs.shape[1]),
        "count": int(all_embs.shape[0]),
        "rows": all_rows,
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    from collections import Counter
    per_chap = Counter(r["chapter"] for r in all_rows)

    print("\n─── Ringkasan pass 1 ───")
    print(f"deteksi karakter (run ini) : {n_detected}")
    print(f"  dibuang tanpa wajah      : {n_noface}")
    print(f"  dibuang wajah < {args.min_face_px}px    : {n_tiny}")
    print(f"embedding baru             : {len(rows)}")
    print(f"embedding TOTAL di file    : {all_embs.shape[0]} (dim {all_embs.shape[1]})")
    print(f"chapter di file            : {len(per_chap)}")
    print(f"waktu run ini              : {(time.time()-t0)/60:.1f} menit")
    print(f"\nembedding -> {emb_path.resolve()}")
    print(f"index     -> {idx_path.resolve()}")
    if args.save_crops:
        print(f"crop      -> {crops_root.resolve()}")
    print("\nTidak ada identitas yang ditentukan di sini — itu tugas pass 2.")


if __name__ == "__main__":
    main()
