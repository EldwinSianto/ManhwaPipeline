"""
pass1_augment.py — tambahkan data yang kurang ke output pass 1 TANPA
menyentuh file yang sudah ada.

Menghasilkan dua file baru di folder pass 1, sejajar baris per baris
dengan embeddings.npy / index.json:

  body_embeddings.npy   embedding crop SELURUH BADAN, unit-norm, [N, D]
  magi_labels.json      label cluster magi per halaman untuk tiap baris

Kenapa tidak menjalankan ulang pass1_collect.py: names.json menyimpan nama
berdasarkan NOMOR BARIS. Kalau pass 1 diulang dan urutan deteksi bergeser
sedikit saja, semua nama menempel ke crop yang salah tanpa peringatan.
Di sini nomor baris tidak pernah berubah.

Cara penyelarasan:
  - Embedding badan dipotong dari char_box yang SUDAH tersimpan di
    index.json, jadi selalu sejajar tanpa perlu mencocokkan apa pun.
  - Label magi butuh deteksi ulang. Deteksi baru dicocokkan ke baris lama
    lewat IoU kotak, bukan nomor urut. Kalau cocoknya tidak meyakinkan
    (IoU rendah, atau dua kotak sama-sama cocok), labelnya dikosongkan —
    tidak pernah ditebak.

Proses disimpan per chapter ke folder augment_parts/, jadi kalau terhenti
cukup jalankan ulang perintah yang sama.

Pakai:
    python pass1_augment.py --pages-root panels --pass1 output\\pass1
    python pass1_augment.py --pages-root panels --pass1 output\\pass1 --chapters ch006 ch007
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


def read_image_np(path):
    with open(path, "rb") as f:
        return np.array(Image.open(f).convert("L").convert("RGB"))


def crop_box(image_arr, box, pad=8):
    """Identik dengan pass1_collect.py / magi_online.py."""
    H, W = image_arr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box[:4]]
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(W, x2 + pad), min(H, y2 + pad)
    if x2 <= x1 or y2 <= y1:
        return None
    return Image.fromarray(image_arr[y1:y2, x1:x2])


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def match_box(stored, new_boxes, min_iou, margin):
    """
    Cocokkan satu kotak lama ke deteksi baru.
    Kembalikan (indeks | None, iou_terbaik, alasan).

    Ditolak kalau IoU terbaik di bawah min_iou, ATAU kalau kotak kedua
    terbaik hampir sama cocoknya. Kasus kedua nyata: magi kadang mendeteksi
    orang yang sama dua kali dengan kotak bertumpuk, dan label keduanya
    bisa berbeda. Lebih baik kosong daripada label yang salah.
    """
    if not new_boxes:
        return None, 0.0, "tidak ada deteksi"
    scores = sorted(((iou(stored, b), i) for i, b in enumerate(new_boxes)), reverse=True)
    best, bi = scores[0]
    second = scores[1][0] if len(scores) > 1 else 0.0
    if best < min_iou:
        return None, best, "iou rendah"
    if best - second < margin:
        return None, best, "ambigu"
    return bi, best, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages-root", required=True, help="folder induk chapter, mis. panels")
    ap.add_argument("--pass1", required=True, help="folder output pass 1")
    ap.add_argument("--chapters", nargs="*", default=None)
    ap.add_argument("--min-iou", type=float, default=0.80,
                    help="IoU minimum agar deteksi baru dianggap kotak yang sama")
    ap.add_argument("--margin", type=float, default=0.10,
                    help="selisih minimum IoU terbaik vs kedua-terbaik")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()

    pages_root, p1 = Path(args.pages_root), Path(args.pass1)
    idx_path = p1 / "index.json"
    if not idx_path.exists():
        sys.exit(f"Tidak ada {idx_path}")
    rows = json.loads(idx_path.read_text(encoding="utf-8"))["rows"]
    N = len(rows)

    by_chapter = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(rows):
        if r.get("row", i) != i:
            sys.exit(f"index.json tidak konsisten di baris {i}. Jalankan verify_pass1.py.")
        by_chapter[r["chapter"]][r["panel"]].append(i)

    chapters = sorted(by_chapter)
    if args.chapters:
        want = set(args.chapters)
        chapters = [c for c in chapters if c in want]

    parts = p1 / "augment_parts"
    parts.mkdir(exist_ok=True)
    todo = [c for c in chapters
            if not ((parts / f"{c}.npz").exists() and (parts / f"{c}.json").exists())]
    print(f"{N} baris, {len(chapters)} chapter; {len(chapters) - len(todo)} sudah selesai, "
          f"{len(todo)} akan diproses.")

    if todo:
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

        t0 = time.time()
        for ci, chap in enumerate(todo, 1):
            ids, embs, info = [], [], []
            for panel, row_ids in sorted(by_chapter[chap].items()):
                page = pages_root / chap / panel
                if not page.exists():
                    for i in row_ids:
                        info.append({"row": i, "magi_label": None, "iou": None,
                                     "status": "halaman hilang"})
                    continue
                img = read_image_np(page)

                with torch.no_grad():
                    res = detector.predict_detections_and_associations([img])[0]
                new_boxes = [[float(v) for v in b[:4]] for b in res.get("characters", [])]
                labels = res.get("character_cluster_labels", [])

                crops, crop_rows = [], []
                for i in row_ids:
                    r = rows[i]
                    c = crop_box(img, r["char_box"])
                    if c is not None:
                        crops.append(c)
                        crop_rows.append(i)

                    j, best, why = match_box(r["char_box"], new_boxes,
                                             args.min_iou, args.margin)
                    lab = int(labels[j]) if (j is not None and j < len(labels)) else None
                    info.append({
                        "row": i,
                        "magi_label": lab,
                        # label magi hanya bermakna DI DALAM satu halaman
                        "page_key": f"{chap}/{panel}",
                        "iou": round(best, 3),
                        "det_index_same": (j == r.get("det_index")) if j is not None else None,
                        "status": why if lab is not None or why != "ok" else "tanpa label",
                    })

                if crops:
                    with torch.no_grad():
                        e = embedder(crops).cpu().numpy().astype(np.float32)
                    n = np.linalg.norm(e, axis=1, keepdims=True)
                    n[n == 0] = 1.0
                    embs.append(e / n)
                    ids.extend(crop_rows)

            E = np.vstack(embs) if embs else np.zeros((0, 768), dtype=np.float32)
            np.savez(parts / f"{chap}.npz", ids=np.array(ids, dtype=np.int64), embs=E)
            (parts / f"{chap}.json").write_text(json.dumps(info, ensure_ascii=False),
                                                encoding="utf-8")
            ok = sum(1 for x in info if x["magi_label"] is not None)
            print(f"[{ci}/{len(todo)}] {chap}: {len(ids)} badan, label magi {ok}/{len(info)} "
                  f"({(time.time() - t0) / 60:.1f} menit)")

    # ── Rakit file akhir dari semua bagian yang ada ──
    body = None
    have = np.zeros(N, dtype=bool)
    labels_out = [None] * N
    for chap in sorted(by_chapter):
        npz, js = parts / f"{chap}.npz", parts / f"{chap}.json"
        if not (npz.exists() and js.exists()):
            continue
        z = np.load(npz)
        if len(z["ids"]):
            if body is None:
                body = np.zeros((N, z["embs"].shape[1]), dtype=np.float32)
            body[z["ids"]] = z["embs"]
            have[z["ids"]] = True
        for x in json.loads(js.read_text(encoding="utf-8")):
            labels_out[x["row"]] = x

    if body is None:
        sys.exit("Belum ada hasil yang bisa dirakit.")

    np.save(p1 / "body_embeddings.npy", body)
    missing = [i for i in range(N) if labels_out[i] is None]
    for i in missing:
        labels_out[i] = {"row": i, "magi_label": None, "iou": None, "status": "belum diproses"}

    from collections import Counter
    st = Counter(x["status"] for x in labels_out)
    n_lab = sum(1 for x in labels_out if x["magi_label"] is not None)
    same_idx = [x["det_index_same"] for x in labels_out if x.get("det_index_same") is not None]
    ious = [x["iou"] for x in labels_out if x.get("iou") is not None and x["status"] == "ok"]

    (p1 / "magi_labels.json").write_text(json.dumps({
        "config": {"min_iou": args.min_iou, "margin": args.margin},
        "has_body": have.tolist(),
        "rows": labels_out,
    }, ensure_ascii=False), encoding="utf-8")

    print("\n─── Ringkasan augment ───")
    print(f"baris total                : {N}")
    print(f"embedding badan            : {int(have.sum())}/{N}")
    print(f"label magi tercocok        : {n_lab}/{N} ({n_lab / N * 100:.1f}%)")
    for k, v in st.most_common():
        print(f"  {k:<24}: {v}")
    if ious:
        print(f"IoU kecocokan (median)     : {float(np.median(ious)):.3f}")
    if same_idx:
        print(f"det_index sama dgn pass 1  : {sum(same_idx)}/{len(same_idx)}")
        print("  (kalau jauh dari 100%, urutan deteksi magi tidak deterministik —")
        print("   dan itu persis alasan pencocokan memakai IoU, bukan nomor urut)")
    print(f"\n-> {(p1 / 'body_embeddings.npy').resolve()}")
    print(f"-> {(p1 / 'magi_labels.json').resolve()}")
    print("embeddings.npy, index.json, dan names.json tidak disentuh.")


if __name__ == "__main__":
    main()
