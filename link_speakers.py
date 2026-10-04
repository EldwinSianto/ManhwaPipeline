"""
link_speakers.py — hubungkan setiap dialog bubble ke nama speaker lewat rantai:

  bubble (JSON OCR) <- teks Magi <- asosiasi Magi -> karakter Magi (nomor deteksi mentah)
      -> baris pass1 (nama file crop: chXXX/panel_YYY_NN.png, NN = nomor deteksi)
      -> cluster pass2 -> nama dari names.json

Bank identitas lama milik magi_online.py TIDAK dipakai sama sekali. Nomor deteksi dipakai
MENTAH (tanpa filter skor/wajah), karena itu yang dipakai nama file crop pass1
(magi_labels.json: det_index_same = True, IoU 1.0).

Contoh (uji dulu 10 chapter):
  python link_speakers.py --chapters ch006-ch015
Hasil:
  output_speaker/chXXX.json  -> JSON OCR + speaker, speaker_row, speaker_cluster
  output_speaker/dialog.csv  -> satu baris per dialog_bubble / narration_box
Chapter yang sudah ada hasilnya dilewati (aman dihentikan lalu dilanjutkan); --overwrite untuk ulang.
"""
import argparse, csv, json, re
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}
SRC_RE = re.compile(r"(ch\d+)[/\\](.+)_(\d+)\.\w+$")


def read_image_np(path):                      # sama persis dengan magi_online.py / pass1
    with open(path, "rb") as f:
        return np.array(Image.open(f).convert("L").convert("RGB"))


def containment(inner, outer):
    ax1, ay1, ax2, ay2 = inner
    bx1, by1, bx2, by2 = outer
    iw, ih = min(ax2, bx2) - max(ax1, bx1), min(ay2, by2) - max(ay1, by1)
    if iw <= 0 or ih <= 0:
        return 0.0
    area = (ax2 - ax1) * (ay2 - ay1)
    return iw * ih / area if area > 0 else 0.0


# ─── Rantai nama: (chapter, panel, nomor deteksi) -> baris -> cluster -> nama ───
def load_rows(index_path):
    d = json.loads(Path(index_path).read_text(encoding="utf-8"))
    if isinstance(d, dict) and all(k.isdigit() for k in d):
        items = [(int(k), d[k]) for k in d]
    else:
        rows = d if isinstance(d, list) else next(v for v in d.values() if isinstance(v, list))
        items = list(enumerate(rows))
    key2row = {}
    for row, r in items:
        src = str(r.get("src") or r.get("crop") or r.get("path") or "")
        m = SRC_RE.search(src)
        if not m:
            raise SystemExit(f"Nama crop tidak dikenali di index.json baris {row}: {r}")
        key2row[(m.group(1), m.group(2), int(m.group(3)))] = row
    return key2row


def load_names(clusters_path, names_path):
    cl = json.loads(Path(clusters_path).read_text(encoding="utf-8"))
    row2c = {}
    for i, c in enumerate(cl["clusters"]):
        for r in c.get("all_rows", c["rows"]):
            row2c[int(r)] = c.get("id", i)
    nm = json.loads(Path(names_path).read_text(encoding="utf-8"))
    row_names = {int(k): v for k, v in nm.get("row_names", {}).items() if v}
    cluster_names = {int(k): v for k, v in nm.get("cluster_names", {}).items() if v}
    excluded = {int(r) for r in nm.get("excluded_rows", [])}

    def name_of(row):
        if row is None:
            return "UNK_noface", None          # karakter bicara tapi tidak ada di pass1
        c = row2c.get(row)
        if row in excluded:
            return "UNK", c
        return row_names.get(row) or cluster_names.get(c) or "UNK", c

    return name_of


# ─── Proses satu panel ───
def link_panel(res, chapter, panel_stem, bubbles, key2row, name_of, match_thresh):
    """res = hasil Magi mentah untuk satu panel. Mengisi speaker di bubble (in-place)."""
    idx = [i for i, b in enumerate(bubbles) if b["class"] == "dialog_bubble"]
    best = {}
    texts = res.get("texts", [])
    for t_idx, c_idx in res.get("text_character_associations", []):
        t_idx, c_idx = int(t_idx), int(c_idx)
        if not (0 <= t_idx < len(texts)):
            continue
        tb = [float(v) for v in texts[t_idx][:4]]
        bi, score = None, 0.0
        for i in idx:
            s = containment(tb, bubbles[i]["box"])
            if s > score:
                bi, score = i, s
        if bi is not None and score >= match_thresh and score > best.get(bi, (None, 0))[1]:
            best[bi] = (c_idx, score)
    for bi, (c_idx, _) in best.items():
        row = key2row.get((chapter, panel_stem, c_idx))
        name, cluster = name_of(row)
        chars = res.get("characters", [])
        sbox = [round(float(v)) for v in chars[c_idx][:4]] if 0 <= c_idx < len(chars) else None
        bubbles[bi].update({"speaker": name, "speaker_row": row, "speaker_cluster": cluster,
                            "speaker_det": c_idx, "speaker_box": sbox,
                            "speaker_source": "magi_assoc+pass2"})
    for i in idx:
        if i not in best:
            bubbles[i].update({"speaker": None, "speaker_source": "no_assoc"})
    return len(best)


def write_csv(out_dir):
    cols = ["chapter", "panel", "bubble_id", "bubble_type", "speaker", "listener",
            "speaker_cluster", "speaker_row", "text", "ocr_confidence", "needs_visual"]
    n, counts = 0, Counter()
    with open(out_dir / "dialog.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for jf in sorted(out_dir.glob("ch*.json")):
            d = json.loads(jf.read_text(encoding="utf-8"))
            for p in d["panels"]:
                for b in p["bubbles"]:
                    if b["class"] not in ("dialog_bubble", "narration_box") or not b.get("text"):
                        continue
                    w.writerow({"chapter": d["chapter"], "panel": p["panel"], "bubble_id": b["id"],
                                "bubble_type": "dialog" if b["class"] == "dialog_bubble" else "narration",
                                "speaker": b.get("speaker") or "", "listener": "",
                                "speaker_cluster": b.get("speaker_cluster", ""),
                                "speaker_row": b.get("speaker_row", ""), "text": b["text"],
                                "ocr_confidence": b.get("ocr_confidence", ""),
                                "needs_visual": b.get("needs_visual", "")})
                    n += 1
                    if b["class"] == "dialog_bubble":
                        counts[b.get("speaker") or "(tanpa asosiasi)"] += 1
    return n, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chapters", default="ch006-ch015")
    ap.add_argument("--panels", default="panels")
    ap.add_argument("--ocr", default="output_all")
    ap.add_argument("--index", default="output/pass1/index.json")
    ap.add_argument("--clusters", default="output/pass2/clusters.json")
    ap.add_argument("--names", default="output/pass2/names.json")
    ap.add_argument("--out", default="output_speaker")
    ap.add_argument("--match-thresh", type=float, default=0.5, help="containment teks Magi ke bubble YOLO")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    lo, hi = a.chapters.split("-")
    out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)
    key2row = load_rows(a.index)
    name_of = load_names(a.clusters, a.names)
    chapters = sorted(d.name for d in Path(a.panels).iterdir() if d.is_dir() and lo <= d.name <= hi)
    todo = [c for c in chapters if a.overwrite or not (out_dir / f"{c}.json").exists()]
    maxdet = {}
    for (c, pn, det) in key2row:
        maxdet[(c, pn)] = max(det, maxdet.get((c, pn), -1))
    mismatch = 0
    print(f"{len(key2row)} crop pass1 terbaca, {len(chapters)} chapter di rentang, {len(todo)} perlu diproses")

    if todo:
        import torch
        from transformers import AutoModel
        if a.device == "cuda" and not torch.cuda.is_available():
            raise SystemExit("GPU tidak tersedia. Pakai --device cpu (lambat).")
        print("Memuat Magi v2...")
        magi = AutoModel.from_pretrained("ragavsachdeva/magiv2", trust_remote_code=True).to(a.device).eval()

    for ch in todo:
        ocr = json.loads((Path(a.ocr) / f"{ch}.json").read_text(encoding="utf-8"))
        by_panel = {p["panel"]: p for p in ocr["panels"]}
        n_dialog = n_linked = 0
        for img in sorted(f for f in (Path(a.panels) / ch).iterdir() if f.suffix.lower() in IMG_EXT):
            panel = by_panel.get(img.name)
            if not panel or not any(b["class"] == "dialog_bubble" for b in panel["bubbles"]):
                continue
            with torch.no_grad():
                res = magi.predict_detections_and_associations([read_image_np(img)])[0]
            # sanity check: nomor deteksi di pass1 harus ada di hasil Magi yang sekarang
            if maxdet.get((ch, img.stem), -1) >= len(res.get("characters", [])):
                mismatch += 1
            n_dialog += sum(b["class"] == "dialog_bubble" for b in panel["bubbles"])
            n_linked += link_panel(res, ch, img.stem, panel["bubbles"], key2row, name_of, a.match_thresh)
            # simpan SEMUA kandidat karakter Magi di panel ini (dipakai vlm_speaker.py sebagai pilihan bernomor)
            cands = []
            for i, c in enumerate(res.get("characters", [])):
                row = key2row.get((ch, img.stem, i))
                nm, cid = name_of(row)
                cands.append({"det": i, "box": [round(float(v)) for v in c[:4]], "name": nm,
                              "row": row, "cluster": cid})
            panel["magi_characters"] = cands
        (out_dir / f"{ch}.json").write_text(json.dumps(ocr, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{ch}: {n_linked}/{n_dialog} dialog bubble dapat asosiasi")

    if mismatch:
        print(f"\nPERINGATAN: {mismatch} panel punya nomor deteksi pass1 yang tidak ada di hasil Magi "
              "sekarang. Urutan deteksi mungkin tidak sama dengan pass1 -> cek beberapa bubble manual.")
    n, counts = write_csv(out_dir)
    total = sum(counts.values())
    print(f"\n─── Ringkasan ({n} baris -> {out_dir/'dialog.csv'}) ───")
    for name, k in counts.most_common(25):
        print(f"  {name:<18} {k:>5}  ({k / total:.0%})")
    print("\nUNK        = wajahnya ada di pass1 tapi cluster-nya belum bernama")
    print("UNK_noface = Magi menunjuk karakter yang tidak lolos pass1 (mis. tanpa wajah)")


if __name__ == "__main__":
    main()
