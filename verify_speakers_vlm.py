"""
verify_speakers_vlm.py — VLM (Qwen2.5-VL) memeriksa baris JSON satu per satu: apakah speaker yang tertulis benar?

Cara kerja (tanpa memberi tahu VLM jawaban yang 'diharapkan', supaya VLM tidak cenderung menjawab 'ya'):
  1) Untuk tiap bubble ber-nama, buat crop yang sama dengan vlm_speaker.py (kotak biru B, kotak merah bernomor).
  2) VLM disuruh memilih nomor kotak pembicara berdasarkan ekor bubble.
  3) Pilihan VLM dibandingkan dengan kotak yang sekarang tertulis di JSON (speaker_det/speaker_box):
       agree         : VLM memilih kotak yang sama dengan JSON            -> speaker kemungkinan benar
       disagree      : VLM memilih kotak lain (namanya dicatat)           -> PERIKSA, mungkin salah
       disagree_unk  : VLM memilih kotak lain yang namanya UNK            -> speaker bernama tapi VLM lihat orang lain
       vlm_far       : VLM memilih kotak jauh (>150 px) dari bubble, JSON lebih dekat -> abaikan (bias VLM)
       offscreen/unsure : VLM tidak bisa memutuskan                       -> tidak ada kesimpulan
       not_in_crop   : kotak speaker JSON tidak ada di kandidat crop      -> periksa manual
  VLM hanya memverifikasi KOTAK (siapa yang diikuti ekor bubble). Nama tetap dari rantai Magi
  (kotak -> cluster -> names.json); VLM tidak menilai wajah/identitas.

Bisa dihentikan (Ctrl+C) lalu dilanjutkan: bubble yang sudah dijawab dilewati.
Jalankan di .venv-vlm:

  python verify_speakers_vlm.py --dry-run --limit 5           # lihat crop saja, tanpa model
  python verify_speakers_vlm.py --limit 20 --load-4bit        # uji kecil
  python verify_speakers_vlm.py --chapters ch006-ch010 --load-4bit
  python verify_speakers_vlm.py --report                      # ringkasan + verify_disagree.csv (tanpa model)
"""
import argparse, csv, json, time
from collections import Counter
from pathlib import Path

import vlm_speaker as V


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def find_assigned(cands, b):
    """Kandidat crop yang sama dengan speaker_box bubble di JSON. box_cur memakai koordinat potongan
    bubble itu sendiri (y negatif = potongan sebelumnya), jadi speaker di potongan lain ikut ketemu."""
    sb = b.get("speaker_box")
    if not sb:
        return None
    best, best_d = None, 1e9
    for c in cands:
        d = sum(abs(x - y) for x, y in zip(c["box_cur"], sb))
        if d < best_d:
            best, best_d = c, d
    return best if best_d <= 12 else None


def gap_to(bubble_box, box):
    gx = max(0, max(bubble_box[0], box[0]) - min(bubble_box[2], box[2]))
    gy = max(0, max(bubble_box[1], box[1]) - min(bubble_box[3], box[3]))
    return (gx * gx + gy * gy) ** 0.5


FAR_PX = 150    # VLM yang memilih kotak sejauh ini dari bubble (padahal kotak JSON lebih dekat) tidak dipercaya


def verdict(r, cands, assigned, bubble_box=None):
    if assigned is None:
        return "not_in_crop"
    if r["answer"] in ("offscreen", "unsure"):
        return r["answer"]
    if r["label"] == assigned["label"]:
        return "agree"
    other = next((c for c in cands if c["label"] == r["label"]), None)
    if other and V.is_named(other["name"]) and other["name"] == assigned["name"]:
        return "agree"                      # kotak kembar: orang yang sama terdeteksi dua kali
    if other and iou(other["box"], assigned["box"]) >= 0.5:
        return "agree_overlap"              # kotak lain di orang yang sama (mis. wajah tanpa nama)
    if (other and bubble_box and gap_to(bubble_box, other["box_cur"]) > FAR_PX
            and gap_to(bubble_box, assigned["box_cur"]) < gap_to(bubble_box, other["box_cur"])):
        return "vlm_far"                    # pilihan VLM jauh dari bubble: biasanya bias 'kotak teratas/tail up'
    return "disagree_unk" if other and not V.is_named(other["name"]) else "disagree"


def report(res_path, out_csv):
    rows = list({r["bubble_id"]: r for r in (json.loads(l) for l in
                 res_path.read_text(encoding="utf-8").splitlines() if l.strip())}.values())   # terbaru menang
    cnt = Counter(r["verdict"] for r in rows)
    print(f"{len(rows)} bubble diperiksa")
    for k, v in cnt.most_common():
        print(f"  {k:13s} {v:5d}  ({v / len(rows):.0%})")
    bad = [r for r in rows if r["verdict"].startswith("disagree") or r["verdict"] == "not_in_crop"]
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bubble_id", "text", "verdict", "speaker_json", "vlm_name", "tail", "confidence", "nama_benar"])
        for r in sorted(bad, key=lambda r: (r["verdict"], r["bubble_id"])):
            w.writerow([r["bubble_id"], r["text"], r["verdict"], r["speaker_json"], r["vlm_name"],
                        r["tail"], r["confidence"], ""])
    print(f"\n{len(bad)} baris mencurigakan -> {out_csv}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="output_speaker_vf")
    ap.add_argument("--panels", default="panels")
    ap.add_argument("--out", default="output_verify")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--chapters", default="ch006-ch060")
    ap.add_argument("--limit", type=int, default=0, help="0 = tanpa batas")
    ap.add_argument("--sleep", type=float, default=0, help="jeda detik antar bubble (kalau mau GPU tidak panas)")
    ap.add_argument("--keep-text", action="store_true", help="biarkan teks bubble terbaca VLM (konteks tambahan)")
    ap.add_argument("--margin", type=int, default=600)
    ap.add_argument("--max-width", type=int, default=700)
    ap.add_argument("--max-cands", type=int, default=8)
    ap.add_argument("--blank-frac", type=float, default=0.06)
    ap.add_argument("--min-pixels", type=int, default=256 * 28 * 28)
    ap.add_argument("--max-pixels", type=int, default=1024 * 28 * 28)
    ap.add_argument("--ids", help="hanya bubble_id ini (dipisah koma), untuk memeriksa kasus tertentu")
    ap.add_argument("--save-preview", action="store_true", help="simpan crop yang dilihat VLM ke OUT/preview")
    ap.add_argument("--redo", action="store_true", help="abaikan hasil lama (dipakai bersama --ids)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", action="store_true", help="hanya ringkas hasil yang sudah ada")
    a = ap.parse_args()

    out = Path(a.out); (out / "preview").mkdir(parents=True, exist_ok=True)
    res_path = out / "verify_results.jsonl"
    if a.report:
        return report(res_path, out / "verify_disagree.csv")

    done = set()
    if res_path.exists() and not a.dry_run and not a.redo:
        done = {json.loads(l)["bubble_id"] for l in res_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    want = set(a.ids.split(",")) if a.ids else None
    lo, hi = a.chapters.split("-")
    root = Path(a.panels).resolve()

    todo = []
    for jf in sorted(Path(a.dir).glob("ch*.json")):
        d = json.loads(jf.read_text(encoding="utf-8"))
        if not (lo <= d["chapter"] <= hi):
            continue
        for k, p in enumerate(d["panels"]):
            for b in p["bubbles"]:
                if (b["class"] == "dialog_bubble" and (b.get("text") or "").strip() and b["id"] not in done
                        and V.is_named(b.get("speaker")) and (want is None or b["id"] in want)):
                    todo.append((d, k, b))
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(todo)} bubble ber-nama akan diperiksa (sudah selesai: {len(done)})")
    if not todo:
        return

    model = proc = None
    if not a.dry_run:
        print("Memuat model...", a.model)
        model, proc = V.load_model(a.model, a.load_4bit, a.min_pixels, a.max_pixels)

    t0 = time.time()
    with open(res_path, "a", encoding="utf-8") as fout:
        for n, (d, k, b) in enumerate(todo, 1):
            img, cands = V.build_crop(d["panels"], k, b, root, d["chapter"], a.margin, a.max_width, a.max_cands,
                                      a.blank_frac, erase=not a.keep_text)
            labels = [c["label"] for c in cands]
            assigned = find_assigned(cands, b)
            note = ("The bubble text is visible: use it only as extra context; the tail direction and positions "
                    "have priority." if a.keep_text else
                    "The text inside all speech bubbles has been erased on purpose.")
            prompt = V.PROMPT.format(cands=", ".join(map(str, labels)) if labels else "none", note=note)
            if a.dry_run:
                img.save(out / "preview" / f"{b['id']}.png")
                print(f"{n}. {b['id']}  JSON: {b['speaker']}  kotak JSON = "
                      f"{assigned['label'] if assigned else 'TIDAK ADA di crop'}  kandidat {labels}")
                continue
            if a.save_preview:
                img.save(out / "preview" / f"{b['id']}.png")
            raw = V.ask(model, proc, img, prompt) if labels else '{"speaker": "offscreen"}'
            r = V.parse_answer(raw, labels)
            vc = next((c for c in cands if c["label"] == r["label"]), None)
            rec = {"bubble_id": b["id"], "chapter": d["chapter"], "panel": d["panels"][k]["panel"],
                   "text": b.get("text"), "speaker_json": b["speaker"],
                   "json_label": assigned["label"] if assigned else None,
                   "vlm_label": r["label"], "vlm_name": vc["name"] if vc else None,
                   "tail": r["tail"], "confidence": r["confidence"],
                   "verdict": verdict(r, cands, assigned, b["box"]), "raw": raw}
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n"); fout.flush()
            if n % 10 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"  {n}/{len(todo)}  ({el / n:.1f} dtk/bubble, sisa ~{(len(todo) - n) * el / n / 60:.0f} mnt)")
            if a.sleep:
                time.sleep(a.sleep)
    if not a.dry_run:
        report(res_path, out / "verify_disagree.csv")


if __name__ == "__main__":
    main()
