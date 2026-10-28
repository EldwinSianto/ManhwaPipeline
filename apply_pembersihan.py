"""
apply_pembersihan.py — terapkan pembersihan OCR ke output_speaker_vf/ untuk chapter yang BELUM dilabel.

Masukan:
  annotations/pembersihan_<rentang>.csv          (clean_ocr_json.py: aksi otomatis + kasus ragu)
  annotations/baca_ulang_<rentang>.csv           (reocr_union.py: baca ulang area gabungan)
  annotations/pembersihan_keputusan_<rentang>.csv (keputusan cek visual untuk kasus ragu, per kelompok)

Aturan:
  - kelompok ragu -> ikut keputusan visual: "+" gabung, "|" balon terpisah, huruf tak disebut dibuang, "=teks" teks hasil baca mata
  - aksi otomatis yang menyentuh kelompok ragu dilewati (sudah diputuskan manual)
  - "gabung" otomatis: teks baca ulang area gabungan dipakai bila conf >= 0.85 (atau >= 0.8 dan mirip sambungan
    teks lama), selain itu sambungan teks lama
  - "duplikat" otomatis: teks terpanjang
  - terakhir urutan baca per potongan: atas->bawah, sejajar (<= 40 px) kiri->kanan
Bubble yang hilang TIDAK dihapus dari JSON: diberi "clean_status" (digabung/duplikat/dibuang) + "clean_ke";
annotate.py menyembunyikannya. Bubble kepala menyimpan "text_ocr_asli", "gabung_dari", "clean_sumber".
Salinan asli: output_speaker_vf_mentah/ (sekali, tidak ditimpa). Chapter yang sudah punya label manual dilewati.

  python apply_pembersihan.py --chapters ch061-ch217 [--dry-run]
"""
import argparse, csv, difflib, json, re, shutil
from collections import Counter, defaultdict
from pathlib import Path

KINDS = ("dialog_bubble", "narration_box")
norm = lambda t: re.sub(r"[\s.,!?~…;:\-'\"‘’“”]", "", t or "")
END = re.compile(r"[.!?…~)\]」\"'ㅋㅎ;]\s*$")
# sama dengan KREDIT di build_final_dataset.py + email/instagram yang terbaca rusak ("Xㄱ002 8enae", "인별 @..", BGM)
KREDIT = re.compile(r"채색\s*도움|채색/명암|글\s*/\s*그림|illust|작가님|naver\.com|instagram|인별|@hyuno|별이삼[샵삽삼]"
                    r"|^\s*[#X]\d+#\s*$|^\s*제\s*\d+\s*화\s*$|님의\s*말\s*:?\s*$|^\s*X\s?[ㄱ7w]?\s?0{1,2}2\s|BGM", re.I)


def overlap_small(p, q):
    ix = max(0, min(p[2], q[2]) - max(p[0], q[0])); iy = max(0, min(p[3], q[3]) - max(p[1], q[1]))
    sm = min((p[2] - p[0]) * (p[3] - p[1]), (q[2] - q[0]) * (q[3] - q[1])) or 1
    return ix * iy / sm


def hov(p, q):
    return max(0, min(p[2], q[2]) - max(p[0], q[0])) / max(1, min(p[2] - p[0], q[2] - q[0]))


def concat(texts):
    out = ""
    for t in texts:
        t = (t or "").strip()
        if t and norm(t) not in norm(out):
            out = (out + " " + t).strip()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chapters", required=True)
    ap.add_argument("--dir", default="output_speaker_vf")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    rng = a.chapters
    rep = list(csv.DictReader(open(f"annotations/pembersihan_{rng}.csv", encoding="utf-8-sig")))
    reocr = {r["ids"]: r for r in csv.DictReader(open(f"annotations/baca_ulang_{rng}.csv", encoding="utf-8-sig"))}
    dec = list(csv.DictReader(open(f"annotations/pembersihan_keputusan_{rng}.csv", encoding="utf-8-sig")))
    manual = {r["bubble_id"] for r in csv.DictReader(open("annotations/manual_labels.csv", encoding="utf-8-sig"))}

    by_ch = defaultdict(lambda: {"auto": [], "dec": []})
    ragu_ids = set()
    for d in dec:
        ids = d["ids"].split(";")
        ragu_ids |= set(ids)
        by_ch[ids[0][:5]]["dec"].append(d)
    for r in rep:
        if r["aksi"] in ("duplikat", "gabung") and not (set(r["ids"].split(";")) & ragu_ids):
            by_ch[r["chapter"]]["auto"].append(r)

    lo, _, hi = rng.partition("-")
    stats = Counter()
    for f in sorted(Path(a.dir).glob("ch*.json")):
        ch = f.stem
        if not (lo <= ch <= hi):
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        P = d["panels"]
        ids_ch = [b["id"] for p in P for b in p["bubbles"]]
        if any(i in manual for i in ids_ch):
            print(f"{ch}: sudah ada label manual -> dilewati"); stats["chapter dilewati"] += 1
            continue
        if any(b.get("clean_status") or b.get("clean_sumber") for p in P for b in p["bubbles"]):
            print(f"{ch}: sudah dibersihkan -> dilewati"); continue
        by = {b["id"]: b for p in P for b in p["bubbles"]}

        def head_set(head, others, text, src):
            h = by[head]
            h.setdefault("text_ocr_asli", h["text"])
            h["text"] = text
            h["clean_sumber"] = src
            if others:
                h["gabung_dari"] = h.get("gabung_dari", []) + others

        def gone(i, status, to):
            if by[i].get("clean_status"):
                return
            by[i]["clean_status"] = status
            if to:
                by[i]["clean_ke"] = to
            stats[status] += 1

        decided = {i for x in by_ch[ch]["dec"] for i in x["ids"].split(";")}

        # 1. keputusan visual per kelompok
        for x in by_ch[ch]["dec"]:
            ids = x["ids"].split(";")
            letters = {chr(65 + n): i for n, i in enumerate(ids)}
            keep = set()
            for seg in [s for s in x["keputusan"].split("|") if s.strip() and s.strip() != "-"]:
                part, _, text = seg.partition("=")
                mem = [letters[c] for c in part.split("+") if c.strip()]
                keep |= set(mem)
                head, others = mem[0], mem[1:]
                if not text and others:
                    rr = reocr.get(";".join([head, others[0]])) or reocr.get(";".join([others[0], head]))
                    text = rr["teks_baca_ulang"] if (rr and len(others) == 1 and rr["teks_baca_ulang"].strip()) else \
                        concat(by[i]["text"] for i in mem)
                if text or others:
                    head_set(head, others, (text or by[head]["text"]).strip(), "cek visual")
                    stats["teks ditetapkan cek visual"] += bool(text)
                for i in others:
                    gone(i, "digabung", head)
            for i in ids:
                if i not in keep:
                    gone(i, "dibuang", "")

        # 2. aksi otomatis
        for r in by_ch[ch]["auto"]:
            ids = [i for i in r["ids"].split(";") if not by[i].get("clean_status")]
            if len(ids) < 2:
                continue
            head, other = ids[0], ids[1]
            if r["aksi"] == "duplikat":
                t = max((by[head]["text"], by[other]["text"]), key=lambda s: len(norm(s)))
                head_set(head, [other], t, "otomatis: deteksi dobel")
                gone(other, "duplikat", head)
            else:
                old = concat([by[head]["text"], by[other]["text"]])
                rr = reocr.get(r["ids"])
                t = old
                conf = float(rr["conf"] or 0) if rr else 0
                # baris yang terpotong garis batas sering terbaca rusak di dua potongan; area gabungan membacanya utuh
                if rr and rr["teks_baca_ulang"].strip() and (conf >= 0.85 or (conf >= 0.8 and
                        difflib.SequenceMatcher(None, norm(rr["teks_baca_ulang"]), norm(old)).ratio() >= 0.7)):
                    t = rr["teks_baca_ulang"].strip(); stats["gabung: teks baca ulang"] += 1
                head_set(head, [other], t, "otomatis: balon terbelah batas potongan")
                gone(other, "digabung", head)

        # 2b. kredit penulis / judul / pemberitahuan (bukan cerita)
        for p in P:
            for b in p["bubbles"]:
                if b["class"] in KINDS and not b.get("clean_status") and b["id"] not in decided and KREDIT.search(b.get("text") or ""):
                    gone(b["id"], "kredit", "")

        # 2c. caption terpecah per baris: kotak narasi bertumpuk (celah <= 15 px, sejajar), baris atas belum
        #     diakhiri tanda akhir kalimat -> satu caption (berantai untuk 3 baris atau lebih)
        for p in P:
            bs = sorted([b for b in p["bubbles"] if b["class"] == "narration_box" and (b.get("text") or "").strip()
                         and not b.get("clean_status") and b["id"] not in decided], key=lambda b: b["box"][1])
            nxt = {}
            for x in bs:
                for y in bs:
                    A, B = x["box"], y["box"]
                    if x is y or y["id"] in nxt.values() or x["id"] in nxt:
                        continue
                    if -20 <= B[1] - A[3] <= 15 and B[1] > A[1] and overlap_small(A, B) <= 0.3 and hov(A, B) >= 0.5 \
                            and not END.search(x["text"].strip()):
                        nxt[x["id"]] = y["id"]
            starts = [i for i in nxt if i not in nxt.values()]
            for s in starts:
                chain = [s]
                while chain[-1] in nxt:
                    chain.append(nxt[chain[-1]])
                head_set(s, chain[1:], " ".join(by[i]["text"].strip() for i in chain), "otomatis: caption terpecah per baris")
                for i in chain[1:]:
                    gone(i, "digabung", s)
                stats["caption digabung (rantai)"] += 1

        # 3. urutan baca per potongan
        for p in P:
            bs = [b for b in p["bubbles"] if b["class"] in KINDS and (b.get("text") or "").strip() and not b.get("clean_status")]
            rows, new = [], []
            for b in sorted(bs, key=lambda b: b["box"][1]):
                if rows and b["box"][1] - rows[-1][0]["box"][1] <= 40:
                    rows[-1].append(b)
                else:
                    rows.append([b])
            for rw in rows:
                new += sorted(rw, key=lambda b: b["box"][0])
            if [b["id"] for b in new] != [b["id"] for b in bs]:
                p["urutan_ocr_asli"] = [b["id"] for b in p["bubbles"]]
                slots = [n for n, b in enumerate(p["bubbles"]) if b in bs]
                for n, b in zip(slots, new):
                    p["bubbles"][n] = b
                stats["potongan diurutkan ulang"] += 1

        stats["chapter"] += 1
        if not a.dry_run:
            raw = Path(a.dir + "_mentah"); raw.mkdir(exist_ok=True)
            if not (raw / f.name).exists():
                shutil.copy2(f, raw / f.name)
            f.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")

    for k, v in stats.items():
        print(f"  {k:32} {v}")
    print("(dry-run, tidak ada file diubah)" if a.dry_run else f"-> {a.dir}/ (asli di {a.dir}_mentah/)")


if __name__ == "__main__":
    main()
