"""
build_final_dataset.py — gabungkan semua menjadi dataset final untuk text mining.

Sumber: output_speaker_vf/*.json (bubble + kotak narasi), annotations/manual_labels.csv (pembicara + tipe),
annotations/koreksi_teks.csv (koreksi OCR), annotations/koreksi_urutan.csv (urutan baca).
Keluaran (folder dataset_final/):
  dialog_final.csv     satu baris per teks, urut baca: chapter, urutan, bubble_id, pembicara, tipe, teks, ...
  dibuang.csv          baris yang dikeluarkan beserta alasannya (kredit, duplikat, bukan dialog, tanpa label)
  ringkasan.txt        jumlah per tokoh / tipe

  python build_final_dataset.py
"""
import csv, difflib, json, re
from collections import Counter, defaultdict
from pathlib import Path

from prepare_finetune import canon, NAMES as NAMES_ALL

OUT = Path("dataset_final")
OUT.mkdir(exist_ok=True)
lab = {r["bubble_id"]: r for r in csv.DictReader(open("annotations/manual_labels.csv", encoding="utf-8-sig"))}
kor = {r["bubble_id"]: r for r in csv.DictReader(open("annotations/koreksi_teks.csv", encoding="utf-8-sig"))}
urut = {r["bubble_id"]: r for r in csv.DictReader(open("annotations/koreksi_urutan.csv", encoding="utf-8-sig"))}
tipe_fix = {r["bubble_id"]: r["tipe_usulan"] for r in csv.DictReader(open("annotations/koreksi_tipe.csv", encoding="utf-8-sig"))}     if Path("annotations/koreksi_tipe.csv").exists() else {}
norm = lambda t: re.sub(r"[\s.,!?~…;:\-]", "", t)


def speaker_and_type(raw, tipe, kind):
    s = canon(raw)
    if s is None:
        return None, None
    if not tipe:
        tipe = "narasi" if s in ("Narration", "SFX") else ("ucapan" if kind == "dialog_bubble" else "pikiran")
    if s in ("Narration", "SFX"):
        tipe = "narasi" if s == "Narration" else "efek_suara"
    return s, tipe


rows, drop, BOX = [], [], {}


def same_bubble(a, b):
    """kotak tumpang-tindih di potongan yang sama, atau satu bubble terbelah batas potongan panel."""
    (k1, p, h1), (k2, q, h2) = BOX[a], BOX[b]
    if k1 == k2:
        ix = max(0, min(p[2], q[2]) - max(p[0], q[0])); iy = max(0, min(p[3], q[3]) - max(p[1], q[1]))
        sm = min((p[2] - p[0]) * (p[3] - p[1]), (q[2] - q[0]) * (q[3] - q[1])) or 1
        return ix * iy / sm > 0.3
    (k1, p, h1), (k2, q, h2) = sorted([BOX[a], BOX[b]], key=lambda t: t[0])
    return k2 == k1 + 1 and p[3] > h1 - 60 and q[1] < 60 and min(p[2], q[2]) > max(p[0], q[0])
for jf in sorted(Path("output_speaker_vf").glob("ch*.json")):
    ch = jf.stem
    d = json.loads(jf.read_text(encoding="utf-8"))
    for k, p in enumerate(d["panels"]):
        bs = [b for b in p["bubbles"] if b["class"] in ("dialog_bubble", "narration_box") and (b.get("text") or "").strip()]
        pos = {b["id"]: i for i, b in enumerate(bs)}
        bs.sort(key=lambda b: int(urut[b["id"]]["urutan_baru"]) if b["id"] in urut else pos[b["id"]])
        for i, b in enumerate(bs):
            bid, text = b["id"], b["text"].strip()
            base = {"chapter": ch, "panel": k, "bubble_id": bid, "jenis_kotak": b["class"]}
            BOX[bid] = (k, b["box"], p.get("height", 1600))
            kr = kor.get(bid)
            if kr and kr["status"] in ("kredit", "duplikat"):
                drop.append({**base, "teks": text, "alasan": kr["status"] + (": " + kr["catatan"] if kr["catatan"] else "")})
                continue
            if kr and kr["status"] in ("koreksi", "ragu") and kr["teks_baru"].strip():
                text = kr["teks_baru"].strip()
            m = lab.get(bid)
            if not m:
                drop.append({**base, "teks": text, "alasan": "belum dilabel"})
                continue
            sp, tipe = speaker_and_type(m["speaker"], m.get("tipe", ""), b["class"])
            tipe = tipe_fix.get(bid, tipe)
            if sp is None:
                drop.append({**base, "teks": text, "alasan": "bukan dialog (label X)"})
                continue
            rows.append({**base, "urut_panel": i, "pembicara": sp, "label_asli": m["speaker"], "tipe": tipe,
                         "teks": text.replace("\n", " "), "teks_ocr_asli": b["text"].strip().replace("\n", " "),
                         "teks_dikoreksi": int(bool(kr and kr["status"] in ("koreksi", "ragu"))),
                         "teks_ragu": int(bool(kr and kr["status"] == "ragu")), "catatan": m.get("catatan", "")})

# duplikat: pembicara sama, teks (hampir) sama, DAN kotaknya satu bubble (tumpang / terbelah batas potongan) -> simpan versi terpanjang
keep, seen = [], defaultdict(list)
for r in rows:
    key = (r["chapter"], r["pembicara"])
    dup = None
    for o in seen[key]:
        if same_bubble(o["bubble_id"], r["bubble_id"]):
            a, c = norm(o["teks"]), norm(r["teks"])
            if a and c and (a in c or c in a or difflib.SequenceMatcher(None, a, c).ratio() >= 0.6):
                dup = o
                break
    if dup:
        if len(norm(r["teks"])) > len(norm(dup["teks"])):
            drop.append({k: dup[k] for k in ("chapter", "panel", "bubble_id", "jenis_kotak", "teks")} | {"alasan": f"duplikat dari {dup['bubble_id']} (diganti teks lebih lengkap dari {r['bubble_id']})"})
            dup.update({k: r[k] for k in r if k not in ("bubble_id", "panel", "urut_panel")})
        else:
            drop.append({k: r[k] for k in ("chapter", "panel", "bubble_id", "jenis_kotak", "teks")} | {"alasan": f"duplikat dari {dup['bubble_id']}"})
        continue
    seen[key].append(r)
    keep.append(r)

# teks dari layar HP/komputer (pesan, komentar minihompy, notifikasi) yang dilabel Narration/efek suara
SCREEN = re.compile(r"\(\d\d\.\d\d\)|님의|님께|님을|님이|일촌|미니홈|NAME|Updated|PHOTO|ALBUM|대화상대|로그인|보내는이|보낸이|^\S{1,4}\s?[:：]\s?\S")
SENDER = re.compile(r"^\s*([가-힣]{2,4})\s?(?:\([^)]*\))?\s?[:：]|^\s*([가-힣]{2,4})\s.*\(\d\d\.\d\d\)")
SHORT = {"방동": "박동", "준현": "이준현", "진수": "양진수", "수원": "지수원", "효림": "설효림", "리나": "이리나", "진경": "김진경"}
for r in keep:
    r["layar"] = 0
    if r["tipe"] not in ("narasi", "efek_suara") or not SCREEN.search(r["teks"]):
        continue
    r["layar"] = 1
    m = SENDER.search(r["teks"])
    name = (m.group(1) or m.group(2)) if m else None
    if name and "님의 말" not in r["teks"] and "보내" not in r["teks"] and "보낸" not in r["teks"]:
        r["pembicara"] = SHORT.get(name, name) if SHORT.get(name, name) in NAMES_ALL else "Unknown"
        r["tipe"] = "tulisan"
for r in keep:
    if r["tipe"] == "tulisan":
        r["layar"] = r.get("layar", 0) or int(bool(SCREEN.search(r["teks"])))

for n, r in enumerate(keep, 1):
    r["urutan"] = n
F = ["urutan", "chapter", "panel", "urut_panel", "bubble_id", "jenis_kotak", "pembicara", "tipe", "teks",
     "layar", "label_asli", "teks_ocr_asli", "teks_dikoreksi", "teks_ragu", "catatan"]
with open(OUT / "dialog_final.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=F); w.writeheader(); w.writerows({k: r[k] for k in F} for r in keep)
with open(OUT / "dibuang.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=["chapter", "panel", "bubble_id", "jenis_kotak", "teks", "alasan"]); w.writeheader(); w.writerows(drop)

sp, tp = Counter(r["pembicara"] for r in keep), Counter(r["tipe"] for r in keep)
st = defaultdict(Counter)
for r in keep:
    st[r["pembicara"]][r["tipe"]] += 1
lines = [f"dataset final: {len(keep)} teks | dibuang {len(drop)}",
         "dibuang menurut alasan: " + str(dict(Counter(x['alasan'].split(':')[0].split(' dari')[0] for x in drop))),
         "per tipe: " + str(dict(tp)), "", "per pembicara (total | ucapan / pikiran / tulisan / ingatan):"]
for s, n in sp.most_common():
    lines.append(f"  {s:12s} {n:5d} | {st[s]['ucapan']:4d} / {st[s]['pikiran']:4d} / {st[s]['tulisan']:3d} / {st[s]['ingatan']:3d}")
(OUT / "ringkasan.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines[:4] + lines[5:25]))
