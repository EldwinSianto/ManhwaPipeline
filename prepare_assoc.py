"""
prepare_assoc.py — data untuk model DL pengait balon -> kotak tokoh (train_assoc.py).

Untuk setiap balon dialog berlabel: potongan halaman bersih (panel sebelum/sesudah, balon +-330 px, sama dengan
prepare_grounding.py) + daftar kotak tokoh MAGI di potongan itu (kotak ganda orang yang sama digabung).
Jawaban diturunkan dari label manual + nama kotak (cluster), aturan sama dengan tahap 2:
  tepat satu kotak bernama X (labelmu)                 -> indeks kotak itu
  label Narration / SFX, atau tidak ada kotak X dan
  semua kotak bernama orang lain                        -> null (pembicara tidak di kotak mana pun)
  selain itu (Unknown / kotak tanpa nama)               -> target kosong: tidak dipakai latih/uji asosiasi,
                                                           tetap disimpan untuk menebak (gabung dengan VLM)

  python prepare_assoc.py                 # -> assoc_data/{train,test}.jsonl + assoc_data/img/<ch>/*.jpg
"""
import argparse, csv, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

from prepare_finetune import canon

ap = argparse.ArgumentParser()
ap.add_argument("--labels", default="annotations/manual_labels.csv")
ap.add_argument("--dir", default="output_speaker_vf")
ap.add_argument("--panels", default="panels")
ap.add_argument("--out", default="assoc_data")
ap.add_argument("--width", type=int, default=384, help="lebar gambar simpanan (halaman asli 690)")
ap.add_argument("--margin", type=int, default=330)
ap.add_argument("--test-every", type=int, default=5)
ap.add_argument("--skip", default="ch200")
ap.add_argument("--blind", default="ch173")
ap.add_argument("--workers", type=int, default=6)
a = ap.parse_args()

NON_NAME = ("UNK", "anon", "None", "Unknown", "Figuran")


def overlap(p, q):
    ix = max(0, min(p[2], q[2]) - max(p[0], q[0])); iy = max(0, min(p[3], q[3]) - max(p[1], q[1]))
    small = min((p[2] - p[0]) * (p[3] - p[1]), (q[2] - q[0]) * (q[3] - q[1])) or 1
    return ix * iy / small


def window(panels, k, bubble):
    """potongan di sekitar balon: (lapisan panel, y0, y1, kotak balon, kotak tokoh) dalam koordinat halaman 690."""
    layers, y, off = [], 0, 0
    for j in (k - 1, k, k + 1):
        if 0 <= j < len(panels):
            layers.append((j, y, panels[j]))
            if j == k:
                off = y
            y += panels[j].get("height", 1600)
    bx = [bubble["box"][0], bubble["box"][1] + off, bubble["box"][2], bubble["box"][3] + off]
    y0, y1 = max(0, bx[1] - a.margin), min(y, bx[3] + a.margin)
    h = y1 - y0
    boxes = []
    for j, ly, q in layers:
        for i, m in enumerate(q.get("magi_characters", [])):
            b = [m["box"][0], m["box"][1] + ly - y0, m["box"][2], m["box"][3] + ly - y0]
            if min(b[3], h) - max(b[1], 0) < 40:
                continue
            b = [b[0], max(0, b[1]), b[2], min(h, b[3])]
            hit = next((g for g in boxes if overlap(g["box"], b) > 0.8), None)
            if hit:
                hit["names"].add(str(m.get("name")))
                hit["slices"].add(j - k)
                hit["orig"].append((j, i, m["box"]))
                if (b[2] - b[0]) * (b[3] - b[1]) > (hit["box"][2] - hit["box"][0]) * (hit["box"][3] - hit["box"][1]):
                    hit["box"] = b
            else:
                boxes.append({"box": b, "names": {str(m.get("name"))}, "slices": {j - k}, "orig": [(j, i, m["box"])]})
    boxes.sort(key=lambda g: (round(g["box"][1] / 80), g["box"][0]))
    return layers, y0, y1, [bx[0], bx[1] - y0, bx[2], bx[3] - y0], boxes


def target(y, boxes):
    if y in ("Narration", "SFX"):
        return -1
    if y in ("Unknown", "UNK", "Figuran") or not y:
        return None
    hits = [n for n, g in enumerate(boxes) if y in g["names"]]
    if len(hits) > 1:
        hits = [n for n in hits if 0 in boxes[n]["slices"]]
    if len(hits) == 1:
        return hits[0]
    if not hits and all(not nm.startswith(NON_NAME) for g in boxes for nm in g["names"]):
        return -1
    return None


def do_chapter(jf):
    ch = jf.stem
    lab = {r["bubble_id"]: canon(r["speaker"]) for r in csv.DictReader(open(a.labels, encoding="utf-8-sig"))
           if r["bubble_id"].startswith(ch + "_")}
    d = json.loads(jf.read_text(encoding="utf-8"))
    out_img = Path(a.out) / "img" / ch
    out_img.mkdir(parents=True, exist_ok=True)
    cache, rows = {}, []
    s = a.width / 690
    for k, p in enumerate(d["panels"]):
        for b in p["bubbles"]:
            if b["class"] != "dialog_bubble" or b.get("clean_status") or b["id"] not in lab:
                continue
            layers, y0, y1, bb, boxes = window(d["panels"], k, b)
            canvas = Image.new("RGB", (690, int(y1 - y0)), "white")
            for j, ly, q in layers:
                if ly + q.get("height", 1600) > y0 and ly < y1:
                    if j not in cache:
                        f = Path(a.panels) / ch / q["panel"]
                        cache[j] = Image.open(f).convert("RGB") if f.exists() else None
                    if cache[j] is not None:
                        canvas.paste(cache[j], (0, int(ly - y0)))
            img = out_img / f"{b['id']}.jpg"
            canvas.resize((a.width, max(1, round(canvas.height * s)))).save(img, "JPEG", quality=88)
            sb, magi = b.get("speaker_box"), -1
            if sb:
                magi = next((n for n, g in enumerate(boxes) for jj, _, ob in g["orig"]
                             if jj == k and sum(abs(u - v) for u, v in zip(ob, sb)) <= 12), -1)
            rows.append({"id": b["id"], "chapter": ch, "image": img.as_posix(), "size": [a.width, round(canvas.height * s)],
                         "bubble": [round(v * s, 1) for v in bb], "speaker": lab[b["id"]], "text": b.get("text") or "",
                         "boxes": [[round(v * s, 1) for v in g["box"]] for g in boxes],
                         "names": [sorted(g["names"]) for g in boxes], "slices": [sorted(g["slices"]) for g in boxes],
                         "orig": [[[jj, i] for jj, i, _ in g["orig"]] for g in boxes],   # (panel, indeks magi_characters)
                         "magi": magi, "target": target(lab[b["id"]], boxes)})
        for j in [j for j in cache if j < k]:          # panel yang sudah lewat tidak dipakai lagi
            del cache[j]
    return ch, rows


if __name__ == "__main__":
    skip = set(a.skip.split(","))
    chapters = [f for f in sorted(Path(a.dir).glob("ch*.json")) if f.stem not in skip]
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    files = {s: open(out / f"{s}.jsonl", "w", encoding="utf-8") for s in ("train", "test")}
    stat = {s: {"box": 0, "null": 0, "kosong": 0} for s in files}
    with ProcessPoolExecutor(a.workers) as ex:
        for ch, rows in ex.map(do_chapter, chapters):
            s = "test" if int(ch[2:]) % a.test_every == 0 or ch in a.blind.split(",") else "train"
            for r in rows:
                files[s].write(json.dumps(r, ensure_ascii=False) + "\n")
                stat[s]["kosong" if r["target"] is None else "null" if r["target"] < 0 else "box"] += 1
            print(ch, len(rows), flush=True)
    for f in files.values():
        f.close()
    print(stat)
