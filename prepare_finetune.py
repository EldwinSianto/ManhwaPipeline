"""
prepare_finetune.py — dataset finetuning speaker dari label manual (annotations/manual_labels.csv).

  python prepare_finetune.py                      # -> finetune/{train,test}.jsonl, finetune/cards/*.jpg, finetune/label_map.csv

Label dibakukan ke: nama tokoh (cluster + nama baru), anon_cNNN, Narration, SFX, Unknown (bukan tokoh bernama). "Bukan dialog" dibuang.
Pembagian per chapter: setiap chapter kelima (ch010, ch015, ..., ch060) = uji.
Setiap contoh membawa K bubble sebelumnya (teks + label manual) untuk konteks urutan percakapan.
Dipakai juga sebagai modul: from prepare_finetune import canon
"""
import argparse, csv, json, re
from collections import Counter
from pathlib import Path

NEW_NAMES = {"홍애라", "김광운", "이창범"}
ANON = re.compile(r"anon_c\d+")
NARR = {"(narasi berita)", "(keterangan)", "title", "(caption pesan)", "(penyiar berita)", "(suara sistem telepon)",
        "(suara telepon)"}
SFX = {"sfx", "ringtone", "phone ringtone", "games", "(efek suara)", "(efek suara game)",
       "unknown (efek suara, adegan komik)", "narration (efek suara)"}



# salah ketik label manual -> nama baku
ALIAS = {"박동2": "박동", "지황규": "황규", "송세나\\": "송세나", "설민수'dad": "설민수's dad", "설민수'mom": "설민수's mom"}
# tokoh bernama = label manual berupa nama Hangul ("박미진") atau keluarga tokoh ("설민수's mom")
NAMED = re.compile(r"^[가-힣]{2,4}(?:'s (?:mom|dad))?$")


def load_names(path="output/pass2/names.json", labels="annotations/manual_labels.csv"):
    p = Path(path)
    base = {v for v in json.loads(p.read_text(encoding="utf-8"))["cluster_names"].values() if v} if p.exists() else set()
    if Path(labels).exists():   # roster lama names.json tidak memuat tokoh yang muncul belakangan (박미진, 최기량, ...)
        base |= {s for r in csv.DictReader(open(labels, encoding="utf-8-sig"))
                 if NAMED.match(s := ALIAS.get(r["speaker"].strip(), r["speaker"].strip()))}
    return base | NEW_NAMES


NAMES = load_names()


def canon(s):
    s = (s or "").strip()
    s = ALIAS.get(s, s)
    low = s.lower()
    if not s or s == "Bukan dialog":
        return None
    if s in NAMES:
        return s
    m = ANON.search(s)
    if m:
        return m.group(0)
    if low in SFX:
        return "SFX"
    if low.startswith(("narration", "naration")) or low in NARR or low in ("judul", "titile"):
        return "Narration"
    return "Unknown"            # unknown / npc / figuran / "Unknown (ciri)": pembicara bukan tokoh bernama


def main():
    global NAMES
    import make_cards as MC
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="annotations/manual_labels.csv")
    ap.add_argument("--dir", default="output_speaker_vf")
    ap.add_argument("--panels", default="panels")
    ap.add_argument("--names", default="output/pass2/names.json")
    ap.add_argument("--out", default="finetune")
    ap.add_argument("--context", type=int, default=4)
    ap.add_argument("--width", type=int, default=576)
    ap.add_argument("--test-every", type=int, default=5)
    ap.add_argument("--no-cards", action="store_true")
    a = ap.parse_args()
    NAMES = load_names(a.names)
    split = lambda ch: "test" if int(ch[2:]) % a.test_every == 0 else "train"

    rows = list(csv.DictReader(open(a.labels, encoding="utf-8-sig")))
    lab = {r["bubble_id"]: canon(r["speaker"]) for r in rows}
    out = Path(a.out)
    (out / "cards").mkdir(parents=True, exist_ok=True)
    with open(out / "label_map.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["label_asli", "label_baku", "jumlah"])
        for s, n in Counter(r["speaker"] for r in rows).most_common():
            w.writerow([s, canon(s) or "(dibuang)", n])

    fonts = (MC.load_font(26), MC.load_font(20), MC.load_font(18))
    files = {"train": open(out / "train.jsonl", "w", encoding="utf-8"), "test": open(out / "test.jsonl", "w", encoding="utf-8")}
    cnt = {"train": Counter(), "test": Counter()}
    for jf in sorted(Path(a.dir).glob("ch*.json")):
        ch = jf.stem
        d = json.loads(jf.read_text(encoding="utf-8"))
        items = [(k, b) for k, p in enumerate(d["panels"]) for b in p["bubbles"]
                 if b["class"] == "dialog_bubble" and (b.get("text") or "").strip()]
        items = [(k, b) for k, b in items if lab.get(b["id"], "?") is not None]       # buang "Bukan dialog"
        for i, (k, b) in enumerate(items):
            y = lab.get(b["id"])
            if not y:
                continue
            img = out / "cards" / f"{b['id']}.jpg"
            if not a.no_cards and not img.exists():
                c = MC.build_card(d["panels"], k, b, Path(a.panels), ch, 330, 690, fonts)
                c = c.crop((0, 92, c.width, c.height))
                c = c.resize((a.width, max(1, int(c.height * a.width / c.width))))
                c.save(img, "JPEG", quality=90)
            ctx = [[x["id"], (x.get("text") or "").replace("\n", " "), lab.get(x["id"]) or "?"]
                   for _, x in items[max(0, i - a.context):i]]
            rec = {"id": b["id"], "chapter": ch, "image": img.as_posix(), "text": (b.get("text") or "").replace("\n", " "),
                   "target": y, "json_speaker": b.get("speaker"), "ctx": ctx}
            s = split(ch)
            files[s].write(json.dumps(rec, ensure_ascii=False) + "\n")
            cnt[s][y] += 1
    for f in files.values():
        f.close()

    classes = sorted(set(cnt["train"]) | set(cnt["test"]))
    json.dump({"classes": classes}, open(out / "classes.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"latih {sum(cnt['train'].values())} | uji {sum(cnt['test'].values())} | kelas {len(classes)}")
    for c in sorted(classes, key=lambda c: -(cnt['train'][c] + cnt['test'][c])):
        flag = "  <- tidak ada di latih" if cnt["train"][c] == 0 else ("  <- tidak ada di uji" if cnt["test"][c] == 0 else "")
        print(f"  {c:10s} latih {cnt['train'][c]:4d}  uji {cnt['test'][c]:3d}{flag}")


if __name__ == "__main__":
    main()
