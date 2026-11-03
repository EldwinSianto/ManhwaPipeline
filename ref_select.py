"""
ref_select.py — memilih referensi tokoh "terbaru" untuk satu adegan (dipakai prepare/scene_eval versi referensi).

Signifikansi tokoh n saat membaca chapter c (mirip prioritized replay: baru & sering = penting):
    S(n, c) = sum_{c' < c} jumlah_balon(n, c') * GAMMA ** (c - c' - 1)        (+ BONUS bila n sudah bicara di chapter c)
    + SEBUT bila nama tokoh disebut di teks adegan (mis. "광운아" -> 김광운; tokoh yang dipanggil biasanya hadir)
Sumber jumlah balon: label manual; untuk chapter tanpa label, tebakan model (bobot TEBAKAN_W, karena belum pasti).
Referensi tiap tokoh terpilih: K crop galeri dari chapter < c, yang paling baru (penampilan terbaru); bila tidak ada, potret wiki.

  python ref_select.py ch072_w004      # contoh: tulis lembar referensi untuk adegan itu ke characters/contoh_ref_<id>.png
"""
import csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path

GAMMA, BONUS, TEBAKAN_W, SEBUT = 0.8, 50.0, 0.5, 40.0
N_REF, K_CROP = 8, 2
NON_CHAR = {"Unknown", "Narration", "SFX", "UNK", "Figuran", "?"}
chn = lambda ch: int(ch[2:])


class RefPicker:
    def __init__(self, labels="annotations/manual_labels.csv", guesses=(), gallery="characters/galeri.json"):
        from prepare_finetune import canon
        self.count = defaultdict(Counter)               # chapter -> Counter(nama -> bobot balon)
        manual = set()
        for r in csv.DictReader(open(labels, encoding="utf-8-sig")):
            n = canon(r["speaker"])
            if n and n not in NON_CHAR:
                self.count[r["bubble_id"][:5]][n] += 1
            manual.add(r["bubble_id"])
        for g in guesses:                               # jsonl hasil scene_eval --mode infer
            if Path(g).exists():
                for l in open(g, encoding="utf-8"):
                    r = json.loads(l)
                    if r["id"] not in manual and r["pred"] not in NON_CHAR and not r["pred"].startswith("INVALID"):
                        self.count[r["id"][:5]][r["pred"]] += TEBAKAN_W
        self.gal = json.load(open(gallery, encoding="utf-8"))

    def add_guess(self, bubble_id, pred):
        """tebakan baru saat membaca (scene_eval): ikut menaikkan signifikansi tokoh untuk chapter berikutnya"""
        if pred not in NON_CHAR and not pred.startswith("INVALID"):
            self.count[bubble_id[:5]][pred] += TEBAKAN_W

    def mentioned(self, texts):
        """nama tokoh yang disebut: nama lengkap, atau nama depan + 아/야/이/씨/형/누나/오빠/언니/선배"""
        import re
        t = " ".join(texts)
        out = set()
        for n in self.gal:
            if re.fullmatch(r"[가-힣]{3}", n) and (n in t or re.search(n[1:] + r"(아|야|이[가는도랑]?|씨|형|누나|오빠|언니|선배)", t)):
                out.add(n)
        return out

    def significance(self, ch, cast=(), texts=()):
        c, s = chn(ch), Counter()
        for c2, cnt in self.count.items():
            d = c - chn(c2)
            if d >= 1:
                for n, v in cnt.items():
                    s[n] += v * GAMMA ** (d - 1)
        for n in cast:
            if n not in NON_CHAR:
                s[n] += BONUS
        for n in self.mentioned(texts):
            s[n] += SEBUT
        return s

    def pick(self, ch, cast=(), texts=(), n_ref=N_REF):
        """[(nama, skor, [gambar...])] — tokoh paling signifikan beserta crop terbaru sebelum chapter ch."""
        out = []
        for n, sc in self.significance(ch, cast, texts).most_common():
            items = self.gal.get(n, [])
            crops = [i for i in items if i["src"] != "wiki" and chn(i["chapter"]) < chn(ch)][-K_CROP:]
            if not crops:
                crops = [i for i in items if i["src"] == "wiki"]
            if crops:
                out.append((n, sc, [i["img"] for i in crops]))
            if len(out) == n_ref:
                break
        return out


def sheet(refs, path, cell_h=150):
    """lembar referensi: satu kolom per tokoh (nama di atas, crop terbaru di bawahnya)."""
    from PIL import Image, ImageDraw
    import make_cards as MC
    f = MC.load_font(22)
    if not refs:                                        # awal cerita: belum ada tokoh yang terlihat
        S = Image.new("RGB", (320, 60), "white")
        ImageDraw.Draw(S).text((10, 18), "(no references yet)", fill="black", font=f)
        S.save(path)
        return S
    cols = []
    for n, _, imgs in refs:
        ims = [Image.open(p).convert("RGB") for p in imgs]
        ims = [i.resize((max(1, int(i.width * cell_h / i.height)), cell_h)) for i in ims]
        w = max(max(i.width for i in ims), 90)
        col = Image.new("RGB", (w, 30 + sum(i.height + 4 for i in ims)), "white")
        d = ImageDraw.Draw(col)
        d.text((w // 2, 14), n, fill="black", font=f, anchor="mm")
        y = 30
        for i in ims:
            col.paste(i, ((w - i.width) // 2, y)); y += i.height + 4
        cols.append(col)
    S = Image.new("RGB", (sum(c.width + 8 for c in cols), max(c.height for c in cols)), "#ddd")
    x = 0
    for c in cols:
        S.paste(c, (x, 0)); x += c.width + 8
    S.save(path)
    return S


if __name__ == "__main__":
    wid = sys.argv[1]
    rp = RefPicker(guesses=["colab/tebakan_32b.jsonl"])
    rec = next(r for r in map(json.loads, open("finetune_scene_infer/test.jsonl", encoding="utf-8")) if r["id"] == wid)
    texts = [b["text"] for b in rec["bubbles"]]
    print("disebut:", rp.mentioned(texts))
    refs = rp.pick(wid[:5], texts=texts)
    for n, sc, imgs in refs:
        print(f"{n:8s} skor {sc:6.1f}  " + ", ".join(Path(i).stem for i in imgs))
    sheet(refs, f"characters/contoh_ref_{wid}.png")
    print("->", f"characters/contoh_ref_{wid}.png")
