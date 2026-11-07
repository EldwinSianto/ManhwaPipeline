"""
prepare_scene.py — tahap 3: pembaca adegan dengan memori chapter.

Satu contoh = strip beberapa potongan panel berurutan (bubble diberi label B1.., tokoh diberi nomor merah),
+ memori chapter (tokoh yang sudah muncul + dialog terakhir beserta pembicaranya) + teks semua bubble di adegan.
Jawaban: satu baris per bubble, "B1: nama".

  python prepare_scene.py      # -> finetune_scene/{train,test}.jsonl, strips/*.jpg

Latih: jendela 4 potongan, geser 2 (tumpang-tindih); memori dari label manual yang sebagian dirusak.
Uji: jendela tidak tumpang-tindih, dibaca berurutan oleh scene_eval.py (memori dari tebakan model sendiri).
Dipakai juga sebagai modul (build_prompt, CLASSES).

Resep v3 (lihat make_bundle_scene_v3.py):
  python prepare_scene.py --max-ch ch217 --new-classes --replay-frac 0 --narasi --with-type --oversample-rare 150 \\
      --trainseq --out finetune_scene_v3
  --narasi: kotak teks milik tokoh (monolog batin) ikut; --with-type: jawab "B1: nama | thought";
  --trainseq: jendela chapter latih tanpa tumpang-tindih untuk scheduled sampling (ss_memory.py).
Eksperimen nama di kotak (v3n): resep v3 + --box-names assoc_data/ident_pred.json --out finetune_scene_v3n
  kotak tokoh merah diberi nama tebakan pengenal ("3 박동", yakin >= 0,7; selain itu "3 ?"). Chapter latih: 20% nama
  disembunyikan dan 4% diganti nama tokoh lain supaya mirip chapter uji (uji: 29% kotak bernama, 4,6% salah; latih
  tanpa derau: 36%, 0,6%). Chapter uji: nama apa adanya. Prompt mendapat satu kalimat tambahan (classes.json box_names).
  Hasil 8B: gold 62,0 -> 65,4%, seq 48,4 -> 58,3%, tapi lebih buruk saat nama pembicara tak tampil (jalan pintas:
  menyalin nama). v3n2: + --strip-tanpa-nama 0.5 (separuh strip latih semua kotak "?", tetap belajar mengenali sendiri).
Balon hasil pembersihan (clean_status: duplikat/gabungan/kredit) tidak pernah diikutkan; teks memakai koreksi_teks.csv.
"""
import argparse, csv, json, random
from pathlib import Path

from prepare_finetune import canon

CLASSES = json.load(open("finetune/classes.json", encoding="utf-8"))["classes"] if Path("finetune/classes.json").exists() else []
NON_CHAR = {"Unknown", "Figuran", "UNK", "Narration", "SFX"}
MAIN = {"박동", "양진수", "지수원", "설효림", "이리나", "정철규", "성희준"}
# tipe teks (kolom tipe label manual) <-> kata di prompt/jawaban (--with-type)
TIPE2EN = {"ucapan": "speech", "pikiran": "thought", "narasi": "narration", "tulisan": "writing",
           "efek_suara": "sfx", "ingatan": "memory"}
EN2TIPE = {v: k for k, v in TIPE2EN.items()}


def data_config(data_dir):
    """opsi format data yang dipakai saat prepare (disimpan di <data>/classes.json); data lama = semua False"""
    p = Path(data_dir) / "classes.json"
    c = json.load(open(p, encoding="utf-8")) if p.exists() else {}
    return {"narasi": bool(c.get("narasi")), "with_type": bool(c.get("with_type")), "box_names": bool(c.get("box_names"))}


def default_tipe(speaker, tipe, kind):
    """tipe baku seperti build_final_dataset.py: kosong -> ucapan (balon) / pikiran (kotak teks milik tokoh)"""
    if speaker == "Narration":
        return "narasi"
    if speaker == "SFX":
        return "efek_suara"
    return tipe if tipe in TIPE2EN else ("ucapan" if kind == "dialog_bubble" else "pikiran")


def memory_text(cast, recent):
    if not cast and not recent:
        return "Memory: (start of chapter, nothing read yet)"
    lines = "\n".join(f"{sp}: {txt[:40]}" for sp, txt in recent) or "(none)"
    return (f"Memory from earlier in this chapter:\nCharacters seen so far: {', '.join(cast) or '(none)'}\n"
            f"Recent dialogue (oldest first):\n{lines}")


def build_prompt(memory, bubbles, classes, refs=None, narasi=False, with_type=False, box_names=False):
    """refs = nama tokoh di lembar referensi (gambar kedua); None = format lama tanpa referensi.
    narasi = kotak teks (narasi / pikiran tanpa balon) ikut diberi label B; with_type = jawab juga tipenya."""
    bl = "\n".join(f"B{b['n']}: {b['text']}" for b in bubbles)
    ref = ""
    if refs is not None:
        ref = ("Second image: reference sheet of the characters most likely in this scene, each with their most recent "
               "appearance (name on top). Clothes and hair may have changed since; match faces, hair and build.\n")
        classes = list(classes) + [n for n in refs if n not in classes]
    boxes = ("speech bubbles or text boxes (narration, or a character's inner thoughts written without a bubble)"
             if narasi else "speech bubbles")
    if with_type:
        answer = (f"Answer one line per bubble as 'B1: label | type'. Labels: {', '.join(classes)}. "
                  f"Types: {', '.join(TIPE2EN.values())} (thought = inner voice, not said aloud).")
    else:
        answer = f"Answer one line per bubble as 'B1: label'. Labels: {', '.join(classes)}."
    return ("You are reading a Korean webtoon chapter scene by scene, like a human reader.\n"
            f"Image: a vertical strip of the current scene. Blue boxes labelled B1, B2, ... are {boxes}. "
            "Red numbered boxes are characters."
            + (" The name after the number is a guess from a character recognizer (it can be wrong; "
               "'?' = not recognized)." if box_names else "") + "\n"
            f"{ref}{memory}\n"
            f"Bubbles in this scene (reading order):\n{bl}\n"
            "For each bubble, who says it? Use the bubble tails, who is present, the conversation flow, "
            f"{'the reference sheet ' if refs is not None else ''}and the memory. " + answer)


def answer_line(b, with_type=False):
    return f"B{b['n']}: {b['target']}" + (f" | {TIPE2EN[b['tipe']]}" if with_type else "")


def update_memory(cast, recent, bubbles, speakers, keep=10):
    for b, sp in zip(bubbles, speakers):
        if sp not in NON_CHAR and sp not in cast and sp != "?":
            cast.append(sp)
        recent.append((sp, b["text"]))
    del recent[:-keep]


def main():
    from PIL import Image, ImageDraw
    import make_cards as MC
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="annotations/manual_labels.csv")
    ap.add_argument("--dir", default="output_speaker_vf")
    ap.add_argument("--panels", default="panels")
    ap.add_argument("--out", default="finetune_scene")
    ap.add_argument("--window", type=int, default=4)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--replay", default="finetune_box/train.jsonl")
    ap.add_argument("--replay-frac", type=float, default=0.3)
    ap.add_argument("--reuse-strips", default="", help="folder strip yang sudah ada (gambar tidak bergantung label)")
    ap.add_argument("--oversample", action="store_true", help="adegan berisi Unknown / tokoh langka dimasukkan 2x")
    ap.add_argument("--test-every", type=int, default=5)
    ap.add_argument("--test-only", action="store_true", help="hanya buat data uji (mis. untuk eksperimen ukuran jendela)")
    ap.add_argument("--only", default="", help="mis. ch173: hanya chapter ini, semuanya dijadikan data uji (uji buta chapter baru)")
    ap.add_argument("--from-ch", default="", help="mis. ch061: semua chapter >= ini dijadikan data uji (dipakai bersama --exclude)")
    ap.add_argument("--exclude", default="", help="chapter yang dilewati, mis. ch173")
    ap.add_argument("--max-ch", default="ch060", help="chapter terakhir untuk data latih/uji biasa (label manual lengkap)")
    ap.add_argument("--skip", default="ch200", help="chapter yang tidak dipakai sama sekali (ch200 = spesial QnA)")
    ap.add_argument("--blind", default="ch173", help="chapter uji buta: selalu masuk uji, tidak pernah latih")
    ap.add_argument("--new-classes", action="store_true", help="susun ulang daftar label dari label manual (bukan finetune/classes.json lama)")
    ap.add_argument("--refs", action="store_true", help="tambahkan lembar referensi tokoh (gambar kedua, ref_select.py) "
                    "ke contoh latih; data uji membuat lembarnya saat dibaca (scene_eval.py --refs)")
    ap.add_argument("--infer", action="store_true", help="mode tebak (chapter tanpa label): pakai koreksi_teks.csv, "
                    "lewati balon yang digabung/dibuang/kredit, simpan speaker MAGI di field 'magi'")
    ap.add_argument("--narasi", action="store_true", help="kotak teks (narration_box: narasi / pikiran tanpa balon) ikut diberi label B")
    ap.add_argument("--with-type", action="store_true", help="jawaban 'B1: nama | tipe' (speech/thought/narration/...)")
    ap.add_argument("--oversample-rare", type=int, default=0, metavar="K",
                    help="adegan latih berisi tokoh dengan < K balon (seluruh label) dimasukkan 2x")
    ap.add_argument("--box-names", default="", help="ident_pred.json: nama tebakan pengenal ditulis di kotak tokoh (v3n)")
    ap.add_argument("--strip-tanpa-nama", type=float, default=0.0,
                    help="--box-names: peluang strip latih tanpa nama sama sekali (semua kotak '?')")
    ap.add_argument("--trainseq", action="store_true", help="tulis juga trainseq.jsonl: chapter latih dengan jendela tidak "
                    "tumpang-tindih (seperti uji), untuk tebakan scene_eval --split trainseq -> ss_memory.py")
    a = ap.parse_args()
    global CLASSES

    # teks yang sudah dikoreksi pengguna (sama dengan yang tampil di aplikasi anotasi)
    kor = {}
    if Path("annotations/koreksi_teks.csv").exists():
        kor = {r["bubble_id"]: r for r in csv.DictReader(open("annotations/koreksi_teks.csv", encoding="utf-8-sig"))}
    rows = list(csv.DictReader(open(a.labels, encoding="utf-8-sig")))
    lab = {r["bubble_id"]: canon(r["speaker"]) for r in rows}
    tipe_fix = {r["bubble_id"]: r["tipe_usulan"] for r in csv.DictReader(open("annotations/koreksi_tipe.csv", encoding="utf-8-sig"))} \
        if Path("annotations/koreksi_tipe.csv").exists() else {}
    tipe_lab = {r["bubble_id"]: tipe_fix.get(r["bubble_id"], r.get("tipe", "")) for r in rows}
    if a.new_classes:
        CLASSES = sorted({v for v in lab.values() if v})
    freq = {}
    for v in lab.values():
        if v:
            freq[v] = freq.get(v, 0) + 1
    kinds = ("dialog_bubble", "narration_box") if a.narasi else ("dialog_bubble",)
    F_NUM, F_B = MC.load_font(40), MC.load_font(40)
    out = Path(a.out)
    (out / "strips").mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    def ov(p, q):
        ix = max(0, min(p[2], q[2]) - max(p[0], q[0])); iy = max(0, min(p[3], q[3]) - max(p[1], q[1]))
        sm = min((p[2] - p[0]) * (p[3] - p[1]), (q[2] - q[0]) * (q[3] - q[1])) or 1
        return ix * iy / sm

    import zlib
    idp = json.load(open(a.box_names, encoding="utf-8")) if a.box_names else None
    pool = [x for x in CLASSES if x not in NON_CHAR and not x.startswith("anon_")]

    def box_name(ch, j, i, train, r):
        v = idp.get(f"{ch}|{j}|{i}")
        if not v or v[0] == "lain" or v[1] < 0.7:
            return "?", 0.0
        nm = canon(v[0])
        if train:                                    # derau supaya mirip chapter uji
            u = r.random()
            if u < 0.2:
                return "?", 0.0
            if u < 0.2 + 0.04 * 0.8:
                nm = r.choice([x for x in pool if x != nm])
        return nm, v[1]

    def strip(ch, panels, js, bubbles, path, train=False):
        H = sum(panels[j].get("height", 1600) for j in js)
        im = Image.new("RGB", (690, H), "white")
        d = ImageDraw.Draw(im)
        y, boxes, names = 0, [], []
        r = random.Random(zlib.crc32(path.name.encode()))
        kosong = train and a.strip_tanpa_nama > 0 and r.random() < a.strip_tanpa_nama
        for j in js:
            p = Path(a.panels) / ch / panels[j]["panel"]
            if p.exists():
                im.paste(Image.open(p).convert("RGB"), (0, y))
            for m in panels[j].get("magi_characters", []):
                bb = [m["box"][0], m["box"][1] + y, m["box"][2], m["box"][3] + y]
                hit = next((k for k, g in enumerate(boxes) if ov(g, bb) > 0.8), None)
                nm = None if idp is None else ("?", 0.0) if kosong else box_name(ch, j, m["det"], train, r)
                if hit is None:
                    boxes.append(bb); names.append(nm)
                elif nm and nm[1] > names[hit][1]:
                    names[hit] = nm
            for b in bubbles:
                if b["j"] == j:
                    b["abs"] = [b["box"][0], b["box"][1] + y, b["box"][2], b["box"][3] + y]
            y += panels[j].get("height", 1600)
        order = sorted(range(len(boxes)), key=lambda k: (round(boxes[k][1] / 80), boxes[k][0]))
        for n, k in enumerate(order, 1):
            g = boxes[k]
            t = str(n) if names[k] is None else f"{n} {names[k][0]}"
            d.rectangle(g, outline=(230, 0, 0), width=4)
            d.rectangle([g[0], g[1], g[0] + d.textlength(t, font=F_NUM) + 12, g[1] + 46], fill=(0, 0, 0))
            d.text((g[0] + 6, g[1] + 1), t, fill="white", font=F_NUM)
        for b in bubbles:
            x1, y1, x2, y2 = b["abs"]
            d.rectangle([x1, y1, x2, y2], outline=(20, 90, 230), width=6)
            t = f"B{b['n']}"
            tw = d.textlength(t, font=F_B) + 12
            ty = max(0, y1 - 46)
            d.rectangle([x1, ty, x1 + tw, ty + 46], fill=(20, 90, 230))
            d.text((x1 + 6, ty + 1), t, fill="white", font=F_B)
        y = 0
        for j in js[:-1]:
            y += panels[j].get("height", 1600)
            d.line([0, y, 690, y], fill=(120, 120, 120), width=3)
        im = im.resize((a.width, int(H * a.width / 690)))
        im.save(path, "JPEG", quality=88)

    def noisy(cast, recent):
        if rng.random() < 0.2:
            return [], []
        c = [x for x in cast if rng.random() > 0.2]
        if rng.random() < 0.3:
            extra = rng.choice([x for x in CLASSES if x not in NON_CHAR])
            if extra not in c:
                c.insert(rng.randrange(len(c) + 1), extra)
        r = []
        for sp, t in recent:
            u = rng.random()
            r.append(("?" if u < 0.2 else (rng.choice(CLASSES) if u < 0.3 else sp), t))
        return c, r

    picker = None
    if a.refs:
        from ref_select import RefPicker, sheet
        picker = RefPicker(labels=a.labels)
        (out / "refs").mkdir(parents=True, exist_ok=True)
    files = {s: open(out / f"{s}.jsonl", "w", encoding="utf-8") for s in ("train", "test") + (("trainseq",) if a.trainseq else ())}
    nwin = {"train": 0, "test": 0, "trainseq": 0}
    nbub = {"train": 0, "test": 0, "trainseq": 0}
    rare = lambda t: a.oversample_rare and t not in NON_CHAR and freq.get(t, 0) < a.oversample_rare
    for jf in sorted(Path(a.dir).glob("ch*.json")):
        ch = jf.stem
        if ch in a.skip.split(","):
            continue
        s = "test" if int(ch[2:]) % a.test_every == 0 or ch in a.blind.split(",") else "train"
        if a.only:
            if ch not in a.only.split(","):
                continue
            s = "test"
        if a.from_ch:
            if ch < a.from_ch or ch in a.exclude.split(","):
                continue
            s = "test"
        elif not a.only and ch > a.max_ch:      # chapter berlabel penuh saja (ch061+ belum berlabel; ch173 = uji buta)
            continue
        if a.test_only and s == "train":
            continue
        d = json.loads(jf.read_text(encoding="utf-8"))
        P = d["panels"]
        allb = []
        for j, p in enumerate(P):
            for b in p["bubbles"]:
                if b["class"] not in kinds or not (b.get("text") or "").strip():
                    continue
                if b.get("clean_status"):       # digabung/duplikat/kredit/dibuang (apply_pembersihan.py): tidak dilabel
                    continue
                k = kor.get(b["id"], {})
                if a.infer and k.get("status") in ("kredit", "duplikat"):
                    continue
                if lab.get(b["id"], "?") is None or (not a.infer and b["id"] not in lab):   # "Bukan dialog" / tanpa label
                    continue
                text = k["teks_baru"] if k.get("status") == "koreksi" and k.get("teks_baru") else (b.get("text") or "")
                tgt = lab.get(b["id"]) or "UNK"
                allb.append({"id": b["id"], "j": j, "box": b["box"], "text": text.replace("\n", " "), "target": tgt,
                             "magi": canon(b.get("speaker")) if a.infer else None, "kind": b["class"],
                             "tipe": default_tipe(tgt, tipe_lab.get(b["id"], ""), b["class"]) if tgt != "UNK" else None})
        splits = [(s, a.stride if s == "train" else a.window)]
        if a.trainseq and s == "train":
            splits.append(("trainseq", a.window))        # jendela sama dengan uji; strip sama dengan jendela latih kelipatan 4
        for s2, stride in splits:
            for w0 in range(0, len(P), stride):
                js = list(range(w0, min(w0 + a.window, len(P))))
                bubbles = [dict(b) for b in allb if b["j"] in js]
                if not bubbles:
                    continue
                for n, b in enumerate(bubbles, 1):
                    b["n"] = n
                path = out / "strips" / f"{ch}_w{w0:03d}.jpg"
                if a.reuse_strips and (Path(a.reuse_strips) / path.name).exists():
                    path = Path(a.reuse_strips) / path.name
                if not path.exists():
                    strip(ch, P, js, bubbles, path, train=s == "train")
                before = [b for b in allb if b["j"] < w0]
                cast, recent = [], []
                update_memory(cast, recent, before, [b["target"] for b in before])
                rec = {"id": f"{ch}_w{w0:03d}", "chapter": ch, "image": path.as_posix(), "w0": w0,
                       "bubbles": [{k: b[k] for k in ("id", "n", "text", "target", "magi", "tipe", "kind", "j")
                                    if b.get(k) is not None} for b in bubbles], "ctx": []}
                reps = 2 if s2 == "train" and ((a.oversample and any(b["target"] not in MAIN for b in bubbles))
                                               or any(rare(b["target"]) for b in bubbles)) else 1
                for rep in range(reps):
                    if s2 == "train":
                        c, r = noisy(cast, recent)
                        names = None
                        if picker:          # referensi hanya dari chapter sebelumnya; cast dari memori (berisik) seperti saat tebak
                            refs = picker.pick(ch, cast=c, texts=[b["text"] for b in bubbles])
                            rp = out / "refs" / f"{ch}_w{w0:03d}_{rep}.jpg"
                            if not rp.exists():
                                sheet(refs, rp)
                            rec["refs"], names = rp.as_posix(), [n for n, _, _ in refs]
                            rec["ref_names"] = names
                        rec["prompt"] = build_prompt(memory_text(c, r), bubbles, CLASSES, names, a.narasi, a.with_type,
                                                     bool(a.box_names))
                        rec["target"] = "\n".join(answer_line(b, a.with_type) for b in bubbles)
                    files[s2].write(json.dumps(rec, ensure_ascii=False) + "\n")
                nwin[s2] += 1
                nbub[s2] += len(bubbles)
    if a.replay and Path(a.replay).exists() and not a.test_only:
        rep = [l for l in Path(a.replay).read_text(encoding="utf-8").splitlines() if l.strip()]
        rng.shuffle(rep)
        rep = rep[:int(nwin["train"] * a.replay_frac)]
        for l in rep:
            files["train"].write(l + "\n")
        print(f"replay tahap 1+2 ditambahkan: {len(rep)}")
    for f in files.values():
        f.close()
    json.dump({"classes": CLASSES, "narasi": a.narasi, "with_type": a.with_type, "box_names": bool(a.box_names)},
              open(out / "classes.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"latih: {nwin['train']} adegan ({nbub['train']} bubble, tiap bubble muncul ~2x) | "
          f"uji: {nwin['test']} adegan ({nbub['test']} bubble)"
          + (f" | trainseq: {nwin['trainseq']} adegan" if a.trainseq else ""))


if __name__ == "__main__":
    main()
