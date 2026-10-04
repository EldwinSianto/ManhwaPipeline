"""
vlm_speaker.py — biarkan VLM (mis. Qwen2.5-VL-7B) memilih siapa yang bicara, dari kandidat Magi.

Pembagian tugas:
  Magi : mendeteksi karakter + mengenali siapa mereka (kotak -> cluster -> names.json)
  VLM  : memilih KOTAK NOMOR BERAPA yang mengucapkan bubble itu, dengan mengikuti ekor bubble.
         VLM tidak pernah menebak NAMA. Nama selalu diambil dari rantai Magi.

Yang dilihat VLM: potongan strip webtoon di sekitar bubble (potongan sebelum/sesudahnya ikut
ditumpuk, jadi pembicara di file sebelah bisa dipilih), kotak MERAH bernomor = kandidat,
kotak BIRU 'B' = bubble target. TEKS SEMUA BUBBLE DIHAPUS (diputihkan) supaya VLM memutuskan dari
bentuk bubble & ekornya, bukan dari isi kalimat. Kalau isi kalimat ikut terbaca, label speaker
akan bocor informasi gaya bicara yang nanti justru mau diklasifikasi.

Jalankan di venv TERPISAH dari Magi (versi transformers Qwen-VL biasanya lebih baru).

  1) lihat dulu apa yang dilihat VLM (tanpa GPU / tanpa model):
       python vlm_speaker.py --dry-run --limit 10
       -> output_vlm/preview/*.png
  2) uji di kartu yang sudah kamu nilai:
       python vlm_speaker.py --select csv --csv speaker_check.csv --load-4bit
  3) jalankan penuh:  python vlm_speaker.py --select doubtful --load-4bit
     (bisa dihentikan lalu dilanjutkan; bubble yang sudah dijawab dilewati)
"""
import argparse, csv, json, re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PROMPT = """This is a crop of a Korean webtoon (dashed grey lines mark cuts between image slices). \
{note}
The BLUE box labelled B is the speech bubble to analyse. RED boxes with numbers are candidate characters ({cands}).
Follow the bubble's tail (its pointed end) to find who is speaking. The speaker is the character the tail \
points to, NOT the character being spoken to, and not simply the nearest character.
If the tail points at a place with no numbered character (speaker outside the crop, drawn in another slice, \
or off-panel), answer "offscreen". If you cannot decide, answer "unsure".
Reply with JSON only: {{"tail": "up|down|left|right|none", "speaker": <number>|"offscreen"|"unsure", "confidence": "high|medium|low"}}"""


def font(size):
    for f in ("arialbd.ttf", "arial.ttf", "malgunbd.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except Exception:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def tag_layout(draw, taken, box, text, size, W, H):
    """Tentukan posisi label supaya tidak menimpa label lain (kotak yang saling tumpang tindih
    di kerumunan membuat nomor tertutup dan tidak bisa dipilih VLM)."""
    f = font(size)
    l, t, r, b = draw.textbbox((0, 0), text, font=f)
    tw, th = (r - l) + 12, (b - t) + 10
    x1, y1, x2, y2 = box
    opts = [(x1 + 3, y1 + 3), (x2 - tw - 3, y1 + 3), (x1 + 3, y1 - th - 3), (x2 - tw - 3, y1 - th - 3),
            (x1 + 3, y2 - th - 3), (x2 - tw - 3, y2 - th - 3), (x1 + 3, y1 + th + 6),
            (x2 - tw - 3, y1 + th + 6), (x1 + 3, y1 + 2 * th + 9), (x2 - tw - 3, y1 + 2 * th + 9)]

    def free(p):
        rc = (p[0], p[1], p[0] + tw, p[1] + th)
        return (rc[0] >= 0 and rc[1] >= 0 and rc[2] <= W and rc[3] <= H and
                all(rc[2] <= q[0] or rc[0] >= q[2] or rc[3] <= q[1] or rc[1] >= q[3] for q in taken))

    pos = next((p for p in opts if free(p)), opts[0])
    taken.append((pos[0], pos[1], pos[0] + tw, pos[1] + th))
    return {"x": pos[0], "y": pos[1], "w": tw, "h": th, "t": t, "text": text, "f": f}


def tag_draw(draw, lay, color):
    draw.rectangle([lay["x"], lay["y"], lay["x"] + lay["w"], lay["y"] + lay["h"]], fill=color)
    draw.text((lay["x"] + 6, lay["y"] + 3 - lay["t"]), lay["text"], fill="white", font=lay["f"])


def gap_of(b):
    sb = b.get("speaker_box")
    if not sb:
        return None
    bx = b["box"]
    gx = max(0, max(bx[0], sb[0]) - min(bx[2], sb[2]))
    gy = max(0, max(bx[1], sb[1]) - min(bx[3], sb[3]))
    return (gx * gx + gy * gy) ** 0.5


def doubtful(b, h, edge_px=80):
    g = gap_of(b)
    at_edge = b["box"][1] < edge_px or b["box"][3] > h - edge_px
    return g is None or g >= 30 or at_edge or not b.get("speaker") or str(b["speaker"]).startswith("UNK")


def is_named(name):
    return bool(name) and not str(name).startswith("UNK")


def has_named_candidate(panels, k):
    """Ada karakter ber-nama (menurut names.json) di potongan k-1, k, k+1? Kalau tidak, VLM tidak mungkin
    menghasilkan label bernama untuk bubble itu."""
    return any(is_named(c.get("name")) for j in (k - 1, k, k + 1) if 0 <= j < len(panels)
               for c in panels[j].get("magi_characters", []))


def build_crop(panels, k, bubble, root, chapter, margin, max_w, max_cands, blank=0.06, erase=True):
    """Tumpuk potongan k-1, k, k+1; potong di sekitar bubble; gambar kandidat; putihkan teks bubble."""
    layers, y, off = [], 0, 0
    for j in (k - 1, k, k + 1):
        if 0 <= j < len(panels):
            q = panels[j]
            layers.append({"j": j, "y": y, "w": q.get("width", 690), "h": q.get("height", 1600), "q": q})
            if j == k:
                off = y
            y += q.get("height", 1600)
    W = max(L["w"] for L in layers)
    bx = [bubble["box"][0], bubble["box"][1] + off, bubble["box"][2], bubble["box"][3] + off]
    y0, y1 = max(0, bx[1] - margin), min(y, bx[3] + margin)
    canvas = Image.new("RGB", (W, int(y1 - y0)), "white")
    for L in layers:
        path = root / chapter / L["q"]["panel"]
        if path.exists() and L["y"] + L["h"] > y0 and L["y"] < y1:
            canvas.paste(Image.open(path).convert("RGB"), (0, int(L["y"] - y0)))
    d = ImageDraw.Draw(canvas)

    for L in layers:                                   # 1) putihkan teks semua bubble
        for b in L["q"]["bubbles"]:
            if erase and b["class"] in ("dialog_bubble", "narration_box"):
                x1, a, x2, c = b["box"]
                w, h = x2 - x1, c - a
                area = [x1 + blank * w, a + L["y"] - y0 + blank * h, x2 - blank * w, c + L["y"] - y0 - blank * h]
                # bubble bicara berbentuk elips -> putihkan ELIPS (garis luar tidak rusak); narasi berbentuk kotak
                (d.ellipse if b["class"] == "dialog_bubble" else d.rectangle)(area, fill="white")

    cands = []                                         # 2) kandidat: karakter Magi di ketiga potongan
    for L in layers:
        for c in L["q"].get("magi_characters", []):
            x1, a, x2, e = c["box"]
            sbox = [x1, a + L["y"], x2, e + L["y"]]
            if sbox[3] < y0 or sbox[1] > y1:
                continue
            cands.append({"slice": L["j"] - k, "det": c["det"], "name": c["name"], "row": c.get("row"),
                          "cluster": c.get("cluster"), "box": sbox,
                          "box_cur": [x1, a + L["y"] - off, x2, e + L["y"] - off]})
    cy = (bx[1] + bx[3]) / 2
    cands.sort(key=lambda c: abs((c["box"][1] + c["box"][3]) / 2 - cy))
    cands = sorted(cands[:max_cands], key=lambda c: (c["box"][1], c["box"][0]))
    taken, Wc, Hc = [], canvas.width, canvas.height
    b_lay = tag_layout(d, taken, [bx[0], bx[1] - y0, bx[2], bx[3] - y0], "B", 40, Wc, Hc)   # B dapat tempat dulu
    lays = []
    for n, c in enumerate(cands, 1):
        c["label"] = n
        x1, a, x2, e = c["box"]
        lays.append(([x1, a - y0, x2, e - y0], tag_layout(d, taken, [x1, a - y0, x2, e - y0], str(n), 40, Wc, Hc)))
    for box, lay in lays:
        d.rectangle(box, outline=(224, 0, 0), width=5)
        tag_draw(d, lay, (224, 0, 0))
    d.rectangle([bx[0], bx[1] - y0, bx[2], bx[3] - y0], outline=(20, 90, 230), width=6)
    tag_draw(d, b_lay, (20, 90, 230))
    for L in layers[1:]:                               # garis batas potongan
        d.line([0, L["y"] - y0, W, L["y"] - y0], fill=(120, 120, 120), width=3)
    if W > max_w:
        canvas = canvas.resize((max_w, max(1, int(canvas.height * max_w / W))), Image.LANCZOS)
    return canvas, cands


def parse_answer(text, labels):
    m = re.search(r"\{.*?\}", text or "", re.S)
    out = {"answer": "unsure", "label": None, "tail": None, "confidence": None}
    if not m:
        return out
    try:
        j = json.loads(m.group(0))
    except Exception:
        return out
    out["tail"], out["confidence"] = j.get("tail"), j.get("confidence")
    sp = j.get("speaker")
    if isinstance(sp, str) and sp.strip().isdigit():
        sp = int(sp)
    if isinstance(sp, int) and sp in labels:
        out["answer"], out["label"] = str(sp), sp
    elif isinstance(sp, str) and sp.lower() in ("offscreen", "unsure"):
        out["answer"] = sp.lower()
    return out


def load_model(name, load4, min_px, max_px):
    import torch
    from transformers import AutoProcessor
    kw = {"device_map": "auto"}
    if load4:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4")
    try:
        from transformers import AutoModelForImageTextToText as M
    except ImportError:
        from transformers import Qwen2_5_VLForConditionalGeneration as M
    if load4:
        model = M.from_pretrained(name, **kw)
    else:                                   # transformers baru: dtype=, lama: torch_dtype=
        try:
            model = M.from_pretrained(name, dtype=torch.bfloat16, **kw)
        except TypeError:
            model = M.from_pretrained(name, torch_dtype=torch.bfloat16, **kw)
    model.eval()
    try:
        proc = AutoProcessor.from_pretrained(name, min_pixels=min_px, max_pixels=max_px)
    except Exception as e:                  # API pemroses berubah antar versi; gambar sudah kita kecilkan sendiri
        print(f"  (min/max_pixels tidak dipakai: {type(e).__name__})")
        proc = AutoProcessor.from_pretrained(name)
    return model, proc


def ask(model, proc, image, prompt):
    import torch
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], images=[image], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=60, do_sample=False)
    return proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="output_speaker")
    ap.add_argument("--panels", default="panels")
    ap.add_argument("--out", default="output_vlm")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--load-4bit", action="store_true", help="hemat VRAM (disarankan untuk GPU 16 GB)")
    ap.add_argument("--select", choices=["all", "doubtful", "named", "rescue", "csv"], default="doubtful",
                    help="named = hanya bubble yang Magi beri nama (verifikasi/koreksi); "
                         "rescue = bubble tanpa nama tapi ada karakter ber-nama di sekitarnya (peluang dapat nama); "
                         "doubtful = semua yang meragukan (termasuk UNK, paling banyak & paling mahal)")
    ap.add_argument("--sec-per-bubble", type=float, default=1.9,
                    help="untuk perkiraan waktu (hasil ukur: 45 bubble / 84 detik pada RTX 5060 Ti, 4-bit)")
    ap.add_argument("--csv", help="untuk --select csv: file dengan kolom bubble_id (mis. speaker_check.csv)")
    ap.add_argument("--chapters", default="ch006-ch060")
    ap.add_argument("--limit", type=int, default=0, help="0 = tanpa batas")
    ap.add_argument("--margin", type=int, default=600, help="konteks atas/bawah bubble (px)")
    ap.add_argument("--max-width", type=int, default=700)
    ap.add_argument("--max-cands", type=int, default=8)
    ap.add_argument("--blank-frac", type=float, default=0.06,
                    help="bagian tepi bubble yang TIDAK diputihkan (garis luar tetap utuh). "
                         "Kalau sisa huruf masih kelihatan di preview, kecilkan (mis. 0.03); "
                         "kalau garis bubble ikut terhapus, besarkan (mis. 0.10)")
    ap.add_argument("--min-pixels", type=int, default=256 * 28 * 28)
    ap.add_argument("--max-pixels", type=int, default=1024 * 28 * 28)
    ap.add_argument("--keep-text", action="store_true",
                    help="JANGAN hapus teks bubble: VLM boleh membaca isi kalimat sebagai konteks tambahan. "
                         "Simpan hasilnya di --out yang berbeda supaya bisa dibandingkan dengan versi tanpa teks")
    ap.add_argument("--dry-run", action="store_true", help="hanya simpan gambar preview, tanpa model")
    a = ap.parse_args()

    lo, hi = a.chapters.split("-")
    out = Path(a.out); (out / "preview").mkdir(parents=True, exist_ok=True)
    res_path = out / "vlm_results.jsonl"
    done = set()
    if res_path.exists() and not a.dry_run:
        done = {json.loads(l)["bubble_id"] for l in res_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    wanted = None
    if a.select == "csv":
        wanted = {r["bubble_id"] for r in csv.DictReader(open(a.csv, encoding="utf-8-sig"))}
    root = Path(a.panels).resolve()

    todo = []
    for jf in sorted(Path(a.dir).glob("ch*.json")):
        d = json.loads(jf.read_text(encoding="utf-8"))
        if not (lo <= d["chapter"] <= hi):
            continue
        for k, p in enumerate(d["panels"]):
            for b in p["bubbles"]:
                if b["class"] != "dialog_bubble" or not (b.get("text") or "").strip() or b["id"] in done:
                    continue
                if wanted is not None and b["id"] not in wanted:
                    continue
                if a.select == "doubtful" and not doubtful(b, p.get("height", 1600)):
                    continue
                if a.select == "named" and not is_named(b.get("speaker")):
                    continue
                if a.select == "rescue" and (is_named(b.get("speaker")) or not has_named_candidate(d["panels"], k)):
                    continue
                todo.append((d, k, b))
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(todo)} bubble diproses (sudah selesai sebelumnya: {len(done)}); "
          f"perkiraan {len(todo) * a.sec_per_bubble / 60:.0f} menit")
    if not todo:
        return
    if not any(p.get("magi_characters") for d, _, _ in todo[:1] for p in d["panels"]):
        raise SystemExit("Panel belum punya 'magi_characters'. Jalankan link_speakers.py --overwrite "
                         "(versi terbaru) dulu.")

    model = proc = None
    if not a.dry_run:
        print("Memuat model...", a.model)
        model, proc = load_model(a.model, a.load_4bit, a.min_pixels, a.max_pixels)

    with open(res_path, "a", encoding="utf-8") as fout:
        for n, (d, k, b) in enumerate(todo, 1):
            img, cands = build_crop(d["panels"], k, b, root, d["chapter"], a.margin, a.max_width, a.max_cands, a.blank_frac,
                                    erase=not a.keep_text)
            labels = [c["label"] for c in cands]
            note = ("The bubble text is visible: use it only as extra context (e.g. who is being addressed); "
                    "the tail direction and positions have priority." if a.keep_text else
                    "The text inside all speech bubbles has been erased on purpose.")
            prompt = PROMPT.format(cands=", ".join(map(str, labels)) if labels else "none", note=note)
            if a.dry_run:
                img.save(out / "preview" / f"{b['id']}.png")
                if n == 1:
                    print("\n--- PROMPT ---\n" + prompt + "\n--------------")
                print(f"{n}. {b['id']}  kandidat {labels}  Magi memilih det {b.get('speaker_det')} ({b.get('speaker')})")
                continue
            raw = ask(model, proc, img, prompt) if labels else '{"speaker": "offscreen"}'
            r = parse_answer(raw, labels)
            c = next((c for c in cands if c["label"] == r["label"]), None)
            rec = {"bubble_id": b["id"], "chapter": d["chapter"], "panel": d["panels"][k]["panel"],
                   **r, "slice": c["slice"] if c else None, "det": c["det"] if c else None,
                   "name": c["name"] if c else None, "row": c["row"] if c else None,
                   "cluster": c["cluster"] if c else None, "box_cur": c["box_cur"] if c else None,
                   "magi_det": b.get("speaker_det"), "raw": raw}
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n"); fout.flush()
            if n % 20 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}")
    if a.dry_run:
        print(f"\nPreview: {out / 'preview'}  (periksa: teks sudah putih? kotak merah & ekor bubble terlihat?)")


if __name__ == "__main__":
    main()
