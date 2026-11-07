"""
annotate.py — aplikasi anotasi speaker manual (lokal, di browser). Tanpa instalasi tambahan.

  python annotate.py                 # buka http://localhost:8765
  python annotate.py --port 9000

Label tersimpan langsung ke annotations/manual_labels.csv setiap kali disimpan (juga dicatat di
annotations/log.jsonl). Label Claude dibaca dari --claude (boleh lebih dari satu) sebagai saran.

Tombol (saat kursor tidak di kotak teks):
  1-9  pilih nama cepat          A  terima saran Claude      J  terima speaker JSON
  N    Narration                 U  UNK (tak bisa ditentukan) X  bukan dialog (OCR rusak/sfx)
  O/P/K/W tipe ucapan / pikiran / narasi / tulisan (surat, catatan, pesan HP)   (kotak narasi ikut dimuat; filter "Kotak narasi belum dilabel")
  T/S/R keyakinan tinggi/sedang/rendah                        Enter  simpan & lanjut
  ← →  pindah bubble             /  cari nama                Z  perbesar konteks
"""
import argparse, csv, io, json, threading, time, webbrowser
from collections import Counter
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs

import make_cards as MC

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="output_speaker_vf")
ap.add_argument("--panels", default="panels")
ap.add_argument("--names", default="output/pass2/names.json")
ap.add_argument("--claude", nargs="*", default=[
    ".claude/worktrees/code-explanation-c487a3/output_check_claude/ch007_020_visual_koreksi.csv",
    "output_check_claude/ch012_koreksi_claude.csv"])
ap.add_argument("--tebakan", default="colab/tebakan_32b.jsonl", help="tebakan pembicara Qwen 32B (saran isian)")
ap.add_argument("--out", default="annotations")
ap.add_argument("--port", type=int, default=8765)
ap.add_argument("--no-browser", action="store_true")
ap.add_argument("--blind", default="", help="chapter uji buta, mis. ch173,ch061: tanpa saran Claude/JSON/Magi, tanpa isian otomatis")
a = ap.parse_args()
SKIP_CH = {"ch200"}   # chapter spesial QnA, bukan cerita
BLIND = {c.strip() for c in a.blind.split(",") if c.strip()}

OUT = Path(a.out)
OUT.mkdir(exist_ok=True)
LABELS = OUT / "manual_labels.csv"
FIELDS = ["bubble_id", "chapter", "text", "speaker_json", "speaker", "tipe", "keyakinan", "catatan", "waktu"]
lock = threading.Lock()
FONTS = (MC.load_font(26), MC.load_font(20), MC.load_font(18))


def load_manual():
    if not LABELS.exists():
        return {}
    return {r["bubble_id"]: r for r in csv.DictReader(open(LABELS, encoding="utf-8-sig"))}


manual = load_manual()
_mtime = [LABELS.stat().st_mtime if LABELS.exists() else 0]

claude = {}
for f in a.claude:
    p = Path(f)
    if not p.exists():
        print("  (lewati, tidak ada):", f)
        continue
    for r in csv.DictReader(open(p, encoding="utf-8-sig")):
        k = r.get("keyakinan", "").replace("tinghi", "tinggi")
        claude.setdefault(r["bubble_id"], {"usulan": r.get("usulan", ""), "keyakinan": k,
                                           "alasan": r.get("alasan", ""), "nama_benar": r.get("nama_benar", ""),
                                           "tipe": r.get("tipe", "")})
print(f"saran Claude: {len(claude)} bubble | label manual tersimpan: {len(manual)}")

# tebakan Qwen3-VL-32B + LoRA adegan (scene_eval.py --mode infer, Colab) sebagai saran isian
Q32 = {}
if Path(a.tebakan).exists():
    for _l in open(a.tebakan, encoding="utf-8"):
        if _l.strip():
            _r = json.loads(_l)
            if _r.get("pred") and _r["pred"] not in ("UNK", "?"):
                Q32[_r["id"]] = _r["pred"]
print(f"tebakan Qwen 32B: {len(Q32)} bubble")

# pembaca kedua (reocr_second.py): balon yang bacaan keduanya berbeda ditandai "mungkin salah baca".
# "isi" = ada kata di teks sekarang yang tidak muncul di bacaan kedua; "tambahan" = bacaan kedua hanya menambah kata
# atau mengubah urutan (sering efek suara di sekitar balon, kadang kata yang terlewat).
def _ocr2_kind(t1, t2):
    tok = lambda t: Counter(w for w in (x.strip(".,!?~…;:-'\"") for x in t.split()) if w)
    return "tambahan" if not (tok(t1) - tok(t2)) else "isi"


OCR2 = {}
for f in sorted(OUT.glob("baca_kedua_*.csv")):
    for r in csv.DictReader(open(f, encoding="utf-8-sig")):
        if r["beda"] == "1":
            OCR2[r["bubble_id"]] = {"teks": r["teks"], "kedua": r["teks_kedua"], "mirip": float(r["mirip"] or 0),
                                    "jenis": _ocr2_kind(r["teks"], r["teks_kedua"])}
print(f"tanda pembaca kedua: {len(OCR2)} bubble ({sum(v['jenis'] == 'isi' for v in OCR2.values())} beda isi)")


# koreksi teks hasil cek visual (annotations/koreksi_teks.csv, juga dipakai build_final_dataset.py)
KOR = {}
if (OUT / "koreksi_teks.csv").exists():
    KOR = {r["bubble_id"]: r for r in csv.DictReader(open(OUT / "koreksi_teks.csv", encoding="utf-8-sig"))}
print(f"koreksi teks: {sum(r['status'] in ('koreksi', 'ragu') for r in KOR.values())} | bukan cerita: "
      f"{sum(r['status'] in ('kredit', 'duplikat') for r in KOR.values())}")


def teks(b):
    k = KOR.get(b["id"])
    if k and k["status"] in ("koreksi", "ragu") and k["teks_baru"].strip():
        return k["teks_baru"]
    return b.get("text", "")


# terjemahan mesin Indonesia; hanya bantuan baca. Urutan prioritas: Gemma 3 27B (translate_vllm.py di Colab; paling akurat
# di uji ch079+ch090), lalu Qwen3 14B (translate_bubbles.py), lalu 8B. Tampil maksimal 2 baris: terbaik + pembanding.
TR = []
for _f in ("terjemahan_gemma.jsonl", "terjemahan_v3_hasil.jsonl", "terjemahan.jsonl", "terjemahan_8b.jsonl"):
    _d = {}
    if (OUT / _f).exists():
        for _l in open(OUT / _f, encoding="utf-8"):
            if _l.strip():
                _r = json.loads(_l)
                _d[_r["id"]] = _r
    TR.append(_d)
print("terjemahan: " + " | ".join(f"{f}: {len(d)}" for f, d in zip(("Gemma", "14B-v3", "14B", "8B"), TR)))


# hasil cek terjemahan oleh Claude (annotations/cek_terjemahan.csv): model mana yang salah + catatan untuk tebak pembicara
CEK = {}
for _f in sorted(OUT.glob("cek_terjemahan*.csv")):   # cek_terjemahan.csv (s/d ch100) + cek_terjemahan_101-200.csv, dst.
    if "backup" in _f.name:
        continue
    CEK.update({r["bubble_id"]: {"salah": r["salah"], "jenis": r["jenis"], "catatan": r["catatan"]}
                for r in csv.DictReader(open(_f, encoding="utf-8-sig"))})
print(f"cek terjemahan: {len(CEK)} balon ditandai")

# saran Gemini yang beda dari label, sudah dicek Claude dengan gambar (annotations/cek_gemini_verdict.csv):
# verdict gemini/lain = label perlu diganti ke kolom "benar"; ragu = cek sendiri. verdict "label" tidak ditampilkan.
SPK = {}
if (OUT / "cek_gemini_verdict.csv").exists():
    SPK = {r["bubble_id"]: {"verdict": r["verdict"], "benar": r["benar"], "gemini": r["gemini"], "alasan": r["alasan"]}
           for r in csv.DictReader(open(OUT / "cek_gemini_verdict.csv", encoding="utf-8-sig")) if r["verdict"] != "label"}
print(f"cek pembicara Gemini: {len(SPK)} balon ditandai")


def tr(b):
    src = " ".join(teks(b).split())
    out = [{"t": d[b["id"]]["tr"], "m": d[b["id"]].get("m", "")} for d in TR
           if b["id"] in d and d[b["id"]].get("src") == src]   # teks dikoreksi sejak diterjemahkan -> abaikan
    return out[:2] or None


def kor_info(b):
    k = KOR.get(b["id"])
    if not k or k["status"] == "ok":
        return None
    return {"status": k["status"], "lama": k["teks_lama"], "catatan": k["catatan"]}


def ocr2(b):
    if b["id"] in KOR:          # sudah dicek visual
        return None
    x = OCR2.get(b["id"])
    return x if x and x["teks"] == b.get("text") else None   # teks sudah diubah sejak dibaca ulang -> tanda basi


nm = json.loads(Path(a.names).read_text(encoding="utf-8")) if Path(a.names).exists() else {}
NAMES = sorted({v for v in nm.get("cluster_names", {}).values() if v})
# tokoh dari tabel karakter (characters/roster.json, potret wiki) yang belum punya cluster ikut bisa dipilih
ROSTER = json.loads(Path("characters/roster.json").read_text(encoding="utf-8")) if Path("characters/roster.json").exists() else []
WIKI = {r["nama"]: r["gambar"] for r in ROSTER if Path(r["gambar"]).exists()}
NAMES = sorted(set(NAMES) | set(WIKI))

import speaker_hints as SH

_L = "g kk n d tt r m b pp s ss _ j jj ch k t p h".split()
_V = "a ae ya yae eo e yeo ye o wa wae oe yo u wo we wi yu eu ui i".split()
_T = ["", "k", "k", "k", "n", "n", "n", "t", "l", "k", "m", "l", "l", "l", "p", "l", "m", "p", "p", "t", "t",
      "ng", "t", "t", "k", "t", "p", "t"]
SURNAME = {"김": "Kim", "이": "Lee", "박": "Park", "정": "Jung", "최": "Choi", "조": "Jo", "강": "Kang", "지": "Ji",
           "설": "Seol", "임": "Lim", "오": "Oh", "하": "Ha", "성": "Sung", "양": "Yang", "홍": "Hong",
           "안": "An", "권": "Kwon", "한": "Han", "마": "Ma", "신": "Shin", "송": "Song", "우": "Woo", "원": "Won",
           "배": "Bae", "손": "Son", "장": "Jang", "윤": "Yoon", "서": "Seo", "황": "Hwang", "유": "Yoo", "문": "Moon",
           "백": "Baek", "허": "Heo"}


def _rr(s):
    out = ""
    for ch in s:
        c = ord(ch) - 0xAC00
        if 0 <= c < 11172:
            out += _L[c // 588].replace("_", "") + _V[(c % 588) // 28] + _T[c % 28]
        else:
            out += ch
    return out


def roman(name):
    """양진수 -> 'Yang Jinsu'; nama non-Korea dikembalikan apa adanya."""
    name = str(name or "")
    if not name or not any(0xAC00 <= ord(c) <= 0xD7A3 for c in name):
        return name
    if len(name) >= 2 and name[0] in SURNAME:
        return SURNAME[name[0]] + " " + _rr(name[1:]).capitalize()
    return _rr(name).capitalize()


# foto referensi: baris wajah terbaik dari cluster bernama / anon, dari chapter berbeda-beda
P1, P2 = Path("output/pass1"), Path("output/pass2")
REF_INDEX = json.loads((P1 / "index.json").read_text(encoding="utf-8"))["rows"] if (P1 / "index.json").exists() else []
REFS = {}
if REF_INDEX and (P2 / "clusters.json").exists():
    _cl = json.loads((P2 / "clusters.json").read_text(encoding="utf-8"))["clusters"]
    _by = {}
    for c in _cl:
        n = nm.get("cluster_names", {}).get(str(c["id"]))
        if n:
            _by.setdefault(n, []).append(c)
    if (P2 / "anon_registry.csv").exists():
        ids = {c["id"]: c for c in _cl}
        for r in csv.DictReader(open(P2 / "anon_registry.csv", encoding="utf-8-sig")):
            if int(r["cluster"]) in ids:
                _by.setdefault(r["id"], []).append(ids[int(r["cluster"])])
    for n, cls in _by.items():
        pairs = sorted(((s, r) for c in sorted(cls, key=lambda c: -len(c["rows"])) for s, r in zip(c["sims"], c["rows"])),
                       reverse=True)
        rows, seen = [], set()
        for s, r in pairs:
            x = REF_INDEX[r]
            bw, bh = x["char_box"][2] - x["char_box"][0], x["char_box"][3] - x["char_box"][1]
            if x["chapter"] in seen or bw < 60 or bh < 60:
                continue
            rows.append(r)
            seen.add(x["chapter"])
            if len(rows) == 4:
                break
        REFS[n] = rows
for n, p in WIKI.items():                     # potret wiki sebagai referensi terakhir (tokoh baru: satu-satunya)
    REFS.setdefault(n, []).append(p)
ANON = sorted(n for n in REFS if n.startswith("anon_"))
print(f"referensi gambar: {sum(1 for n in REFS if not n.startswith('anon_'))} tokoh bernama, {len(ANON)} anon")
_ref_cache = {}


def ref_jpg(name, k):
    key = (name, k)
    if key not in _ref_cache:
        from PIL import Image
        r = REFS[name][k]
        if isinstance(r, str):                               # potret wiki
            c = Image.open(r).convert("RGB")
        else:
            x = REF_INDEX[r]
            im = Image.open(Path(a.panels) / x["chapter"] / x["panel"]).convert("RGB")
            x1, y1, x2, y2 = [int(v) for v in x["char_box"]]
            c = im.crop((max(0, x1), max(0, y1), min(im.width, x2), min(im.height, y2)))
        if c.height > c.width * 1.6:                         # badan panjang: ambil bagian atas (kepala + baju)
            c = c.crop((0, 0, c.width, int(c.width * 1.6)))
        s = 220 / c.height
        c = c.resize((max(1, int(c.width * s)), 220))
        buf = io.BytesIO()
        c.save(buf, "JPEG", quality=85)
        _ref_cache[key] = buf.getvalue()
    return _ref_cache[key]

chapters = {}          # chNNN -> {"panels":..., "items": [(k, bubble)]}


def chapter(ch):
    if ch not in chapters:
        d = json.loads((Path(a.dir) / f"{ch}.json").read_text(encoding="utf-8"))
        items = [(k, b) for k, p in enumerate(d["panels"]) for b in p["bubbles"]
                 if b["class"] in ("dialog_bubble", "narration_box") and (b.get("text") or "").strip()
                 and not b.get("clean_status")]   # digabung/duplikat/dibuang oleh apply_pembersihan.py
        chapters[ch] = {"panels": d["panels"], "items": items, "by_id": {b["id"]: (k, b) for k, b in items}}
    return chapters[ch]


def chapter_list():
    out = []
    for f in sorted(Path(a.dir).glob("ch*.json")):
        ch = f.stem
        if ch in SKIP_CH:
            continue
        c = chapter(ch)
        ids = [b["id"] for _, b in c["items"] if b["class"] == "dialog_bubble"]
        nar = [b["id"] for _, b in c["items"] if b["class"] == "narration_box"]
        out.append({"ch": ch, "n": len(ids), "manual": sum(i in manual for i in ids),
                    "nn": len(nar), "nmanual": sum(i in manual for i in nar),
                    "ocr2": sum(1 for _, b in c["items"] if ocr2(b)),
                    "claude": sum(i in claude for i in ids)})
    return out


def bubbles(ch):
    c = chapter(ch)
    out = []
    for k, b in c["items"]:
        near = []
        # petunjuk dari teks (aturan tata bahasa, bukan tebakan model) + posisi untuk panel pembaca chapter
        pos = {"hints": SH.hints(teks(b), NAMES), "k": k, "box": b["box"], "tr": tr(b), "cek": CEK.get(b["id"]), "spk": SPK.get(b["id"])}
        if ch in BLIND:   # uji buta: sembunyikan semua tebakan mesin
            out.append({"id": b["id"], "text": teks(b), "json": None, "src": None, "claude": None,
                        "manual": manual.get(b["id"]), "near": [], "blind": True, "ocr2": ocr2(b), "kor": kor_info(b),
                        "kind": "narasi" if b["class"] == "narration_box" else "dialog", **pos})
            continue
        for j in (k - 1, k, k + 1):
            if 0 <= j < len(c["panels"]):
                for m in c["panels"][j].get("magi_characters", []):
                    n = str(m.get("name"))
                    if MC.is_named(n) and n not in near:
                        near.append(n)
        out.append({"id": b["id"], "text": teks(b), "json": b.get("speaker"), "kor": kor_info(b),
                    "src": b.get("speaker_source"), "claude": claude.get(b["id"]), "q32": Q32.get(b["id"]),
                    "manual": manual.get(b["id"]), "near": near, "ocr2": ocr2(b),
                    "kind": "narasi" if b["class"] == "narration_box" else "dialog", **pos})
    return out


_panel_cache = {}


def panel_jpg(ch, k, width=460):
    """potongan panel ke-k (untuk panel pembaca chapter), diperkecil ke lebar `width`."""
    key = (ch, k)
    if key not in _panel_cache:
        from PIL import Image
        p = chapter(ch)["panels"][k]
        im = Image.open(Path(a.panels) / ch / p["panel"]).convert("RGB")
        im = im.resize((width, max(1, int(im.height * width / im.width))))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=82)
        if len(_panel_cache) > 400:
            _panel_cache.clear()
        _panel_cache[key] = buf.getvalue()
    return _panel_cache[key]


def card_png(bid, margin):
    ch = bid[:5]
    c = chapter(ch)
    k, b = c["by_id"][bid]
    if ch in BLIND:   # tanpa nama tebakan di kotak tokoh dan tanpa speaker JSON
        b = {**b, "speaker": None, "speaker_box": None, "speaker_source": None}
        card = MC.build_card(c["panels"], k, b, Path(a.panels), ch, margin, 690, FONTS, label=lambda n: "")
    else:
        card = MC.build_card(c["panels"], k, b, Path(a.panels), ch, margin, 690, FONTS, label=roman)
    card = card.crop((0, 92, card.width, card.height))
    buf = io.BytesIO()
    card.save(buf, "JPEG", quality=88)
    return buf.getvalue()


def save_label(d):
    return save_labels([d])[0]


def save_labels(ds, only_empty=False):
    # only_empty: lewati bubble yang sudah berlabel (untuk isian otomatis, jangan menimpa label pengguna)
    rows = []
    for d in ds:
        bid = d["bubble_id"]
        ch = bid[:5]
        k, b = chapter(ch)["by_id"][bid]
        rows.append({"bubble_id": bid, "chapter": ch, "text": teks(b), "speaker_json": b.get("speaker") or "",
                     "speaker": d.get("speaker", "").strip(), "tipe": d.get("tipe", ""), "keyakinan": d.get("keyakinan", ""),
                     "catatan": d.get("catatan", "").strip(), "waktu": time.strftime("%Y-%m-%d %H:%M:%S")})
    with lock:
        # file diubah proses lain sejak terakhir dibaca/ditulis? gabungkan dulu supaya tidak ada label yang hilang
        if LABELS.exists() and LABELS.stat().st_mtime != _mtime[0]:
            for k, v in load_manual().items():
                if k not in manual or v.get("waktu", "") > manual[k].get("waktu", ""):
                    manual[k] = v
        if only_empty:
            rows = [r for r in rows if r["bubble_id"] not in manual]
        for row in rows:
            if row["speaker"]:
                manual[row["bubble_id"]] = row
            else:
                manual.pop(row["bubble_id"], None)
        tmp = LABELS.with_suffix(".tmp")
        with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for r in sorted(manual.values(), key=lambda r: r["bubble_id"]):
                w.writerow({k: r.get(k, "") for k in FIELDS})
        tmp.replace(LABELS)
        _mtime[0] = LABELS.stat().st_mtime
        with open(OUT / "log.jsonl", "a", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


class H(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, body, ctype="application/json", code=200):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path == "/":
                return self.send(PAGE, "text/html; charset=utf-8")
            if u.path == "/api/chapters":
                allnames = NAMES + ANON
                return self.send({"chapters": chapter_list(), "names": NAMES, "anon": ANON,
                                  "roman": {n: roman(n) for n in allnames},
                                  "refs": {n: len(REFS.get(n, [])) for n in allnames},
                                  "mono": [n for n, _ in Counter(r["speaker"] for r in manual.values()
                                                                 if r.get("tipe") == "pikiran").most_common(5)],
                                  "top": [n for n, _ in Counter(r["speaker"] for r in manual.values()
                                                                if r["speaker"] in allnames).most_common(9)]})
            if u.path.startswith("/api/ref/"):
                from urllib.parse import unquote
                n = unquote(u.path.rsplit("/", 1)[1])
                k = int(q.get("k", ["0"])[0])
                if n not in REFS or not 0 <= k < len(REFS[n]):
                    return self.send({"error": "tidak ada referensi"}, code=404)
                return self.send(ref_jpg(n, k), "image/jpeg")
            if u.path.startswith("/api/chapter/"):
                return self.send(bubbles(u.path.rsplit("/", 1)[1]))
            if u.path.startswith("/api/panels/"):          # ukuran asli tiap potongan panel (untuk kotak sorotan)
                ch = u.path.rsplit("/", 1)[1]
                return self.send([{"w": p.get("width", 690), "h": p.get("height", 1600)} for p in chapter(ch)["panels"]])
            if u.path.startswith("/api/panel/"):
                _, _, _, ch, k = u.path.split("/")
                return self.send(panel_jpg(ch, int(k)), "image/jpeg")
            if u.path.startswith("/api/card/"):
                m = int(q.get("m", ["330"])[0])
                return self.send(card_png(u.path.rsplit("/", 1)[1], max(100, min(m, 2000))), "image/jpeg")
        except (KeyError, IndexError, ValueError, FileNotFoundError):
            return self.send({"error": "tidak ditemukan"}, code=404)
        self.send({"error": "tidak ditemukan"}, code=404)

    def do_POST(self):
        if self.path not in ("/api/label", "/api/labels"):
            return self.send({"error": "tidak ditemukan"}, code=404)
        n = int(self.headers.get("Content-Length", 0))
        try:
            d = json.loads(self.rfile.read(n).decode("utf-8"))
            if self.path == "/api/labels":     # {"labels": [...], "only_empty": bool}
                return self.send(save_labels(d["labels"], d.get("only_empty", False)))
            return self.send(save_label(d))
        except (KeyError, ValueError) as e:
            return self.send({"error": str(e)}, code=400)


PAGE = r"""<!doctype html><html lang="id"><head><meta charset="utf-8"><title>Anotasi Speaker</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#f4f4f6;--card:#fff;--fg:#1b1b22;--mut:#6b6b78;--line:#d9d9e0;--acc:#2456d6;--ok:#138a3e;--warn:#b26a00;--bad:#c22}
@media (prefers-color-scheme:dark){:root{--bg:#16161b;--card:#202028;--fg:#e9e9ef;--mut:#9a9aa8;--line:#34343f;--acc:#6f95ff;--ok:#3ec06b;--warn:#e0a040;--bad:#ff6b6b}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 "Malgun Gothic","Noto Sans KR",system-ui,sans-serif}
header{display:flex;gap:10px;align-items:center;padding:8px 14px;background:var(--card);border-bottom:1px solid var(--line);position:sticky;top:0;z-index:5;flex-wrap:wrap}
header b{font-size:15px}select,input,button{font:inherit;color:var(--fg);background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:5px 8px}
button{cursor:pointer}button:hover{border-color:var(--acc)}.prog{color:var(--mut)}
main{display:grid;grid-template-columns:minmax(0,1fr) 420px;gap:14px;padding:14px;max-width:1400px;margin:auto}
@media (max-width:900px){main{grid-template-columns:1fr}}
.imgbox{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px;text-align:center}
.imgbox img{max-width:100%;max-height:82vh;object-fit:contain}
.side{display:flex;flex-direction:column;gap:10px}.box{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.text{font-size:19px;font-weight:600;margin:2px 0 6px}.kv{color:var(--mut);font-size:13px}.kv span{color:var(--fg)}
.tag{display:inline-block;font-size:11px;padding:1px 6px;border-radius:10px;border:1px solid var(--line);margin-left:4px}
.t-tinggi{color:var(--ok);border-color:var(--ok)}.t-sedang{color:var(--warn);border-color:var(--warn)}.t-rendah{color:var(--bad);border-color:var(--bad)}
.names{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}.names button{padding:4px 8px}.names button.sel{background:var(--acc);color:#fff;border-color:var(--acc)}
.names kbd{font-size:10px;color:var(--mut);margin-right:3px}.names button.sel kbd{color:#dde}
.row{display:flex;gap:6px;align-items:center;margin-top:8px;flex-wrap:wrap}.row input{flex:1;min-width:120px}
.conf button.sel{background:var(--fg);color:var(--bg)}
.save{background:var(--acc);color:#fff;border-color:var(--acc);font-weight:600;padding:7px 14px}
.ctx div{padding:3px 4px;border-radius:4px;cursor:pointer;font-size:13px;display:flex;gap:6px}.ctx div:hover{background:var(--bg)}
.ctx .cur{background:var(--bg);outline:1px solid var(--acc)}.ctx .sp{min-width:70px;color:var(--mut);white-space:nowrap}.ctx .done .sp{color:var(--ok)}
.help{font-size:12px;color:var(--mut)}.status{font-size:12px;color:var(--ok);min-height:16px}
.names button{display:flex;align-items:center;gap:6px;text-align:left}.names img{height:46px;width:38px;object-fit:cover;object-position:top;border-radius:4px;background:var(--line)}
.names small,.ko{color:var(--mut);font-size:11px}.names button.sel small{color:#dde}
.pick{display:flex;gap:6px;align-items:flex-end;margin-top:8px;min-height:20px;flex-wrap:wrap}.pick img{height:110px;border-radius:4px;border:1px solid var(--line)}
.pick .nm{font-weight:600;width:100%}
.gal{display:grid;grid-template-columns:repeat(auto-fill,minmax(88px,1fr));gap:6px;margin-top:8px;max-height:360px;overflow:auto}
.gal div{border:1px solid var(--line);border-radius:6px;padding:3px;cursor:pointer;text-align:center;font-size:11px;line-height:1.25}
.gal div:hover{border-color:var(--acc)}.gal div.sel{border-color:var(--acc);outline:2px solid var(--acc)}
.gal img{width:100%;height:92px;object-fit:cover;object-position:top;border-radius:4px;background:var(--line)}
summary{cursor:pointer;font-weight:600}
input.prefill{border:1px dashed var(--warn)}
.kind{display:inline-block;font-size:11px;font-weight:700;padding:1px 7px;border-radius:10px;background:var(--warn);color:#fff;margin-left:6px}
.ctx .nar span:last-child{font-style:italic;color:var(--mut)}
.ocr2{border-left:3px solid var(--warn);padding:3px 8px;margin:2px 0 6px;font-size:13px;color:var(--mut)}.ocr2 b{color:var(--warn)}.ocr2 .t2{color:var(--fg);font-size:16px}
.ocr2.tambahan{border-left-color:var(--line)}.ocr2.tambahan b{color:var(--mut)}.ctx .o2 span:last-child{text-decoration:underline wavy var(--warn)}
.tr{font-size:15px;margin:2px 0 6px;padding-left:8px;border-left:3px solid var(--acc)}.tr div::before{content:attr(data-m);font-size:10px;font-weight:700;color:#fff;background:var(--mut);border-radius:3px;padding:0 4px;margin-right:6px;vertical-align:1px}
.tr div[data-m^="Gemma"]::before,.mt.g{background:var(--acc)}
.mt{font-size:10px;font-weight:700;color:#fff;background:var(--mut);border-radius:3px;padding:0 4px;margin-right:5px;font-style:normal}
.tr div+div{font-size:13px;color:var(--mut)}
.ctx .trc{display:block;color:var(--mut);font-size:12px}
.cek{font-size:13px;margin:0 0 6px;padding:3px 8px;border-left:3px solid var(--warn);color:var(--fg)}.cek b{color:var(--warn)}
.nt .ck{display:block;color:var(--warn);font-size:12px;font-style:normal}
.hints{display:flex;flex-wrap:wrap;gap:4px;margin:0 0 6px}.hints span{font-size:12px;padding:1px 7px;border-radius:10px;border:1px solid var(--line);color:var(--mut);cursor:help}
.hints .h-panggil{border-color:var(--bad);color:var(--bad);font-weight:600}.hints .h-sapa{border-color:var(--acc);color:var(--acc);font-weight:600}
.hints .h-sebut{border-color:var(--warn);color:var(--warn)}.hints .h-sopan{border-color:var(--ok);color:var(--ok)}
/* mode baca (B): pembaca + terjemahan di kiri, kolom label diam di kanan (scroll sendiri-sendiri); kartu disembunyikan */
main.wr{grid-template-columns:minmax(0,1fr) 440px;max-width:1800px}
main.wr .imgbox{display:none}main.wr .reader{grid-column:1;grid-row:1}
main.wr .side{grid-column:2;grid-row:1;position:sticky;top:60px;max-height:calc(100vh - 74px);overflow-y:auto}
.galcol{display:none}main.wr.g3{grid-template-columns:minmax(0,1fr) 440px 420px}
main.wr.g3 .galcol{display:block;grid-column:3;grid-row:1;position:sticky;top:60px;max-height:calc(100vh - 74px);overflow-y:auto}
main.wr.g3 .galcol .gal{max-height:none;grid-template-columns:repeat(auto-fill,minmax(76px,1fr))}main.wr.g3 .galcol .gal img{height:80px}
@media (max-width:900px){main.wr{grid-template-columns:1fr}main.wr .reader,main.wr .side{grid-column:1;grid-row:auto;position:static;max-height:none}main.wr .reader{max-height:70vh}}
.reader{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:6px;overflow-y:auto;max-height:calc(100vh - 74px);position:sticky;top:60px}
.reader .hd{font-size:12px;color:var(--mut);padding:2px 4px 6px;position:sticky;top:-6px;background:var(--card);z-index:2}
.pw{display:flex;gap:10px;border-bottom:2px solid var(--line)}
.pimg{position:relative;line-height:0;flex:0 0 auto;width:min(460px,58%)}.pw img{width:100%;display:block;background:var(--line);min-height:40px}
.pnote{flex:1;min-width:0;max-width:560px;font-size:14px;line-height:1.35;position:relative}
.nt{position:absolute;left:0;right:4px;padding:3px 7px;border-radius:4px;border-left:3px solid var(--line);cursor:pointer;background:var(--card)}.nt:hover{background:var(--bg)}
.nt b{font-size:11px;color:var(--mut);margin-right:6px}.nt small{display:block;color:var(--mut);font-size:12px}.nt.nar{font-style:italic}
.nt.done{border-left-color:var(--ok)}.nt.done b{color:var(--ok)}.nt.cur{background:var(--bg);border-left-color:var(--bad);outline:1px solid var(--bad)}
.pw .bx{position:absolute;border:2px solid rgba(36,86,214,.55);border-radius:3px;cursor:pointer;line-height:1.2}
.pw .bx.cur{border:3px solid var(--bad);box-shadow:0 0 0 3px rgba(204,34,34,.25)}.pw .bx.done{border-color:rgba(19,138,62,.7)}
.pw .bx span{position:absolute;left:-2px;top:-17px;font-size:11px;background:var(--acc);color:#fff;padding:0 4px;border-radius:3px;white-space:nowrap}
.pw .bx.done span{background:var(--ok)}.pw .bx.cur span{background:var(--bad)}
</style></head><body>
<header><b>Anotasi Speaker</b>
<select id="ch"></select>
<select id="flt"><option value="all">Semua bubble</option><option value="todo">Belum dilabel manual</option>
<option value="nartodo">Kotak narasi belum dilabel</option><option value="nar">Hanya kotak narasi</option><option value="weak">Claude rendah / Unknown / kosong</option><option value="diff">Claude ≠ JSON</option><option value="ocr2">Teks mungkin salah baca (pembaca kedua)</option><option value="spk">⚠ Pembicara mungkin salah (cek Gemini)</option></select>
<button id="prev">← Sebelumnya</button><span class="prog" id="pos"></span><button id="next">Berikutnya →</button>
<span class="prog" id="chprog"></span><button id="rdbtn" title="B">B baca chapter</button></header>
<main id="main"><div class="imgbox"><img id="img" alt="kartu bubble"></div>
<div class="side">
 <div class="box"><div class="kv" id="bid"></div><div class="text" id="txt"></div><div class="tr" id="tr" hidden></div><div class="cek" id="cek" hidden></div><div class="cek" id="spk" hidden></div><div class="hints" id="hints"></div><div class="ocr2" id="ocr2" hidden></div><div class="kv" id="kor" hidden></div>
  <div class="kv">JSON: <span id="js"></span> <span class="tag" id="src"></span></div>
  <div class="kv">Claude: <span id="cl"></span> <span class="tag" id="clk"></span></div>
  <div class="kv">Qwen 32B: <span id="q32"></span></div>
  <div class="kv" id="cla" style="margin-top:3px"></div>
  <div class="kv" id="man" style="margin-top:3px"></div></div>
 <div class="box"><div class="kv">Pembicara</div>
  <div class="names" id="quick"></div>
  <div class="row"><input id="sp" list="dl" placeholder="nama (latin/Korea) / Narration / UNK / Unknown (ciri)"><datalist id="dl"></datalist></div>
  <div class="kv" id="prehint" style="color:var(--warn);margin-top:3px"></div>
  <div class="pick" id="pickref"></div>
  <div class="row conf" id="tipe"><span class="kv">Tipe</span><button data-t="ucapan">O ucapan</button><button data-t="pikiran">P pikiran</button><button data-t="narasi">K narasi</button><button data-t="tulisan">W tulisan</button></div>
  <div class="row conf" id="conf"><span class="kv">Keyakinan</span><button data-c="tinggi">T tinggi</button><button data-c="sedang">S sedang</button><button data-c="rendah">R rendah</button></div>
  <div class="row"><input id="note" placeholder="catatan (opsional)"></div>
  <div class="row"><button class="save" id="save">Simpan &amp; lanjut (Enter)</button><button id="clear">Hapus label</button><button id="zoom">Z perbesar</button></div>
  <div class="status" id="status"></div></div>
 <div class="box"><details id="galbox" open><summary>Galeri karakter (klik untuk memilih)</summary><input id="galq" placeholder="cari nama (latin / Korea)…" style="width:100%;margin-top:6px"><div class="gal" id="gal"></div></details></div>
 <div class="box ctx" id="ctx"></div>
 <div class="box help">1-9 nama cepat · A terima Claude · J terima JSON · N Narration · O/P/K/W tipe ucapan/pikiran/narasi/tulisan · U UNK · X bukan dialog · T/S/R keyakinan · Enter simpan · ←→ pindah · / cari · Z perbesar · B baca chapter (klik kotak balon di sana untuk pindah)</div>
</div><div class="galcol" id="galcol"></div><div class="reader" id="reader" hidden><div class="hd" id="rdhd"></div><div id="rdpan"></div></div></main>
<script>
let CH=[],NAMES=[],ANON=[],RO={},REFN={},MONO=[],TOP=[],B=[],view=[],i=0,conf='',tipe='',zoom=false;
const $=id=>document.getElementById(id);
const named=n=>n&&!/^(UNK|Unknown|None|Narration|Bukan dialog|\()/.test(String(n));
const ro=n=>RO[n]||n;
const disp=n=>RO[n]&&RO[n]!==n?`${esc(RO[n])} <span class="ko">${esc(n)}</span>`:esc(n??'—');
const thumb=(n,k=0)=>REFN[n]>k?`<img src="/api/ref/${encodeURIComponent(n)}?k=${k}" alt="" loading="lazy">`:'';
async function init(){const r=await (await fetch('/api/chapters')).json();CH=r.chapters;NAMES=r.names;ANON=r.anon;RO=r.roman;REFN=r.refs;MONO=r.mono||[];TOP=r.top||[];
 $('dl').innerHTML=[...NAMES,...ANON].map(n=>`<option value="${esc(n)}">${esc(ro(n))}</option>`).join('')+['Narration','UNK','Bukan dialog'].map(n=>`<option value="${n}">`).join('');
 const all=[...NAMES.slice().sort((x,y)=>ro(x).localeCompare(ro(y))),...ANON];
 $('gal').innerHTML=all.map(n=>`<div data-n="${esc(n)}" title="${esc(n)}">${thumb(n)}${esc(ro(n))}${RO[n]!==n?`<br><span class="ko">${esc(n)}</span>`:''}</div>`).join('');
 [...$('gal').children].forEach(x=>x.onclick=()=>pick(x.dataset.n));
 $('galq').oninput=()=>{const q=$('galq').value.trim().toLowerCase();
  [...$('gal').children].forEach(x=>x.hidden=!!q&&!(x.dataset.n+' '+ro(x.dataset.n)).toLowerCase().includes(q))};
 const last=new URLSearchParams(location.search).get('ch')||localGet('ch');
 $('ch').innerHTML=CH.map(c=>`<option value="${c.ch}">${optText(c)}</option>`).join('');
 if(last&&CH.some(c=>c.ch===last))$('ch').value=last;await loadCh();}
function optText(c){return `${c.ch} — dialog ${c.manual}/${c.n} · narasi ${c.nmanual}/${c.nn}`+(c.ocr2?` · ⚠${c.ocr2}`:'')}
function localGet(k){try{return localStorage.getItem('ann_'+k)}catch(e){return null}}
function localSet(k,v){try{localStorage.setItem('ann_'+k,v)}catch(e){}}
async function loadCh(){localSet('ch',$('ch').value);B=await (await fetch('/api/chapter/'+$('ch').value)).json();
 PAN=await (await fetch('/api/panels/'+$('ch').value)).json();buildReader();applyFilter(0);}
// panel pembaca chapter: semua potongan panel berurutan, kotak tiap balon (merah = yang sedang dilabeli)
let PAN=[],RD=localGet('reader2')!=='0';   // mode baca menyala kecuali pernah dimatikan (tombol B) di browser ini
function bxLabel(b){const s=b.manual?b.manual.speaker:'';return s?esc(ro(s)):''}
// di samping tiap potongan: terjemahan balon-balonnya (14B, lalu 8B kecil); tanpa terjemahan -> teks Korea
const mtag=x=>`<i class="mt${/^Gemma/.test(x.m)?' g':''}">${esc(x.m||'?')}</i>`;   // label model kecil
function noteHtml(b,j){const t=b.tr?b.tr.map((x,n)=>n?`<small>${mtag(x)}${esc(x.t)}</small>`:mtag(x)+esc(x.t)).join(''):`<span class="ko">${esc(b.text)}</span>`;
 const ck=b.cek?`<span class="ck">⚠ ${b.cek.salah?esc(b.cek.salah)+' keliru: ':''}${esc(b.cek.catatan)}</span>`:'';
 return `<div class="nt${b.manual?' done':''}${b.kind==='narasi'?' nar':''}" id="nt${j}" data-j="${j}"><b>${bxLabel(b)||'?'}</b>${t}${ck}</div>`}
let RCUR=-1;
function buildReader(){const ch=$('ch').value;let h='';RCUR=-1;
 PAN.forEach((p,k)=>{let im='',nt='';
  B.forEach((b,j)=>{if(b.k!==k)return;const [x1,y1,x2,y2]=b.box;nt+=noteHtml(b,j);
   im+=`<div class="bx${b.manual?' done':''}" id="bx${j}" data-j="${j}" title="${esc(b.text)}" style="left:${x1/p.w*100}%;top:${y1/p.h*100}%;width:${(x2-x1)/p.w*100}%;height:${(y2-y1)/p.h*100}%"><span>${bxLabel(b)}</span></div>`});
  h+=`<div class="pw" id="pw${k}"><div class="pimg"><img loading="lazy" src="/api/panel/${ch}/${k}" alt="" style="aspect-ratio:${p.w}/${p.h}">${im}</div><div class="pnote">${nt}</div></div>`});
 $('rdpan').innerHTML=h;$('rdpan').querySelectorAll('.bx,.nt').forEach(x=>x.onclick=()=>{const j=+x.dataset.j;$('flt').value='all';applyFilter(1);i=j;show()});
 setReader(RD)}
// tiap terjemahan sejajar dengan balonnya; kalau bertumpuk, digeser ke bawah balon sebelumnya
function layoutNotes(){if(!RD)return;PAN.forEach((p,k)=>{const w=$('pw'+k);if(!w)return;const H=w.querySelector('.pimg').offsetHeight;let last=0;
 w.querySelectorAll('.nt').forEach(n=>{const b=B[+n.dataset.j],t=Math.max(b.box[1]/p.h*H,last);n.style.top=t+'px';last=t+n.offsetHeight+4});
 w.querySelector('.pnote').style.minHeight=last+'px'})}
// layar lebar + mode baca: galeri karakter di kolom sendiri (tanpa scroll ke bawah tombol), selain itu kembali ke kolom label
function placeGal(){const g3=RD&&innerWidth>=1500,box=$('galbox').parentElement,side=document.querySelector('.side');
 $('main').classList.toggle('g3',g3);
 if(g3&&box.parentElement!==$('galcol')){$('galcol').appendChild(box);$('galbox').open=true}
 else if(!g3&&box.parentElement!==side)side.insertBefore(box,$('ctx'))}
addEventListener('resize',()=>{clearTimeout(layoutNotes.t);layoutNotes.t=setTimeout(()=>{placeGal();layoutNotes()},150)});
function toggleReader(){localSet('reader2',RD?'0':'1');setReader(!RD)}
function setReader(on){RD=on;$('reader').hidden=!on;$('main').classList.toggle('wr',on);$('rdbtn').classList.toggle('sel',on);placeGal();if(on){layoutNotes();updReader()}}
function rdMark(j){const b=B[j];if(!b)return;const x=$('bx'+j),n=$('nt'+j);
 if(x){x.classList.toggle('done',!!b.manual);x.querySelector('span').innerHTML=bxLabel(b)}
 if(n){n.classList.toggle('done',!!b.manual);n.querySelector('b').innerHTML=bxLabel(b)||'?'}}
function updReader(){if(!RD)return;const k=view[i];$('rdpan').querySelectorAll('.cur').forEach(x=>x.classList.remove('cur'));
 if(RCUR>=0)rdMark(RCUR);RCUR=k;   // balon sebelumnya mungkin baru disimpan
 const b=B[k];if(!b)return;rdMark(k);const x=$('bx'+k);if(x){x.classList.add('cur');$('nt'+k).classList.add('cur');
  const r=$('reader'),top=x.getBoundingClientRect().top-r.getBoundingClientRect().top+r.scrollTop;r.scrollTo({top:Math.max(0,top-r.clientHeight*0.35),behavior:'smooth'})}
 $('rdhd').textContent=`${$('ch').value} · potongan ${b.k+1}/${PAN.length} · kotak merah = balon ini, hijau = sudah berlabel`}
function hintsHtml(b){return (b.hints||[]).map(h=>`<span class="h-${h.k}" title="${esc(h.d)}">${esc(h.t)}</span>`).join('')}
function applyFilter(start){const f=$('flt').value;view=B.map((b,k)=>k).filter(k=>{const b=B[k],c=b.claude;
 if(f==='todo')return !b.manual;if(f==='nar')return b.kind==='narasi';if(f==='nartodo')return b.kind==='narasi'&&!b.manual;if(f==='weak')return !c||c.keyakinan==='rendah'||!c.usulan||/^Unknown|^UNK/.test(c.usulan);
 if(f==='diff')return c&&c.usulan!==(b.json||'');if(f==='ocr2')return !!b.ocr2;if(f==='spk')return !!b.spk&&!(b.manual&&b.spk.benar&&b.manual.speaker===b.spk.benar);return true});
 const saved=+localGet('pos_'+$('ch').value)||0;i=start===0&&f==='all'?Math.min(saved,view.length-1):0;i=Math.max(0,i);show();}
function cur(){return B[view[i]]}
function show(){const b=cur();updProg();if(!b){$('txt').textContent='Tidak ada bubble untuk filter ini.';$('img').removeAttribute('src');$('ctx').innerHTML='';return}
 if($('flt').value==='all')localSet('pos_'+$('ch').value,i);
 $('img').src='/api/card/'+b.id+'?m='+(zoom?900:330);$('bid').innerHTML=esc(b.id)+(b.kind==='narasi'?'<span class="kind">KOTAK NARASI</span>':'');$('txt').textContent=b.text;
 $('tr').hidden=!b.tr;$('tr').innerHTML=(b.tr||[]).map(x=>`<div data-m="${esc(x.m)}">${esc(x.t)}</div>`).join('');
 $('cek').hidden=!b.cek;if(b.cek)$('cek').innerHTML=`<b>⚠ ${b.cek.salah?'terjemahan '+esc(b.cek.salah)+' keliru':'arti sebenarnya'} (${esc(b.cek.jenis)})</b> — ${esc(b.cek.catatan)}`;$('hints').innerHTML=hintsHtml(b);
 const s=b.spk;$('spk').hidden=!s;if(s)$('spk').innerHTML=`<b>⚠ ${s.verdict==='ragu'?'Pembicara belum pasti':'Pembicara kemungkinan'}${s.benar?` <a href="#" id="spkpick">${esc(ro(s.benar))}</a>`:''}</b>${s.gemini&&s.gemini!==s.benar?` · Gemini: ${esc(ro(s.gemini))}`:''} — ${esc(s.alasan)}`;
 if(s&&s.benar)$('spkpick').onclick=e=>{e.preventDefault();pick(s.benar)};
 const kr=b.kor;$('kor').hidden=!kr;if(kr)$('kor').innerHTML=kr.status==='kredit'||kr.status==='duplikat'?`<b style="color:var(--bad)">Bukan cerita</b> (${esc(kr.catatan||kr.status)}) — tidak masuk dataset`:`<span style="color:var(--ok)">✓ teks dikoreksi</span>${kr.status==='ragu'?' <b style="color:var(--warn)">(ragu)</b>':''} · OCR: ${esc(kr.lama)}${kr.catatan?' · '+esc(kr.catatan):''}`;
 const o=b.ocr2;$('ocr2').hidden=!o;$('ocr2').className='ocr2'+(o&&o.jenis==='tambahan'?' tambahan':'');
 if(o)$('ocr2').innerHTML=(o.jenis==='isi'?'<b>⚠ Mungkin salah baca</b> — bacaan kedua berbeda:':'<b>Bacaan kedua menambah kata / urutan lain</b> (sering efek suara di dekat balon):')+`<div class="t2">${esc(o.kedua||'(kosong)')}</div>Cek gambar; dua-duanya bisa salah.`;
 $('js').innerHTML=disp(b.json);$('src').textContent=b.src||'';const c=b.claude;
 $('cl').innerHTML=c?disp(c.usulan||'—'):'(belum ada)';$('clk').textContent=c?c.keyakinan:'';$('clk').className='tag t-'+(c?c.keyakinan:'');
 $('cla').textContent=c&&c.alasan?'Alasan: '+c.alasan:'';$('q32').innerHTML=b.q32?disp(b.q32):'(belum ada)';
 const m=b.manual;$('man').innerHTML=m?`<b style="color:var(--ok)">Label manual: ${disp(m.speaker)}</b> (${m.keyakinan||'-'}) ${esc(m.catatan||'')}`:'';
 const sug=(c&&c.usulan)||b.q32||'';
 const mono=b.kind==='narasi'&&!m&&!b.blind?monoSuggest():'';const pre=!m&&(sug||mono);
 $('sp').value=m?m.speaker:(sug||mono);conf=m&&m.keyakinan?m.keyakinan:'tinggi';$('note').value=m?m.catatan:'';
 tipe=m&&m.tipe?m.tipe:(c&&c.tipe&&c.usulan===$('sp').value?c.tipe:(b.kind==='narasi'?'pikiran':'ucapan'));
 $('sp').classList.toggle('prefill',!!pre);$('prehint').textContent=pre?(c&&c.usulan?'Terisi dari saran Claude':sug?'Terisi dari tebakan Qwen 32B':'Saran: pemilik monolog paling sering di chapter ini')+' — tekan Enter kalau sudah benar, atau ganti dulu.':'';
 const q=[];const push=n=>{if(n&&!q.includes(n)&&q.length<9)q.push(n)};
 if(c&&named(c.usulan))push(c.usulan);if(named(b.q32))push(b.q32);if(named(b.json))push(b.json);b.near.forEach(push);
 freq().forEach(push);if(b.blind)TOP.forEach(push);
 $('quick').innerHTML=q.map((n,k)=>`<button data-n="${esc(n)}" title="${esc(n)}">${thumb(n)}<span><kbd>${k+1}</kbd>${esc(ro(n))}${RO[n]&&RO[n]!==n?`<br><small>${esc(n)}</small>`:''}</span></button>`).join('');
 [...$('quick').children].forEach(x=>x.onclick=()=>pick(x.dataset.n));markSel();ctx();updReader();}
function monoSuggest(){const f={};B.forEach(x=>{if(x.manual&&x.manual.tipe==='pikiran'&&named(x.manual.speaker))f[x.manual.speaker]=(f[x.manual.speaker]||0)+1});
 const k=Object.keys(f).sort((x,y)=>f[y]-f[x]);return k[0]||MONO[0]||''}
function freq(){const f={};B.forEach(b=>{const n=b.manual?b.manual.speaker:(b.claude&&b.claude.usulan);if(named(n)&&NAMES.includes(n))f[n]=(f[n]||0)+1});return Object.keys(f).sort((x,y)=>f[y]-f[x])}
function esc(s){return String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
function canon(v){v=v.trim();const l=v.toLowerCase().replace(/\s+/g,' ');
 for(const n of [...NAMES,...ANON])if(ro(n).toLowerCase()===l||ro(n).toLowerCase().replace(' ','')===l.replace(' ',''))return n;return v}
function markSel(){const v=canon($('sp').value);
 [...$('quick').children,...$('gal').children].forEach(x=>x.classList.toggle('sel',x.dataset.n===v));
 $('pickref').innerHTML=v?`<div class="nm">Terpilih: ${disp(v)}</div>`+[0,1,2,3].map(k=>thumb(v,k)).join(''):'';
 [...$('conf').querySelectorAll('button')].forEach(x=>x.classList.toggle('sel',x.dataset.c===conf));
 [...$('tipe').querySelectorAll('button')].forEach(x=>x.classList.toggle('sel',x.dataset.t===tipe));}
function unpre(){$('sp').classList.remove('prefill');$('prehint').textContent=''}
function pick(n){$('sp').value=n;unpre();const b=cur();
 if(n==='Narration')tipe='narasi';else if(tipe==='narasi')tipe=b&&b.kind==='narasi'?'pikiran':'ucapan';markSel()}
function ctx(){const k=view[i],lo=Math.max(0,k-5),hi=Math.min(B.length,k+6);let h='';
 for(let j=lo;j<hi;j++){const b=B[j],sp=b.manual?b.manual.speaker:(b.claude?b.claude.usulan:(b.q32||b.json||'?'));
  h+=`<div data-j="${j}" class="${j===k?'cur':''} ${b.manual?'done':''} ${b.kind==='narasi'?'nar':''} ${b.ocr2&&b.ocr2.jenis==='isi'?'o2':''}"><span class="sp">${esc(ro(sp))}</span><span>${esc(b.text)}${b.tr?`<span class="trc">${mtag(b.tr[0])}${esc(b.tr[0].t)}</span>`:''}${b.cek?`<span class="trc" style="color:var(--warn)">⚠ ${esc(b.cek.catatan)}</span>`:''}</span></div>`}
 $('ctx').innerHTML=h;[...$('ctx').children].forEach(x=>x.onclick=()=>{const j=+x.dataset.j;$('flt').value='all';applyFilter(1);i=j;show()});}
function updProg(){const D=B.filter(b=>b.kind!=='narasi'),N=B.filter(b=>b.kind==='narasi');$('pos').textContent=view.length?`${i+1} / ${view.length}`:'0';
 $('chprog').textContent=`dialog ${D.filter(b=>b.manual).length}/${D.length} · narasi ${N.filter(b=>b.manual).length}/${N.length}`}
function go(d){if(!view.length)return;i=Math.max(0,Math.min(view.length-1,i+d));show()}
function save(advance=true){const b=cur();if(!b)return;const sp=canon($('sp').value);
 if(!sp&&advance){$('status').style.color='var(--warn)';$('status').textContent='Belum ada pembicara. Pilih nama, U untuk UNK, atau → untuk lewati.';return}
 const body={bubble_id:b.id,speaker:sp,tipe:tipe,keyakinan:conf,catatan:$('note').value};const prev=b.manual;
 b.manual=sp?{speaker:sp,tipe:tipe,keyakinan:conf,catatan:body.catatan}:null;
 if(advance&&['todo','nartodo'].includes($('flt').value)&&sp){view.splice(i,1);if(i>=view.length)i=view.length-1;show()}else if(advance)go(1);else show();
 fetch('/api/label',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})
  .then(r=>{if(!r.ok)throw 0;$('status').style.color='var(--ok)';$('status').textContent=sp?`Tersimpan: ${b.id} → ${sp}`:`Label ${b.id} dihapus`;chOpt()})
  .catch(()=>{b.manual=prev;$('status').style.color='var(--bad)';$('status').textContent=`GAGAL menyimpan ${b.id} — server mati? Label ini belum tersimpan.`;updProg()});}
function chOpt(){const o=$('ch').selectedOptions[0],c=CH.find(c=>c.ch===$('ch').value);if(o&&c){c.manual=B.filter(b=>b.manual&&b.kind!=='narasi').length;c.nmanual=B.filter(b=>b.manual&&b.kind==='narasi').length;o.textContent=optText(c)}}
$('ch').onchange=loadCh;$('flt').onchange=()=>applyFilter(1);$('prev').onclick=()=>go(-1);$('next').onclick=()=>go(1);
$('save').onclick=()=>save();$('rdbtn').onclick=toggleReader;$('clear').onclick=()=>{$('sp').value='';save(false)};$('zoom').onclick=()=>{zoom=!zoom;show()};
$('sp').oninput=()=>{unpre();markSel()};$('conf').querySelectorAll('button').forEach(x=>x.onclick=()=>{conf=x.dataset.c;markSel()});
$('tipe').querySelectorAll('button').forEach(x=>x.onclick=()=>{tipe=x.dataset.t;if(tipe==='narasi')$('sp').value='Narration';markSel()});
document.addEventListener('keydown',e=>{const t=e.target.tagName;
 if(e.target.id==='galq'){if(e.key==='Enter'){e.preventDefault();const x=[...$('gal').children].find(x=>!x.hidden);if(x)pick(x.dataset.n);e.target.blur()}
  else if(e.key==='Escape')e.target.blur();return}
 if(t==='INPUT'){if(e.key==='Enter'){e.preventDefault();save()}else if(e.key==='Escape')e.target.blur();return}
 const b=cur();if(!b)return;const k=e.key.toLowerCase();
 if(/^[1-9]$/.test(e.key)){const x=$('quick').children[+e.key-1];if(x)pick(x.dataset.n)}
 else if(k==='a'&&b.claude&&b.claude.usulan){pick(b.claude.usulan);if(!conf)conf=b.claude.keyakinan;save()}
 else if(k==='a'&&b.q32){pick(b.q32);save()}
 else if(k==='j'&&b.json){pick(b.json);save()}
 else if(k==='n')pick('Narration');else if(k==='u')pick('UNK');else if(k==='x')pick('Bukan dialog');
 else if(k==='t'||k==='s'||k==='r'){conf={t:'tinggi',s:'sedang',r:'rendah'}[k];markSel()}
 else if(k==='o'||k==='p'||k==='w'){tipe={o:'ucapan',p:'pikiran',w:'tulisan'}[k];markSel()}
 else if(k==='k'){tipe='narasi';pick('Narration')}
 else if(e.key==='Enter')save();else if(e.key==='ArrowRight')go(1);else if(e.key==='ArrowLeft')go(-1);
 else if(e.key==='/'){e.preventDefault();$('sp').focus();$('sp').select()}else if(k==='z'){zoom=!zoom;show()}else if(k==='b')toggleReader();else return;
 e.preventDefault();});
init();
</script></body></html>"""


class ExclusiveServer(ThreadingHTTPServer):
    # Windows mengizinkan dua server di port yang sama bila SO_REUSEADDR aktif; aplikasi lama yang ingatannya basi
    # bisa menimpa file label. Kunci port supaya hanya satu aplikasi anotasi yang berjalan.
    allow_reuse_address = False

    def server_bind(self):
        import socket
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


if __name__ == "__main__":
    try:
        srv = ExclusiveServer(("127.0.0.1", a.port), H)
    except OSError:
        raise SystemExit(f"Port {a.port} sudah dipakai: annotate.py lain masih berjalan. Tutup dulu yang itu "
                         f"(Ctrl+C di terminalnya), supaya dua aplikasi tidak saling menimpa file label.")
    url = f"http://localhost:{a.port}"
    print("Aplikasi anotasi berjalan di", url, "(Ctrl+C untuk berhenti)")
    print("Label tersimpan di", LABELS.resolve())
    if not a.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
