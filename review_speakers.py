"""
review_speakers.py — buat halaman HTML untuk memeriksa label speaker dengan cepat.

Setiap kartu: panel asli + panel sebelum/sesudahnya (garis putus-putus = batas potongan),
kotak BIRU = bubble, kotak MERAH = karakter yang dipilih Magi sebagai pembicara (hanya ada
kalau link_speakers.py versi terbaru), plus nama & teksnya. Bubble di tepi potongan diberi
tanda, karena pembicaranya sering ada di potongan sebelah yang tidak dilihat Magi.
Tekan  B = benar, S = salah orang (kotak merah bukan pembicara), N = orangnya benar tapi
namanya salah, R = ragu  (kartu berikutnya otomatis). Akurasi dihitung langsung,
tombol "Unduh CSV" menyimpan penilaian untuk laporan.

  python review_speakers.py --n 50
  start output_speaker\\review_speakers.html
"""
import argparse, json, random
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="output_speaker")
ap.add_argument("--panels", default="panels")
ap.add_argument("--n", type=int, default=50)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--speaker", help="hanya speaker ini, mis. 지수원")
ap.add_argument("--ids", help="file berisi bubble_id (satu per baris, atau CSV dengan kolom pertama bubble_id): "
                               "hanya bubble ini yang ditampilkan")
ap.add_argument("--no-embed", action="store_true",
                help="jangan tanam gambar ke dalam HTML (default: ditanam, supaya file berdiri sendiri)")
ap.add_argument("--embed-width", type=int, default=600, help="lebar gambar tertanam (px), JPEG q65")
ap.add_argument("--edge-px", type=int, default=80, help="jarak ke tepi potongan untuk ditandai 'tepi'")
ap.add_argument("--margin", type=int, default=450, help="konteks di atas/bawah bubble & kotak merah (px)")
a = ap.parse_args()

out = Path(a.dir)
items = []
want = None
if a.ids:
    want = {l.split(",")[0].strip().strip('"\ufeff') for l in open(a.ids, encoding="utf-8-sig") if l.strip()} - {"bubble_id"}
root = Path(a.panels).resolve()
for jf in sorted(out.glob("ch*.json")):
    d = json.loads(jf.read_text(encoding="utf-8"))
    panels = d["panels"]
    for k, p in enumerate(panels):
        for b in p["bubbles"]:
            sp = b.get("speaker")
            if b["class"] != "dialog_bubble" or not sp or sp.startswith("UNK"):
                continue
            if a.speaker and sp != a.speaker:
                continue
            if want is not None and b["id"] not in want:
                continue
            if not (b.get("text") or "").strip():      # bubble tanpa teks OCR tidak layak dinilai
                continue
            # tumpuk potongan sebelum + sekarang + sesudah (strip webtoon bersambung)
            layers, y = [], 0
            for q in (panels[k - 1] if k else None, p, panels[k + 1] if k + 1 < len(panels) else None):
                if q is None:
                    continue
                w, h = q.get("width", 690), q.get("height", 1600)
                if q is p:
                    off = y
                layers.append({"img": (root / d["chapter"] / q["panel"]).as_uri(), "y": y, "w": w, "h": h,
                               "path": str(root / d["chapter"] / q["panel"])})
                y += h
            h = p.get("height", 1600)
            bx = [b["box"][0], b["box"][1] + off, b["box"][2], b["box"][3] + off]
            sb = b.get("speaker_box")
            sb = [sb[0], sb[1] + off, sb[2], sb[3] + off] if sb else None
            tops = [bx[1]] + ([sb[1]] if sb else [])
            bots = [bx[3]] + ([sb[3]] if sb else [])
            y0 = max(0, min(tops) - a.margin)
            y1 = min(y, max(bots) + a.margin)
            edge = b["box"][1] < a.edge_px or b["box"][3] > h - a.edge_px
            gap = None
            if sb:   # jarak (px) antara bubble dan kotak karakter; 0 = bersinggungan/tumpang tindih
                gx = max(0, max(bx[0], sb[0]) - min(bx[2], sb[2]))
                gy = max(0, max(bx[1], sb[1]) - min(bx[3], sb[3]))
                gap = round((gx * gx + gy * gy) ** 0.5)
            data = None
            if not a.no_embed:
                try:
                    import base64, io
                    from PIL import Image
                    Wm = max(L["w"] for L in layers)
                    canvas = Image.new("RGB", (Wm, int(y1 - y0)), "white")
                    for L in layers:
                        canvas.paste(Image.open(L["path"]).convert("RGB"), (0, int(L["y"] - y0)))
                    sc = min(1.0, a.embed_width / Wm)
                    canvas = canvas.resize((max(1, int(Wm * sc)), max(1, int((y1 - y0) * sc))), Image.LANCZOS)
                    buf = io.BytesIO(); canvas.save(buf, "JPEG", quality=65, optimize=True)
                    data = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
                except Exception as e:
                    print(f"  gagal menanam gambar {d['chapter']}/{p['panel']}: {e} (pakai tautan file)")
            for L in layers:
                L.pop("path", None)
            items.append({"id": b["id"], "chapter": d["chapter"], "panel": p["panel"], "data": data,
                          "W": max(L["w"] for L in layers), "y0": y0, "y1": y1, "layers": [] if data else layers,
                          "cuts": [L["y"] for L in layers[1:]], "bubble": bx, "sbox": sb,
                          "edge": edge, "gap": gap, "speaker": sp, "text": b.get("text", "")})
random.seed(a.seed)
sample = random.sample(items, min(a.n, len(items)))
print(f"{len(items)} bubble bernama, {len(sample)} diambil acak")

html = """<!doctype html><html><head><meta charset="utf-8"><title>Cek speaker</title>
<style>
body{font-family:system-ui,sans-serif;margin:0;background:#f4f4f4;color:#222}
header{position:sticky;top:0;background:#fff;padding:10px 16px;border-bottom:1px solid #ccc;display:flex;gap:16px;align-items:center;flex-wrap:wrap;z-index:2}
.card{background:#fff;margin:16px auto;max-width:760px;padding:12px;border-radius:8px;border:3px solid transparent}
.card.active{border-color:#1a73e8}.card.b{background:#e6f4ea}.card.s{background:#fce8e6}.card.n{background:#f3e8fd}.card.r{background:#fff4e5}
svg{width:100%;height:auto;max-height:80vh;display:block}
.meta{font-size:15px;margin:6px 0}.name{font-weight:700;font-size:18px}
button{padding:6px 12px;font-size:14px;cursor:pointer}
</style></head><body>
<header><b>Cek speaker</b><span id="score"></span>
<span>Tombol: <b>B</b> benar · <b>S</b> salah orang · <b>N</b> nama salah · <b>R</b> ragu · ↑↓ pindah</span>
<button onclick="dl()">Unduh CSV</button></header>
<div id="list"></div>
<script>
const ITEMS = __DATA__;
const res = {}; let cur = 0;
const list = document.getElementById('list');
ITEMS.forEach((it, i) => {
  const c = document.createElement('div'); c.className = 'card'; c.id = 'c' + i;
  const [x1,y1,x2,y2] = it.bubble;
  const imgs = it.data ? `<image href="${it.data}" x="0" y="${it.y0}" width="${it.W}" height="${it.y1 - it.y0}"/>`
    : it.layers.map(L => `<image href="${L.img}" x="0" y="${L.y}" width="${L.w}" height="${L.h}"/>`).join('');
  const cuts = it.cuts.map(y => `<line x1="0" y1="${y}" x2="${it.W}" y2="${y}" stroke="#888" stroke-width="3" stroke-dasharray="14 10"/>`).join('');
  let s = it.sbox ? `<rect x="${it.sbox[0]}" y="${it.sbox[1]}" width="${it.sbox[2]-it.sbox[0]}" height="${it.sbox[3]-it.sbox[1]}" fill="none" stroke="#d93025" stroke-width="5"/>` : '';
  c.innerHTML = `<div class="meta">${i+1}/${ITEMS.length} · ${it.chapter} ${it.panel}${it.edge ? ' · <b style="color:#b06000">⚠ bubble di tepi potongan</b>' : ''}${it.gap !== null ? ' · jarak ke kotak merah: ' + it.gap + ' px' : ''}</div>
    <svg viewBox="0 ${it.y0} ${it.W} ${it.y1 - it.y0}">${imgs}${cuts}
    <rect x="${x1}" y="${y1}" width="${x2-x1}" height="${y2-y1}" fill="none" stroke="#1a73e8" stroke-width="5"/>${s}</svg>
    <div class="meta">Speaker: <span class="name">${it.speaker}</span> — ${it.text}</div>
    <div><button onclick="mark(${i},'b')">Benar (B)</button> <button onclick="mark(${i},'s')">Salah orang (S)</button> <button onclick="mark(${i},'n')">Nama salah (N)</button> <button onclick="mark(${i},'r')">Ragu (R)</button></div>`;
  c.onclick = () => focus(i);
  list.appendChild(c);
});
function focus(i){ document.querySelectorAll('.card').forEach(e=>e.classList.remove('active'));
  cur = Math.max(0, Math.min(ITEMS.length-1, i)); const el = document.getElementById('c'+cur);
  el.classList.add('active'); el.scrollIntoView({block:'start', behavior:'smooth'}); }
function mark(i, v){ res[i] = v; const el = document.getElementById('c'+i);
  el.classList.remove('b','s','n','r'); el.classList.add(v); score(); focus(i+1); }
function score(){ const v = Object.values(res), c = k => v.filter(x=>x==k).length;
  const b = c('b'), s = c('s'), n = c('n'), r = c('r'), t = b + s + n;
  document.getElementById('score').textContent = `dinilai ${v.length}/${ITEMS.length} · benar ${b} · salah orang ${s} · nama salah ${n} · ragu ${r}` +
    (t ? ` · akurasi label ${(100*b/t).toFixed(0)}% · akurasi pembicara ${(100*(b+n)/t).toFixed(0)}%` : ''); }
document.addEventListener('keydown', e => { const k = e.key.toLowerCase();
  if ('bsnr'.includes(k) && k.length==1) mark(cur, k); if (e.key=='ArrowDown'){e.preventDefault();focus(cur+1);}
  if (e.key=='ArrowUp'){e.preventDefault();focus(cur-1);} });
function dl(){ const lab = {b:'benar', s:'salah_orang', n:'nama_salah', r:'ragu'};
  const rows = [['bubble_id','chapter','panel','speaker','tepi','jarak_px','text','penilaian']].concat(
    ITEMS.map((it,i)=>[it.id,it.chapter,it.panel,it.speaker,it.edge?1:0,it.gap===null?'':it.gap,it.text.replace(/"/g,'""'),lab[res[i]]||'']));
  const csv = '\\ufeff' + rows.map(r=>r.map(x=>`"${x}"`).join(',')).join('\\n');
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([csv],{type:'text/csv'}));
  a.download = 'speaker_check.csv'; a.click(); }
score(); focus(0);
</script></body></html>"""
path = out / "review_speakers.html"
path.write_text(html.replace("__DATA__", json.dumps(sample, ensure_ascii=False)), encoding="utf-8")
print(f"-> {path.resolve()}  ({path.stat().st_size / 1e6:.1f} MB)")
