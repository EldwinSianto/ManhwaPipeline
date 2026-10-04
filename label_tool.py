"""
label_tool.py — alat koreksi/label speaker manual untuk SEMUA tokoh.

Membuat halaman HTML (dipecah per --page-size kartu). Tiap kartu: potongan strip di sekitar bubble
(kotak BIRU = bubble, kotak MERAH = pembicara pilihan otomatis, kotak ABU bernama = karakter lain
yang dideteksi di sekitar). Label otomatis sudah terisi.

Tombol:
  Enter / Spasi : terima label yang tertera            1-9 : pilih nama cepat (tokoh di sekitar bubble)
  0             : UNK (tidak tahu / di luar frame)     X   : buang (bukan dialog, OCR rusak)
  /             : cari nama lain (ketik, Enter)         ↑ ↓ : pindah kartu
Penilaian tersimpan otomatis di browser (localStorage) per halaman; tetap klik "Unduh CSV" di akhir.

  python label_tool.py --mode named            # periksa semua label bernama
  python label_tool.py --mode unk              # beri nama ke bubble UNK (lebih banyak)
  start output_label\\label_named_01.html
Lalu: python apply_labels.py label_named_01.csv label_named_02.csv ...
"""
import argparse, json, re
from collections import Counter
from pathlib import Path

HANGUL = re.compile(r"[\uac00-\ud7a3]")
named = lambda n: bool(n) and not str(n).startswith("UNK")

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="output_speaker_vf")
ap.add_argument("--panels", default="panels")
ap.add_argument("--names", default="output/pass2/names.json")
ap.add_argument("--gazetteer", help="opsional: tambahkan semua nama dari gazetteer ke daftar pencarian")
ap.add_argument("--out", default="output_label")
ap.add_argument("--mode", choices=["named", "unk", "all"], default="named")
ap.add_argument("--chapters", default="ch006-ch060")
ap.add_argument("--page-size", type=int, default=200)
ap.add_argument("--margin", type=int, default=550)
ap.add_argument("--keep-nontext", action="store_true", help="ikutkan bubble tanpa suku kata Hangul (!?, ...)")
a = ap.parse_args()

lo, hi = a.chapters.split("-")
root = Path(a.panels).resolve()
out = Path(a.out); out.mkdir(exist_ok=True)

nm = json.loads(Path(a.names).read_text(encoding="utf-8"))
all_names = Counter(v for v in list(nm.get("cluster_names", {}).values()) + list(nm.get("row_names", {}).values()) if v)
if a.gazetteer:
    for line in Path(a.gazetteer).read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line:
            all_names.setdefault(line.split(",")[0].strip(), 0)
name_list = [n for n, _ in all_names.most_common()]

cards = []
for jf in sorted(Path(a.dir).glob("ch*.json")):
    d = json.loads(jf.read_text(encoding="utf-8"))
    if not (lo <= d["chapter"] <= hi):
        continue
    P = d["panels"]
    for k, p in enumerate(P):
        for b in p["bubbles"]:
            t = (b.get("text") or "").strip()
            if b["class"] != "dialog_bubble" or not t:
                continue
            if not a.keep_nontext and not HANGUL.search(t):
                continue
            sp = b.get("speaker")
            if a.mode == "named" and not named(sp):
                continue
            if a.mode == "unk" and named(sp):
                continue
            layers, y, off = [], 0, 0
            for j in (k - 1, k, k + 1):
                if 0 <= j < len(P):
                    q = P[j]
                    if j == k:
                        off = y
                    layers.append({"j": j, "img": (root / d["chapter"] / q["panel"]).as_uri(), "y": y,
                                   "w": q.get("width", 690), "h": q.get("height", 1600)})
                    y += q.get("height", 1600)
            bx = [b["box"][0], b["box"][1] + off, b["box"][2], b["box"][3] + off]
            cy = (bx[1] + bx[3]) / 2
            others = []
            for L in layers:
                for c in P[L["j"]].get("magi_characters", []):
                    x1, y1, x2, y2 = c["box"]
                    others.append({"box": [x1, y1 + L["y"], x2, y2 + L["y"]], "name": c.get("name") or "UNK"})
            sb = b.get("speaker_box")
            sbox = [sb[0], sb[1] + off, sb[2], sb[3] + off] if sb else None
            if sbox and (b.get("speaker_source") == "vlm") and b.get("speaker_det") is None:
                sbox = None       # kandidat VLM dari potongan sebelah: koordinat sudah relatif, tetap ditampilkan di bawah
            quick = []
            if named(sp):
                quick.append(sp)
            for c in sorted(others, key=lambda c: abs((c["box"][1] + c["box"][3]) / 2 - cy)):
                if named(c["name"]) and c["name"] not in quick:
                    quick.append(c["name"])
            y0 = max(0, bx[1] - a.margin); y1 = min(y, bx[3] + a.margin)
            cards.append({"id": b["id"], "ch": d["chapter"], "panel": p["panel"], "text": t,
                          "auto": sp if named(sp) else (sp or "UNK"), "quick": quick[:9],
                          "layers": [{k2: L[k2] for k2 in ("img", "y", "w", "h")} for L in layers],
                          "W": max(L["w"] for L in layers), "y0": y0, "y1": y1, "bubble": bx, "sbox": sbox,
                          "others": [o for o in others if o["box"][3] > y0 and o["box"][1] < y1]})

pages = [cards[i:i + a.page_size] for i in range(0, len(cards), a.page_size)] or [[]]
HTML = r"""<!doctype html><html><head><meta charset="utf-8"><title>__TITLE__</title><style>
body{font-family:system-ui,sans-serif;margin:0;background:#eef0f3;color:#222}
header{position:sticky;top:0;z-index:3;background:#fff;border-bottom:1px solid #ccc;padding:8px 14px;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
.card{background:#fff;max-width:780px;margin:14px auto;padding:10px 12px;border-radius:8px;border:3px solid transparent}
.card.active{border-color:#1a73e8}.card.done{background:#e8f5e9}.card.changed{background:#fff4e0}.card.drop{background:#f3f3f3;opacity:.7}
svg{width:100%;height:auto;max-height:72vh;display:block;background:#fff}
.txt{font-size:17px;margin:6px 0}.lab{font-weight:700;font-size:18px}
.q span{display:inline-block;margin:3px 6px 3px 0;padding:3px 8px;border:1px solid #bbb;border-radius:6px;cursor:pointer}
.q b{color:#1a73e8}
#search{position:fixed;top:40%;left:50%;transform:translate(-50%,-50%);z-index:9;background:#fff;border:2px solid #1a73e8;padding:12px;border-radius:8px;display:none;min-width:280px}
#search input{font-size:18px;width:100%}#hits div{padding:3px 6px}#hits div.sel{background:#1a73e8;color:#fff}
</style></head><body>
<header><b>__TITLE__</b><span id="score"></span>
<span>Enter terima · 1-9 nama cepat · 0 UNK · X buang · / cari · ↑↓ pindah</span>
<button onclick="dl()">Unduh CSV</button><button onclick="if(confirm('Hapus semua penilaian halaman ini?')){localStorage.removeItem(KEY);location.reload()}">Reset</button></header>
<div id="list"></div>
<div id="search"><input id="sq" placeholder="ketik nama..."><div id="hits"></div></div>
<script>
const CARDS = __DATA__, NAMES = __NAMES__, KEY = 'labeltool:__TITLE__';
let res = {}; try { res = JSON.parse(localStorage.getItem(KEY) || '{}'); } catch (e) {}
let cur = 0;
const list = document.getElementById('list');
function rect(b, col, w, dash){ return `<rect x="${b[0]}" y="${b[1]}" width="${b[2]-b[0]}" height="${b[3]-b[1]}" fill="none" stroke="${col}" stroke-width="${w}" ${dash?'stroke-dasharray="12 8"':''}/>`; }
CARDS.forEach((c, i) => {
  const el = document.createElement('div'); el.className = 'card'; el.id = 'c' + i;
  const imgs = c.layers.map(L => `<image href="${L.img}" x="0" y="${L.y}" width="${L.w}" height="${L.h}"/>`).join('');
  const cuts = c.layers.slice(1).map(L => `<line x1="0" y1="${L.y}" x2="${c.W}" y2="${L.y}" stroke="#888" stroke-width="3" stroke-dasharray="14 10"/>`).join('');
  const oth = c.others.map(o => rect(o.box, '#777', 3, true) + `<text x="${o.box[0]+4}" y="${o.box[1]+30}" font-size="28" font-weight="700" fill="${o.name.startsWith('UNK')?'#777':'#0a7'}" stroke="#fff" stroke-width="5" paint-order="stroke">${o.name}</text>`).join('');
  el.innerHTML = `<div>${i+1}/${CARDS.length} · ${c.ch} ${c.panel}</div>
    <svg viewBox="0 ${c.y0} ${c.W} ${c.y1-c.y0}">${imgs}${cuts}${oth}${rect(c.bubble,'#1a73e8',6)}${c.sbox?rect(c.sbox,'#d93025',6):''}</svg>
    <div class="txt">${c.text}</div>
    <div>Otomatis: <span class="lab">${c.auto}</span> → Final: <span class="lab" id="f${i}">-</span></div>
    <div class="q">${c.quick.map((n,k)=>`<span onclick="set(${i},'${n}')"><b>${k+1}</b> ${n}</span>`).join('')}<span onclick="set(${i},'UNK')"><b>0</b> UNK</span><span onclick="set(${i},'BUANG')"><b>X</b> buang</span></div>`;
  el.onclick = () => focus(i, false);
  list.appendChild(el);
});
function paint(i){ const el = document.getElementById('c'+i), v = res[CARDS[i].id];
  el.classList.remove('done','changed','drop');
  document.getElementById('f'+i).textContent = v || '-';
  if (v) el.classList.add(v === 'BUANG' ? 'drop' : (v === CARDS[i].auto ? 'done' : 'changed')); }
function save(){ try { localStorage.setItem(KEY, JSON.stringify(res)); } catch (e) {} score(); }
function set(i, v){ res[CARDS[i].id] = v; paint(i); save(); focus(i + 1, true); }
function focus(i, scroll){ document.querySelectorAll('.card').forEach(e => e.classList.remove('active'));
  cur = Math.max(0, Math.min(CARDS.length - 1, i)); const el = document.getElementById('c'+cur);
  if (!el) return; el.classList.add('active'); if (scroll !== false) el.scrollIntoView({block:'start', behavior:'smooth'}); }
function score(){ const v = CARDS.map(c => res[c.id]).filter(Boolean);
  const same = CARDS.filter(c => res[c.id] && res[c.id] === c.auto).length;
  const judged = CARDS.filter(c => res[c.id] && res[c.id] !== 'BUANG' && res[c.id] !== 'UNK').length;
  document.getElementById('score').textContent = `dinilai ${v.length}/${CARDS.length} · sama dengan otomatis ${same}` +
    (v.length ? ` (${Math.round(100*same/v.length)}%)` : '') + ` · bernama final ${judged}`; }
// pencarian
const S = document.getElementById('search'), SQ = document.getElementById('sq'), H = document.getElementById('hits'); let hits = [], hs = 0;
function openSearch(){ S.style.display = 'block'; SQ.value = ''; draw(); SQ.focus(); }
function draw(){ const q = SQ.value.trim(); hits = NAMES.filter(n => !q || n.includes(q)).slice(0, 12); hs = 0;
  H.innerHTML = hits.map((n,k)=>`<div class="${k==hs?'sel':''}">${n}</div>`).join(''); }
SQ.addEventListener('input', draw);
SQ.addEventListener('keydown', e => { if (e.key === 'Escape') { S.style.display = 'none'; }
  else if (e.key === 'ArrowDown') { hs = Math.min(hits.length-1, hs+1); H.querySelectorAll('div').forEach((d,k)=>d.className=k==hs?'sel':''); e.preventDefault(); }
  else if (e.key === 'ArrowUp') { hs = Math.max(0, hs-1); H.querySelectorAll('div').forEach((d,k)=>d.className=k==hs?'sel':''); e.preventDefault(); }
  else if (e.key === 'Enter' && hits.length) { S.style.display = 'none'; set(cur, hits[hs]); }
  e.stopPropagation(); });
document.addEventListener('keydown', e => {
  if (S.style.display === 'block') return;
  const c = CARDS[cur]; if (!c) return;
  if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); set(cur, c.auto); }
  else if (/^[1-9]$/.test(e.key) && c.quick[+e.key-1]) set(cur, c.quick[+e.key-1]);
  else if (e.key === '0') set(cur, 'UNK');
  else if (e.key.toLowerCase() === 'x') set(cur, 'BUANG');
  else if (e.key === '/') { e.preventDefault(); openSearch(); }
  else if (e.key === 'ArrowDown') { e.preventDefault(); focus(cur+1); }
  else if (e.key === 'ArrowUp') { e.preventDefault(); focus(cur-1); } });
function dl(){ const q = s => '"' + String(s).replace(/"/g,'""') + '"';
  const rows = [['bubble_id','chapter','panel','label_otomatis','label_final','teks']].concat(
    CARDS.map(c => [c.id, c.ch, c.panel, c.auto, res[c.id] || '', c.text]));
  const csv = '\ufeff' + rows.map(r => r.map(q).join(',')).join('\n');
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([csv], {type:'text/csv'}));
  a.download = '__TITLE__.csv'; a.click(); }
CARDS.forEach((c,i) => paint(i)); score();
const first = CARDS.findIndex(c => !res[c.id]); focus(first < 0 ? 0 : first);
</script></body></html>"""
for n, page in enumerate(pages, 1):
    title = f"label_{a.mode}_{n:02d}"
    html = (HTML.replace("__DATA__", json.dumps(page, ensure_ascii=False))
                .replace("__NAMES__", json.dumps(name_list, ensure_ascii=False)).replace("__TITLE__", title))
    (out / f"{title}.html").write_text(html, encoding="utf-8")
print(f"{len(cards)} bubble ({a.mode}) -> {len(pages)} halaman di {out.resolve()}")
print(f"Daftar nama untuk pencarian: {len(name_list)} ({', '.join(name_list[:8])}{'...' if len(name_list) > 8 else ''})")
