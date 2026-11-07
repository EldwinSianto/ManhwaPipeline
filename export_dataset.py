"""
export_dataset.py — salin dataset final ke repo analisis terpisah (../byeolisam-dataset/data/), tanpa kode pipeline.

  python build_final_dataset.py   # pastikan dataset_final/ terbaru
  python export_dataset.py [--out ../byeolisam-dataset] [--panels]   # --panels: salin juga gambar panels/
"""
import argparse, ast, csv, json, shutil
from collections import Counter, defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="../byeolisam-dataset")
ap.add_argument("--panels", action="store_true", help="salin panels/chNNN/*.jpg (hanya chapter yang ada di dataset)")
a = ap.parse_args()
DATA = Path(a.out) / "data"
DATA.mkdir(parents=True, exist_ok=True)

# roman() diambil dari annotate.py tanpa mengimpornya (annotate.py membaca argumen CLI saat diimpor)
_ns = {}
for node in ast.parse(Path("annotate.py").read_text(encoding="utf-8")).body:
    names = [t.id for t in getattr(node, "targets", []) if isinstance(t, ast.Name)] + [getattr(node, "name", "")]
    if set(names) & {"_L", "_V", "_T", "SURNAME", "_rr", "roman"}:
        exec(compile(ast.Module([node], []), "annotate.py", "exec"), _ns)
roman = _ns["roman"]

R = list(csv.DictReader(open("dataset_final/dialog_final.csv", encoding="utf-8-sig")))

# lokasi gambar tiap teks: file panel, kotak bubble (x1,y1,x2,y2 piksel), posisi vertikal dalam chapter (% scroll)
LOK = {}
for ch in sorted({r["chapter"] for r in R}):
    P = json.loads(Path(f"output_speaker_vf/{ch}.json").read_text(encoding="utf-8"))["panels"]
    total, y0 = sum(p.get("height", 1600) for p in P), 0
    for p in P:
        for b in p["bubbles"]:
            x1, y1, x2, y2 = (int(v) for v in b["box"])
            LOK[b["id"]] = {"gambar": f"panels/{ch}/{p['panel']}", "kotak": f"{x1},{y1},{x2},{y2}",
                            "posisi_persen": round(100 * (y0 + (y1 + y2) / 2) / total, 1)}
        y0 += p.get("height", 1600)

F = ["urutan", "chapter", "panel", "urut_panel", "bubble_id", "jenis_kotak", "pembicara", "pembicara_romawi", "tipe",
     "teks", "layar", "gambar", "kotak", "posisi_persen", "teks_ocr_asli", "teks_dikoreksi", "teks_ragu", "catatan"]
with open(DATA / "dialog.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=F); w.writeheader()
    w.writerows({**{k: r[k] for k in F if k in r}, "pembicara_romawi": roman(r["pembicara"]), **LOK[r["bubble_id"].split("#")[0]]}
                for r in R)

if a.panels:
    for ch in sorted({r["chapter"] for r in R}):
        shutil.copytree(Path("panels") / ch, Path(a.out) / "panels" / ch, dirs_exist_ok=True,
                        ignore=lambda d, fs: [f for f in fs if not f.lower().endswith((".jpg", ".png"))])

D = list(csv.DictReader(open("dataset_final/dibuang.csv", encoding="utf-8-sig")))
with open(DATA / "dibuang.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(D[0])); w.writeheader(); w.writerows(D)

# daftar tokoh: nama, romanisasi, jenis, jumlah teks per tipe, rentang chapter
anon = {r["id"] for r in csv.DictReader(open("output/pass2/anon_registry.csv", encoding="utf-8-sig"))}
n, tp, chs = Counter(), defaultdict(Counter), defaultdict(set)
for r in R:
    n[r["pembicara"]] += 1; tp[r["pembicara"]][r["tipe"]] += 1; chs[r["pembicara"]].add(r["chapter"])
rows = []
for s, k in n.most_common():
    jenis = ("tokoh tanpa nama (wajah konsisten)" if s in anon else "bukan tokoh" if s in ("Narration", "SFX", "Komik dalam komik")
             else "tidak dikenal / figuran" if s == "Unknown" else "tokoh bernama")
    rows.append({"pembicara": s, "pembicara_romawi": roman(s), "jenis": jenis, "jumlah_teks": k,
                 **{t: tp[s][t] for t in ("ucapan", "pikiran", "narasi", "tulisan", "ingatan", "efek_suara")},
                 "jumlah_chapter": len(chs[s]), "chapter_pertama": min(chs[s]), "chapter_terakhir": max(chs[s])})
with open(DATA / "tokoh.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

print(f"{DATA}: dialog.csv {len(R)} baris, tokoh.csv {len(rows)} pembicara, dibuang.csv {len(D)} baris")
