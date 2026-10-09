"""
build_share.py — siapkan folder share/ untuk dibagikan (repo GitHub private): teks + label saja, tanpa gambar / model.

Struktur share/ meniru folder proyek, jadi `python build_final_dataset.py` di dalam share/ membangun ulang dataset_final/.
  python build_final_dataset.py   # pastikan dataset_final/ terbaru
  python build_share.py
"""
import ast, csv, json, shutil
from collections import Counter, defaultdict
from pathlib import Path

SHARE = Path("share")
COPY = ["dataset_final/dialog_final.csv", "dataset_final/dibuang.csv", "dataset_final/ringkasan.txt",
        "annotations/manual_labels.csv", "annotations/koreksi_teks.csv", "annotations/koreksi_urutan.csv",
        "annotations/koreksi_tipe.csv", "annotations/kandidat_ingatan.csv",
        "output/pass2/names.json", "build_final_dataset.py", "prepare_finetune.py", "find_memories.py"]

# roman() diambil dari annotate.py tanpa mengimpornya (annotate.py membaca argumen CLI saat diimpor)
_src = Path("annotate.py").read_text(encoding="utf-8")
_ns = {}
for node in ast.parse(_src).body:
    names = [t.id for t in getattr(node, "targets", []) if isinstance(t, ast.Name)] + [getattr(node, "name", "")]
    if set(names) & {"_L", "_V", "_T", "SURNAME", "_rr", "roman"}:
        exec(compile(ast.Module([node], []), "annotate.py", "exec"), _ns)
roman = _ns["roman"]

# bersihkan isi lama, kecuali README.md (ditulis tangan)
for old in SHARE.glob("*") if SHARE.exists() else []:
    if old.name != "README.md":
        shutil.rmtree(old) if old.is_dir() else old.unlink()
for f in COPY:
    (SHARE / f).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(f, SHARE / f)
shutil.copytree("output_speaker_vf", SHARE / "output_speaker_vf", ignore=shutil.ignore_patterns("*.png", "*.jpg", "*.html", "*.csv"))

# daftar tokoh: nama, romanisasi, jenis, jumlah teks, rentang chapter
R = list(csv.DictReader(open("dataset_final/dialog_final.csv", encoding="utf-8-sig")))
anon = {r["id"]: r for r in csv.DictReader(open("output/pass2/anon_registry.csv", encoding="utf-8-sig"))}
n, tp, chs = Counter(), defaultdict(Counter), defaultdict(set)
for r in R:
    n[r["pembicara"]] += 1; tp[r["pembicara"]][r["tipe"]] += 1; chs[r["pembicara"]].add(r["chapter"])
rows = []
for s, k in n.most_common():
    jenis = ("tokoh tanpa nama (wajah konsisten)" if s in anon else "bukan tokoh" if s in ("Narration", "SFX")
             else "tidak dikenal / figuran" if s == "Unknown" else "tokoh bernama")
    rows.append({"pembicara": s, "romanisasi": roman(s), "jenis": jenis, "jumlah_teks": k,
                 **{t: tp[s][t] for t in ("ucapan", "pikiran", "narasi", "tulisan", "ingatan", "efek_suara")},
                 "jumlah_chapter": len(chs[s]), "chapter_pertama": min(chs[s]), "chapter_terakhir": max(chs[s])})
with open(SHARE / "dataset_final" / "tokoh.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

size = sum(p.stat().st_size for p in SHARE.rglob("*") if p.is_file())
bad = [p for p in SHARE.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".npy", ".safetensors", ".pt")]
print(f"share/: {sum(1 for p in SHARE.rglob('*') if p.is_file())} file, {size / 1e6:.1f} MB, gambar/model ikut: {len(bad)}")
