"""
auto_ids.py — beri ID otomatis ke setiap cluster wajah yang BELUM kamu namai (guru, figuran, dll.).

Setiap cluster tanpa nama dianggap satu identitas dan mendapat ID 'anon_cNNN' (NNN = nomor cluster,
jadi mudah dicari di review.html). Nama manual SELALU menang: kalau nanti cluster itu kamu namai,
ID otomatisnya hilang dengan sendirinya. Wajah yang dikecualikan tetap tidak bernama.

Hasil:
  output/pass2/names_auto.json  -> names.json + ID otomatis (dipakai apply_names.py --names ...)
  output/pass2/anon_registry.csv -> daftar ID: ukuran, rentang chapter, contoh crop (untuk dicek sekilas)

  python auto_ids.py
  python apply_names.py --names output/pass2/names_auto.json --vlm output_vlm_text/vlm_results.jsonl

Batas: hanya cluster. Wajah NOISE (tidak masuk cluster) butuh pencocokan ke identitas yang ada (pass 3),
dan karakter tanpa wajah (UNK_noface) tidak bisa diberi identitas dari wajah sama sekali.
"""
import argparse, csv, json, re
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--index", default="output/pass1/index.json")
ap.add_argument("--clusters", default="output/pass2/clusters.json")
ap.add_argument("--names", default="output/pass2/names.json")
ap.add_argument("--out", default="output/pass2/names_auto.json")
ap.add_argument("--registry", default="output/pass2/anon_registry.csv")
ap.add_argument("--min-size", type=int, default=3, help="cluster lebih kecil dari ini tidak diberi ID (terlalu tidak pasti)")
ap.add_argument("--prefix", default="anon_c")
a = ap.parse_args()

idx = json.loads(Path(a.index).read_text(encoding="utf-8"))
items = ([(int(k), v) for k, v in idx.items()] if isinstance(idx, dict) and all(k.isdigit() for k in idx)
         else list(enumerate(idx if isinstance(idx, list) else next(v for v in idx.values() if isinstance(v, list)))))
row2src = {r: str(v.get("src") or v.get("crop") or v.get("path") or "") for r, v in items}
chap = lambda r: (re.search(r"(ch\d+)", row2src.get(r, "")) or [None, "?"])[1]

cl = json.loads(Path(a.clusters).read_text(encoding="utf-8"))
nm = json.loads(Path(a.names).read_text(encoding="utf-8"))
cluster_names = {str(k): v for k, v in nm.get("cluster_names", {}).items() if v}
row_names = {str(k): v for k, v in nm.get("row_names", {}).items() if v}
excluded = {int(r) for r in nm.get("excluded_rows", [])}

new_names, reg, skipped = dict(cluster_names), [], 0
for i, c in enumerate(cl["clusters"]):
    cid = c.get("id", i)
    rows = [int(r) for r in c.get("all_rows", c["rows"]) if int(r) not in excluded]
    if str(cid) in cluster_names:
        continue
    if any(str(r) in row_names for r in rows):          # sebagian sudah dinamai manual per baris -> jangan sentuh
        continue
    if len(rows) < a.min_size:
        skipped += 1
        continue
    aid = f"{a.prefix}{int(cid):03d}" if str(cid).isdigit() else f"{a.prefix}{cid}"
    new_names[str(cid)] = aid
    chs = sorted({chap(r) for r in rows})
    reg.append([aid, cid, len(rows), len(chs), chs[0], chs[-1], " | ".join(row2src[r] for r in rows[:3])])

out = dict(nm)
out["cluster_names"] = new_names
out["auto_ids_from"] = a.names
Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
with open(a.registry, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["id", "cluster", "wajah", "n_chapter", "chapter_pertama", "chapter_terakhir", "contoh_crop"])
    w.writerows(sorted(reg, key=lambda r: -r[2]))
multi = sum(1 for r in reg if r[3] > 1)
print(f"{len(reg)} cluster tanpa nama -> ID otomatis ({multi} muncul di >1 chapter); "
      f"{skipped} cluster < {a.min_size} wajah dilewati")
print(f"-> {a.out}\n-> {a.registry}")
print(f"Berikutnya: python apply_names.py --names {a.out} --vlm output_vlm_text/vlm_results.jsonl")
