"""
apply_names.py — terapkan names.json yang BARU ke hasil yang sudah ada, TANPA menjalankan Magi/VLM ulang.

Nama disimpan di banyak tempat saat Magi/VLM dijalankan (kandidat, speaker, hasil VLM). Kalau kamu
menambah nama di review.html, cukup jalankan script ini: nama dihitung ulang dari nomor baris/cluster
yang tersimpan. Habis itu jalankan ulang filter_speakers.py / merge_vlm.py seperti biasa.

  python apply_names.py                                   # output_speaker
  python apply_names.py --vlm output_vlm_text/vlm_results.jsonl
"""
import argparse, json
from pathlib import Path

import link_speakers as L     # hanya memakai load_names (import berat baru dilakukan di main() link_speakers)

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="output_speaker")
ap.add_argument("--clusters", default="output/pass2/clusters.json")
ap.add_argument("--names", default="output/pass2/names.json")
ap.add_argument("--vlm", nargs="*", default=[], help="satu atau lebih vlm_results.jsonl untuk ikut diperbarui")
a = ap.parse_args()

name_of = L.load_names(a.clusters, a.names)
n_cand = n_bub = n_vlm = 0
for jf in sorted(Path(a.dir).glob("ch*.json")):
    d = json.loads(jf.read_text(encoding="utf-8"))
    for p in d["panels"]:
        for c in p.get("magi_characters", []):
            nm, cid = name_of(c.get("row"))
            n_cand += nm != c.get("name")
            c["name"], c["cluster"] = nm, cid
        for b in p["bubbles"]:
            if b["class"] == "dialog_bubble" and b.get("speaker_source") == "magi_assoc+pass2" and "speaker_row" in b:
                nm, cid = name_of(b["speaker_row"])
                n_bub += nm != b.get("speaker")
                b["speaker"], b["speaker_cluster"] = nm, cid
    jf.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{a.dir}: nama kandidat berubah {n_cand}, speaker bubble berubah {n_bub}")

for path in a.vlm:
    recs = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in recs:
        if r.get("label") is not None:
            nm, cid = name_of(r.get("row"))
            n_vlm += nm != r.get("name")
            r["name"], r["cluster"] = nm, cid
    Path(path).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")
    print(f"{path}: jawaban VLM berubah nama {n_vlm}")
print("Berikutnya: ulangi filter_speakers.py (dan merge_vlm.py kalau memakai VLM).")
