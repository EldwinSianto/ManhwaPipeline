"""
merge_vlm.py — gabungkan pilihan VLM (vlm_results.jsonl) ke JSON speaker.

Kebijakan (--policy):
  vlm    : speaker = kandidat yang dipilih VLM. 'offscreen' -> UNK_offscreen, 'unsure' -> UNK_unsure.
  agree  : hanya simpan kalau VLM dan Magi memilih karakter yang sama; selain itu UNK_disagree.
           Lebih sedikit baris, tapi presisinya biasanya paling tinggi.
Bubble yang tidak diproses VLM tetap memakai pilihan Magi.

Setelah ini jalankan filter_speakers.py TANPA aturan jarak (VLM sudah melihat ekor bubble;
aturan jarak hanya untuk Magi), supaya aturan 'memanggil nama sendiri' + isi listener tetap jalan:

  python merge_vlm.py --policy vlm
  python filter_speakers.py --dir output_speaker_v --out output_speaker_vf --max-gap 100000 --edge-gap 100000
  python review_speakers.py --dir output_speaker_vf --n 50 --seed 3
"""
import argparse, json
from collections import Counter
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="output_speaker")
ap.add_argument("--vlm", default="output_vlm/vlm_results.jsonl")
ap.add_argument("--out", default="output_speaker_v")
ap.add_argument("--policy", choices=["vlm", "agree"], default="vlm")
a = ap.parse_args()

rec = {}
for l in Path(a.vlm).read_text(encoding="utf-8").splitlines():
    if l.strip():
        r = json.loads(l); rec[r["bubble_id"]] = r
out = Path(a.out); out.mkdir(exist_ok=True)

stat, named_before, named_after = Counter(), Counter(), Counter()
isnamed = lambda s: bool(s) and not str(s).startswith("UNK")
for jf in sorted(Path(a.dir).glob("ch*.json")):
    d = json.loads(jf.read_text(encoding="utf-8"))
    for p in d["panels"]:
        for b in p["bubbles"]:
            if b["class"] != "dialog_bubble":
                continue
            magi = b.get("speaker")
            if isnamed(magi):
                named_before[magi] += 1
            r = rec.get(b["id"])
            if r:
                b["speaker_magi"] = magi
                same = r["slice"] == 0 and r["det"] is not None and r["det"] == b.get("speaker_det")
                if r["answer"] == "offscreen":
                    b["speaker"], stat["offscreen"] = "UNK_offscreen", stat["offscreen"] + 1
                elif r["label"] is None:
                    b["speaker"], stat["unsure"] = "UNK_unsure", stat["unsure"] + 1
                elif a.policy == "agree" and not same:
                    b["speaker"], stat["beda (dibuang)"] = "UNK_disagree", stat["beda (dibuang)"] + 1
                else:
                    stat["sama dgn Magi" if same else "beda dari Magi"] += 1
                    b.update({"speaker": r["name"], "speaker_row": r["row"], "speaker_cluster": r["cluster"],
                              "speaker_det": r["det"] if r["slice"] == 0 else None,
                              "speaker_box": r["box_cur"], "speaker_source": "vlm"})
                b["vlm_tail"], b["vlm_conf"] = r.get("tail"), r.get("confidence")
            if isnamed(b.get("speaker")):
                named_after[b["speaker"]] += 1
    (out / jf.name).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")

n = sum(stat.values())
print(f"{n} bubble ditinjau VLM (policy={a.policy}):")
for k, v in stat.most_common():
    print(f"  {k:<16}{v:>6}  ({v / n:.0%})")
tb, ta = sum(named_before.values()), sum(named_after.values())
print(f"\nBaris bernama: {tb} -> {ta}")
print(f"{'speaker':<10}{'Magi':>7}{'setelah':>9}")
for k, v in named_before.most_common(12):
    print(f"{k:<10}{v:>7}{named_after.get(k, 0):>9}")
print(f"-> {out}")
