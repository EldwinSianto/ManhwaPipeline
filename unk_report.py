"""
unk_report.py — bongkar kenapa dialog jatuh ke UNK, dan cluster mana yang paling menguntungkan dinamai.

Membaca hasil filter_speakers.py (output_speaker_f/chXXX.json). Tiap dialog bubble ber-teks masuk
tepat satu kategori:

  BERNAMA       speaker terisi dan lolos filter
  FILTER        bernama tapi dipindah ke UNK oleh filter (jarak / tepi / memanggil diri)
                -> dilaporkan per karakter asli, supaya kelihatan siapa yang paling banyak kehilangan baris
  CLUSTER_BELUM wajahnya masuk cluster pass2 tapi cluster itu belum diberi nama   (BISA DIPERBAIKI: namai)
  NOISE         wajahnya terdeteksi di pass1 tapi tidak masuk cluster mana pun    (butuh pass 3 / nama per baris)
  NOFACE        Magi menunjuk karakter yang tidak lolos pass1 (mis. wajah tidak terlihat)
  NO_ASSOC      Magi tidak memasangkan bubble ke karakter mana pun

Hasil: ringkasan di layar + unk_report.csv (satu baris per cluster yang belum bernama, urut dari
yang paling banyak dialognya).

  python unk_report.py
"""
import argparse, csv, json
from collections import Counter, defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="output_speaker_f")
ap.add_argument("--out", default="unk_report.csv")
ap.add_argument("--top", type=int, default=15)
a = ap.parse_args()

cat = Counter()
lost_by_raw = defaultdict(Counter)            # karakter asli -> alasan filter -> jumlah
named_by = Counter()
cl = defaultdict(lambda: {"n": 0, "chapters": set(), "ex": []})

for jf in sorted(Path(a.dir).glob("ch*.json")):
    d = json.loads(jf.read_text(encoding="utf-8"))
    for p in d["panels"]:
        for b in p["bubbles"]:
            if b["class"] != "dialog_bubble" or not (b.get("text") or "").strip():
                continue
            sp, raw = b.get("speaker"), b.get("speaker_raw", b.get("speaker"))
            if sp and not str(sp).startswith("UNK"):
                cat["BERNAMA"] += 1
                named_by[sp] += 1
            elif sp in ("UNK_far", "UNK_edge", "UNK_self"):
                cat["FILTER"] += 1
                lost_by_raw[raw][sp] += 1
            elif sp == "UNK_noface":
                cat["NOFACE"] += 1
            elif sp == "UNK":
                c = b.get("speaker_cluster")
                if c is None:
                    cat["NOISE"] += 1
                else:
                    cat["CLUSTER_BELUM"] += 1
                    e = cl[c]
                    e["n"] += 1
                    e["chapters"].add(d["chapter"])
                    if len(e["ex"]) < 2:
                        e["ex"].append(b["text"][:30])
            else:
                cat["NO_ASSOC"] += 1

total = sum(cat.values())
print(f"Dialog bubble ber-teks: {total}")
for k in ("BERNAMA", "FILTER", "CLUSTER_BELUM", "NOISE", "NOFACE", "NO_ASSOC"):
    print(f"  {k:<14}{cat[k]:>6}  ({cat[k] / total:.0%})")

unk = total - cat["BERNAMA"]
rows = sorted(cl.items(), key=lambda kv: -kv[1]["n"])
if rows:
    print(f"\nCLUSTER BELUM BERNAMA: {len(rows)} cluster, {cat['CLUSTER_BELUM']} dialog "
          f"({cat['CLUSTER_BELUM'] / unk:.0%} dari semua UNK)")
    print(f"{'cluster':>8}{'dialog':>8}{'chapter':>9}  contoh")
    acc = 0
    for i, (c, e) in enumerate(rows[:a.top], 1):
        acc += e["n"]
        chs = sorted(e["chapters"])
        print(f"{c:>8}{e['n']:>8}{len(chs):>9}  {chs[0]}-{chs[-1]}  {' | '.join(e['ex'])}"
              + (f"   (kumulatif +{acc})" if i in (3, 5, 10, a.top) else ""))
    with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["cluster", "dialog", "n_chapter", "chapter_pertama", "chapter_terakhir", "contoh", "nama_diisi"])
        for c, e in rows:
            chs = sorted(e["chapters"])
            w.writerow([c, e["n"], len(chs), chs[0], chs[-1], " | ".join(e["ex"]), ""])
    print(f"-> {a.out}")

if lost_by_raw:
    print("\nBARIS YANG HILANG KARENA FILTER (per karakter asli):")
    print(f"{'karakter':<10}{'kini':>6}{'hilang':>8}{'far':>6}{'edge':>6}{'self':>6}")
    for raw, cnt in sorted(lost_by_raw.items(), key=lambda kv: -sum(kv[1].values())):
        print(f"{str(raw):<10}{named_by.get(raw, 0):>6}{sum(cnt.values()):>8}"
              f"{cnt['UNK_far']:>6}{cnt['UNK_edge']:>6}{cnt['UNK_self']:>6}")

print("\nLangkah paling murah: namai cluster di atas di review.html (cari nomor clusternya), "
      "lalu jalankan ulang link_speakers.py --overwrite dan filter_speakers.py.")
if cat["NOISE"]:
    print(f"NOISE = {cat['NOISE']} dialog: wajahnya tidak masuk cluster manapun; hanya bisa dipulihkan "
          "lewat pencocokan ke cluster bernama (pass 3) atau penamaan per baris.")
