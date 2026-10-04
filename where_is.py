"""
where_is.py — di tahap mana seorang karakter "hilang"? (mis. 박동)

Ide: kalau bubble MEMANGGIL nama X ("동아!", "박동."), X hampir pasti ada di sekitar bubble itu
(panel ini atau potongan sebelum/sesudahnya). Untuk tiap panggilan, script memeriksa apa saja yang
dideteksi Magi di sekitarnya (magi_characters, butuh link_speakers.py versi terbaru):

  A  ada kandidat bernama X          -> deteksi & nama OK (masalahnya di pemasangan bubble -> karakter)
  B  hanya kandidat bernama orang lain -> X kemungkinan tidak terdeteksi / tidak bernama
  C  ada kandidat tanpa nama (UNK / UNK_noface) -> X mungkin terdeteksi tapi belum bernama
  D  TIDAK ada kandidat sama sekali   -> Magi gagal mendeteksi karakter di sekitar bubble

Bukti ini perkiraan (yang dipanggil bisa saja tidak ada di gambar), tapi pola antar kelompok
menunjukkan tahap mana yang paling bermasalah.

  python where_is.py 박동
  python vlm_speaker.py --dry-run --select csv --csv where_is.csv --limit 10   # lihat panelnya
"""
import argparse, csv, json
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

import auto_name as an

ap = argparse.ArgumentParser()
ap.add_argument("name", help="nama lengkap di gazetteer, mis. 박동")
ap.add_argument("--dir", default="output_speaker")
ap.add_argument("--gazetteer", default="gazetteer_byeolisam.txt")
ap.add_argument("--out", default="where_is.csv")
ap.add_argument("--suggest", action="store_true",
                help="cari cluster BELUM bernama yang muncul di sekitar panggilan nama ini lebih sering dari biasanya")
ap.add_argument("--min-hits", type=int, default=3)
a = ap.parse_args()

entries = an.load_gazetteer(a.gazetteer, an.make_name_check(-17.0))
target = next((e for e in entries if a.name in (e["full"], e["given"]) or a.name in e.get("extras", [])), None)
if target is None:
    raise SystemExit(f"'{a.name}' tidak ada di gazetteer")
full = target["full"]

index = {}
for jf in sorted(Path(a.dir).glob("ch*.json")):
    d = json.loads(jf.read_text(encoding="utf-8"))
    for k, p in enumerate(d["panels"]):
        index[(d["chapter"], Path(p["panel"]).stem)] = (d["panels"], k)
if not any(p.get("magi_characters") for panels, _ in list(index.values())[:5] for p in panels):
    raise SystemExit("Panel belum punya 'magi_characters'. Jalankan link_speakers.py --overwrite (versi terbaru).")

ments = [m for m in an.gazetteer_mentions(a.dir, None, [target]) if m["kind"] in ("voc", "alias")]
bucket, rows = Counter(), []
call_windows = []
for m in ments:
    panels, k = index[(m["chapter"], m["panel"])]
    call_windows.append((m["chapter"], panels, k))
    cands = [c for j in (k - 1, k, k + 1) if 0 <= j < len(panels) for c in panels[j].get("magi_characters", [])]
    names = [c["name"] for c in cands]
    if full in names:
        b = "A"
    elif not cands:
        b = "D"
    elif any(str(n).startswith("UNK") for n in names):
        b = "C"
    else:
        b = "B"
    bucket[b] += 1
    bid = next((x["id"] for x in panels[k]["bubbles"] if x["box"] == m["box"]), "")
    rows.append([bid, b, m["chapter"], panels[k]["panel"], len(cands), m["text"][:40]])

n = len(ments)
print(f"{full}: dipanggil {n} kali di panel yang punya data Magi")
labels = {"A": "ada kandidat bernama " + full, "B": "hanya kandidat bernama orang lain",
          "C": "ada kandidat UNK/UNK_noface", "D": "tidak ada kandidat sama sekali"}
for k in "ABCD":
    print(f"  {k}  {labels[k]:<38}{bucket[k]:>5}  ({bucket[k] / max(n, 1):.0%})")
with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["bubble_id", "kelompok", "chapter", "panel", "n_kandidat", "teks"])
    w.writerows(sorted(rows, key=lambda r: (r[1] == "A", r[1])))          # kelompok bermasalah dulu
print(f"-> {a.out} (kelompok bermasalah di atas; untuk dilihat lewat vlm_speaker.py --dry-run --select csv)")


# ─── Saran cluster: enrichment terhadap latar belakang ───
if a.suggest:
    def window(panels, k):
        """cluster belum bernama (name == UNK dan punya nomor cluster) di potongan k-1, k, k+1"""
        return {c["cluster"] for j in (k - 1, k, k + 1) if 0 <= j < len(panels)
                for c in panels[j].get("magi_characters", []) if c["name"] == "UNK" and c.get("cluster") is not None}

    base, total = Counter(), 0
    for panels, k in index.values():
        total += 1
        base.update(window(panels, k))
    hits, chs = Counter(), defaultdict(set)
    for ch, panels, k in call_windows:
        for c in window(panels, k):
            hits[c] += 1
            chs[c].add(ch)
    N = len(call_windows)

    def tail(h, n, p0):                         # P(X >= h), X ~ Binomial(n, p0)
        return sum(comb(n, i) * p0 ** i * (1 - p0) ** (n - i) for i in range(h, n + 1))

    res = []
    for c, h in hits.items():
        if h < a.min_hits:
            continue
        p0 = base[c] / total
        res.append((tail(h, N, p0), c, h, p0))
    res.sort()
    print(f"\nCluster BELUM bernama yang muncul di sekitar panggilan '{full}' (N={N} panggilan, {total} jendela latar):")
    print(f"{'cluster':>8}{'hits':>6}{'%panggilan':>12}{'%latar':>9}{'lift':>7}{'p-value':>11}  chapter")
    for pv, c, h, p0 in res[:10]:
        cc = sorted(chs[c])
        print(f"{c:>8}{h:>6}{h / N:>12.0%}{p0:>9.1%}{(h / N) / p0:>7.1f}{pv:>11.1e}  {len(cc)} ch ({cc[0]}-{cc[-1]})")
    with open("where_is_clusters.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["cluster", "hits", "N", "persen_latar", "lift", "p_value"])
        for pv, c, h, p0 in res:
            w.writerow([c, h, N, round(p0, 4), round((h / N) / p0, 2), f"{pv:.2e}"])
    print("Cek beberapa teratas di review.html (cari nomor clusternya). p-value hanya untuk mengurutkan; "
          "banyak cluster diuji sekaligus, jadi bukan bukti pasti.")
