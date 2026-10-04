"""
compare_vlm_variants.py — bandingkan dua hasil VLM (mis. tanpa teks vs dengan teks) memakai
penilaian manual di speaker_check.csv sebagai patokan. Tidak butuh label baru.

  benar        : Magi sudah benar -> VLM yang baik HARUS memilih kotak yang sama.
                 'sama' = tidak merusak yang sudah benar; 'beda' = VLM menimbulkan kesalahan baru.
  salah_orang  : Magi salah -> 'beda' = VLM memilih orang lain (peluang memperbaiki; belum tentu
                 benar, jadi periksa sebagian), 'sama' = kesalahan Magi terulang.
  offscreen/unsure dihitung terpisah (jadi UNK, tidak salah tapi juga tidak menambah data).

  python compare_vlm_variants.py --a output_vlm/vlm_results.jsonl --b output_vlm_text/vlm_results.jsonl
"""
import argparse, csv, json
from collections import Counter

ap = argparse.ArgumentParser()
ap.add_argument("--gold", default="speaker_check.csv")
ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
ap.add_argument("--name-a", default="tanpa teks"); ap.add_argument("--name-b", default="dengan teks")
ap.add_argument("--detail", choices=["a", "b", "none"], default="b", help="cetak rincian kartu yang berubah")
a = ap.parse_args()

rows = {r["bubble_id"]: r for r in csv.DictReader(open(a.gold, encoding="utf-8-sig")) if r["penilaian"]}
gold = {i: r["penilaian"] for i, r in rows.items()}
load = lambda p: {json.loads(l)["bubble_id"]: json.loads(l) for l in open(p, encoding="utf-8") if l.strip()}
A, B = load(a.a), load(a.b)
ids = [i for i in gold if i in A and i in B]
print(f"Kartu ternilai yang ada di kedua hasil: {len(ids)} dari {len(gold)} (A: {len(A)}, B: {len(B)})\n")

def kind(r):
    if r["answer"] == "offscreen": return "offscreen"
    if r["label"] is None: return "unsure"
    return "sama" if (r["slice"] == 0 and r["det"] == r["magi_det"]) else "beda"

for g in ("benar", "salah_orang", "ragu"):
    sub = [i for i in ids if gold[i] == g]
    if not sub: continue
    print(f"[{g}] n={len(sub)}")
    for name, R in ((a.name_a, A), (a.name_b, B)):
        c = Counter(kind(R[i]) for i in sub)
        print(f"   {name:<12}", "  ".join(f"{k} {c[k]} ({c[k] / len(sub):.0%})" for k in ("sama", "beda", "offscreen", "unsure")))
isnamed = lambda n: bool(n) and not str(n).startswith("UNK")
nb = sum(gold[i] == "benar" for i in ids); ns = sum(gold[i] == "salah_orang" for i in ids)
print(f"\nPRESISI LABEL BERNAMA pada kartu 'benar' + 'salah_orang' (n={nb + ns})")
print(f"  Magi: {nb}/{nb + ns} = {nb / (nb + ns):.0%}   (semua {nb + ns} kartu berlabel nama)")
for tag, name, R in (("a", a.name_a, A), ("b", a.name_b, B)):
    pick = lambda g, k, named=None: [i for i in ids if gold[i] == g and kind(R[i]) == k and
                                     (named is None or isnamed(R[i]["name"]) == named)]
    keep, s_same = pick("benar", "sama"), pick("salah_orang", "sama")
    b_named, b_unk = pick("benar", "beda", True), pick("benar", "beda", False)
    s_named, s_unk = pick("salah_orang", "beda", True), pick("salah_orang", "beda", False)
    tot = len(keep) + len(s_same) + len(b_named) + len(s_named)
    lo, hi = len(keep) / tot, (len(keep) + len(s_named)) / tot
    print(f"  {name:<12} tetap benar {len(keep)} | benar dirusak -> nama lain {len(b_named)}, -> UNK {len(b_unk)} | "
          f"salah tetap salah {len(s_same)} | salah berubah -> nama {len(s_named)} (BELUM DIVERIFIKASI), -> UNK {len(s_unk)}")
    print(f"  {'':<12} berlabel nama: {tot} kartu; presisi antara {lo:.0%} (semua perubahan salah) dan {hi:.0%} (semua benar)")
    open(f"ids_verify_{tag}.txt", "w", encoding="utf-8").write("\n".join(s_named))
    if a.detail == tag:
        print(f"\n  Rincian kartu yang berubah ({name}):")
        for i in ids:
            if kind(R[i]) == "beda":
                print(f"    {i:<24}{gold[i]:<12} Magi: {rows[i]['speaker']:<8} -> VLM: {R[i]['name'] or '-'}")
print("  -> verifikasi perubahan yang bernama: ids_verify_a.txt / ids_verify_b.txt (review_speakers.py --ids)")
diff = [i for i in ids if gold[i] == "benar" and kind(A[i]) != kind(B[i])]
if diff:
    print("\nKartu 'benar' yang jawabannya berbeda antar varian (periksa gambarnya):", ", ".join(diff))
