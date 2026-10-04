"""
verify_pass1.py — periksa apakah output pass 1 utuh dan masuk akal
SEBELUM menghabiskan berjam-jam untuk 60 chapter.

Yang diperiksa:
  1. embeddings.npy dan index.json sinkron (jumlah & urutan baris)
  2. embedding ternormalisasi, tidak ada NaN/nol
  3. file crop benar-benar ada dan cocok dengan index
  4. sebaran per chapter masuk akal
  5. uji kewarasan similarity: crop dari panel yang sama cenderung
     lebih mirip daripada crop acak — kalau tidak, embedding-nya rusak

Pakai:
    python verify_pass1.py output\\pass1
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pass1_dir")
    args = ap.parse_args()

    root = Path(args.pass1_dir)
    emb_path, idx_path = root / "embeddings.npy", root / "index.json"
    for p in (emb_path, idx_path):
        if not p.exists():
            sys.exit(f"Tidak ada: {p}")

    embs = np.load(emb_path)
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    rows = idx["rows"]
    problems = []

    print("─── 1. Sinkronisasi ───")
    print(f"embeddings.npy : {embs.shape[0]} baris, dim {embs.shape[1]}")
    print(f"index.json     : {len(rows)} baris")
    if embs.shape[0] != len(rows):
        problems.append("Jumlah baris .npy dan index.json BERBEDA — file tidak bisa dipakai.")
    else:
        bad = [i for i, r in enumerate(rows) if r.get("row") != i]
        if bad:
            problems.append(f"{len(bad)} baris punya field 'row' yang tidak sesuai posisinya "
                            f"(pertama di indeks {bad[0]}).")
        else:
            print("urutan baris   : cocok")

    print("\n─── 2. Kesehatan embedding ───")
    if not np.isfinite(embs).all():
        problems.append("Ada NaN atau inf di embeddings.npy.")
    norms = np.linalg.norm(embs, axis=1)
    print(f"norma L2       : min {norms.min():.4f}  max {norms.max():.4f}")
    if abs(norms.min() - 1.0) > 1e-3 or abs(norms.max() - 1.0) > 1e-3:
        problems.append("Embedding tidak ternormalisasi — pass 2 akan salah hitung similarity.")
    n_zero = int((norms < 1e-6).sum())
    if n_zero:
        problems.append(f"{n_zero} embedding bernilai nol.")
    dup = len(embs) - len(np.unique(np.round(embs, 5), axis=0))
    print(f"embedding identik: {dup}" + ("  (wajar kalau ada crop duplikat)" if dup else ""))

    print("\n─── 3. File crop ───")
    with_crop = [r for r in rows if "crop" in r]
    if not with_crop:
        print("index tidak menyimpan path crop (--save-crops tidak dipakai).")
        print("SANGAT disarankan mengulang dengan --save-crops: tanpa crop,")
        print("cluster di pass 2 tidak bisa ditinjau sama sekali.")
    else:
        crops_root = root / "crops"
        missing = [r["crop"] for r in with_crop if not (crops_root / r["crop"]).exists()]
        on_disk = len(list(crops_root.rglob("*.png"))) if crops_root.exists() else 0
        print(f"crop di index  : {len(with_crop)}")
        print(f"crop di disk   : {on_disk}")
        if missing:
            problems.append(f"{len(missing)} crop tercatat di index tapi hilang di disk "
                            f"(mis. {missing[0]}).")
        elif on_disk != len(with_crop):
            print(f"  catatan: selisih {on_disk - len(with_crop)} file di disk "
                  f"(kemungkinan sisa run sebelumnya)")

    print("\n─── 4. Sebaran per chapter ───")
    per_chap = Counter(r["chapter"] for r in rows)
    for c, n in sorted(per_chap.items()):
        print(f"  {c:<12}{n:>5}")
    if per_chap:
        vals = np.array(list(per_chap.values()))
        print(f"  median {int(np.median(vals))}, min {vals.min()}, max {vals.max()}")
        thin = [c for c, n in per_chap.items() if n < 10]
        if thin:
            print(f"  chapter dengan < 10 embedding: {thin}")
            print("  Cek folder crop-nya — bisa jadi face detector gagal di gaya "
                  "gambar chapter itu.")

    print("\n─── 5. Uji kewarasan similarity ───")
    if len(embs) < 20:
        print("terlalu sedikit data untuk diuji.")
    else:
        rng = np.random.default_rng(0)
        # Sengaja TIDAK memakai "panel sama = orang sama": di manhwa satu
        # panel sering berisi dua orang berbeda, jadi asumsi itu salah.
        # Yang dipakai: similarity ke tetangga TERDEKAT. Kalau embedding
        # membawa sinyal identitas, tiap crop harus punya setidaknya satu
        # kembaran yang jauh lebih mirip daripada pasangan acak.
        sample = embs if len(embs) <= 4000 else embs[rng.choice(len(embs), 4000, replace=False)]
        sims = sample @ sample.T
        np.fill_diagonal(sims, -np.inf)
        nn = sims.max(axis=1)

        iu = np.triu_indices(len(sample), k=1)
        allp = sims[iu]
        allp = allp[np.isfinite(allp)]

        print(f"  tetangga terdekat : mean {nn.mean():.3f}  "
              f"p10 {np.percentile(nn,10):.3f}  p90 {np.percentile(nn,90):.3f}")
        print(f"  semua pasangan    : mean {allp.mean():.3f}  "
              f"p95 {np.percentile(allp,95):.3f}  p99 {np.percentile(allp,99):.3f}")
        gap = nn.mean() - allp.mean()
        print(f"  selisih           : {gap:+.3f}")

        # Selisih positif saja TIDAK membuktikan apa-apa: di dimensi tinggi
        # dengan sampel sedikit, tetangga terdekat dari vektor acak pun
        # tampak jauh lebih mirip daripada rata-rata. Jadi bangun null pada
        # N dan D yang sama, lalu tanya pertanyaan yang benar-benar berarti:
        # berapa banyak crop yang punya kembaran LEBIH MIRIP daripada yang
        # bisa dihasilkan kebetulan? Kalau embedding membawa identitas,
        # crop orang yang sama harus jauh melewati batas itu.
        null = rng.normal(size=sample.shape).astype(np.float32)
        null /= np.linalg.norm(null, axis=1, keepdims=True)
        nsims = null @ null.T
        np.fill_diagonal(nsims, -np.inf)
        null_nn = nsims.max(axis=1)
        ceiling = float(np.percentile(null_nn, 99))
        frac = float((nn > ceiling).mean())

        print(f"  batas kebetulan (p99 tetangga terdekat acak): {ceiling:.3f}")
        print(f"  crop yang melewatinya : {frac*100:.1f}%")
        if frac < 0.10:
            problems.append(
                f"Hanya {frac*100:.1f}% crop punya kembaran yang lebih mirip "
                f"daripada kebetulan (batas {ceiling:.3f}). Embedding tidak "
                f"membawa sinyal identitas — cek model dan crop.")
        else:
            print("  embedding membawa sinyal identitas.")
        print("\n  Catatan: 'semua pasangan' ikut berisi pasangan orang-sama, jadi")
        print("  p95/p99-nya BUKAN batas orang-beda dan tidak boleh dipakai sebagai")
        print("  ambang. Ukuran keterpisahan yang benar ada di pass 2, setelah")
        print("  cluster dinamai.")

    print("\n" + "=" * 58)
    if problems:
        print("MASALAH DITEMUKAN — jangan lanjut ke 60 chapter:")
        for p in problems:
            print(f"  - {p}")
        sys.exit(1)
    print("Semua pemeriksaan lolos.")
    print("Ini memastikan file-nya utuh dan embedding-nya bermakna.")
    print("Ini TIDAK memastikan clustering akan benar — itu baru terlihat di pass 2.")


if __name__ == "__main__":
    main()
