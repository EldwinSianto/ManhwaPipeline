"""
weak_assoc.py — label asosiasi otomatis ("kotak mana yang bicara") dari label pembicara manual + kemiripan kotak ke galeri.

Pembicara tiap balon sudah diketahui (label manual), jadi yang dicari hanya: kotak mana di potongan itu yang paling mirip
tokoh tersebut di characters/galeri (embedding embed_boxes.py, rata-rata 3 kemiripan tertinggi). Kotak dipilih kalau
  skor tokoh >= T, unggul >= M dari kotak lain, dan tokoh itu juga identitas terbaik kotak tsb (selisih <= D).
Null (pembicara tidak di kotak mana pun) kalau setiap kotak jelas tokoh lain (identitas lain unggul >= MN, skornya >= T).

  python weak_assoc.py --eval     # ketepatan di ch006-060 vs nama cluster (galeri dari chapter yang sama dikeluarkan)
  python weak_assoc.py            # tulis kolom target_weak ke assoc_data/{train,test}.jsonl
Ambang bawaan dipilih dari uji ch006-060 (2026-10-31): kotak presisi 96,3% / dapat label 89%; null presisi 93,3% / 59%.
"""
import argparse, json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

D_ = Path("assoc_data")
ap = argparse.ArgumentParser()
ap.add_argument("--eval", action="store_true")
ap.add_argument("--T", type=float, default=0.6, help="skor minimal tokoh di kotak yang dipilih")
ap.add_argument("--M", type=float, default=0.0, help="unggul minimal dari kotak kedua")
ap.add_argument("--D", type=float, default=0.03, help="tokoh harus identitas terbaik kotak itu (toleransi D)")
ap.add_argument("--TN", type=float, default=0.6, help="null: setiap kotak skor identitas lain >= TN ...")
ap.add_argument("--MN", type=float, default=0.3, help="... dan unggul >= MN dari tokoh pembicara")
ap.add_argument("--topk", type=int, default=3)
a = ap.parse_args()


def norm(x):
    n = np.linalg.norm(x, axis=1, keepdims=True); n[n == 0] = 1
    return x / n


E = np.load(D_ / "box_emb.npy"); G = np.load(D_ / "gal_emb.npy")
mu = E.mean(0)
E, G = norm(E - mu), norm(G - mu)
key = {tuple(k): n for n, k in enumerate(json.load(open(D_ / "box_index.json", encoding="utf-8")))}
gidx = json.load(open(D_ / "gal_index.json", encoding="utf-8"))
IDS = sorted({g[0] for g in gidx})
gname = np.array([IDS.index(g[0]) for g in gidx]); gch = np.array([g[1] for g in gidx])


def box_scores(ch, rows_e, excl):
    """skor identitas [n, |IDS|] untuk baris embedding kotak di chapter ch; excl = galeri chapter ch tidak dipakai."""
    S = E[rows_e] @ G.T
    if excl:
        S[:, gch == ch] = -np.inf
    out = np.full((len(rows_e), len(IDS)), -1.0, dtype=np.float32)
    for z in range(len(IDS)):
        sub = S[:, gname == z]
        sub = sub[:, np.isfinite(sub[0])] if len(sub) else sub
        if sub.shape[1] == 0:
            continue
        k = min(a.topk, sub.shape[1])
        out[:, z] = np.sort(sub, axis=1)[:, -k:].mean(1)
    return out


def row_scores(r, excl):
    """skor per kandidat (kotak gabungan = maks atas kotak MAGI asalnya)."""
    res = []
    for orig in r["orig"]:
        ks = [key[(r["chapter"], j, i)] for j, i in orig if (r["chapter"], j, i) in key]
        res.append(box_scores(r["chapter"], ks, excl).max(0) if ks else np.full(len(IDS), -1.0, dtype=np.float32))
    return np.array(res).reshape(-1, len(IDS))


def decide(S, y):
    if y in ("Narration", "SFX"):
        return -1
    if y not in IDS or not len(S):
        return None
    z = IDS.index(y)
    sy = S[:, z]
    o = np.argsort(-sy)
    n = int(o[0])
    second = sy[o[1]] if len(o) > 1 else -1.0
    if sy[n] >= a.T and sy[n] - second >= a.M and sy[n] >= S[n].max() - a.D:
        return n
    other = np.delete(S, z, axis=1).max(1)
    if all(other[k] >= a.TN and other[k] - sy[k] >= a.MN for k in range(len(S))):
        return -1
    return None


rows = {s: [json.loads(l) for l in open(D_ / f"{s}.jsonl", encoding="utf-8")] for s in ("train", "test")}
assert "orig" in rows["train"][0], "jalankan ulang prepare_assoc.py (kolom orig belum ada)"

if a.eval:
    ev = [r for s in rows.values() for r in s if r["chapter"] <= "ch060" and r["target"] is not None and r["boxes"]
          and r["speaker"] in IDS]
    dec = [(decide(row_scores(r, True), r["speaker"]), r) for r in ev]
    print(f"{len(ev)} balon ch006-060 (pembicara ada di galeri, ada kotak, target cluster diketahui); "
          f"galeri chapter yang sama tidak dipakai | T {a.T} M {a.M} D {a.D} TN {a.TN} MN {a.MN}")
    for name, sel in [("semua", lambda r: True), ("1 kotak", lambda r: len(r["boxes"]) == 1),
                      ("2 kotak", lambda r: len(r["boxes"]) == 2), (">=3 kotak", lambda r: len(r["boxes"]) >= 3)]:
        xs = [(p, r["target"]) for p, r in dec if sel(r)]
        b = [(p, t) for p, t in xs if p is not None and p >= 0]
        nl = [(p, t) for p, t in xs if p is not None and p < 0]
        nb, nn = sum(t >= 0 for _, t in xs), sum(t < 0 for _, t in xs)
        print(f"  {name:9s} kotak: presisi {sum(p == t for p, t in b) / max(1, len(b)):.1%}, "
              f"dapat label {sum(p == t for p, t in b)}/{nb} | null: presisi {sum(p == t for p, t in nl) / max(1, len(nl)):.1%}, "
              f"dapat label {sum(p == t for p, t in nl)}/{nn}")
    raise SystemExit

for s, rs in rows.items():
    st = Counter()
    for r in rs:
        w = decide(row_scores(r, False), r["speaker"])
        r["target_weak"] = w
        if r["target"] is None and r["boxes"]:
            st["kosong" if w is None else "null" if w < 0 else "kotak"] += 1
    with open(D_ / f"{s}.jsonl", "w", encoding="utf-8") as f:
        for r in rs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(s, "balon tanpa target cluster (ada kotak):", dict(st))
