"""
pass3_match.py — cocokkan wajah NOISE (tidak masuk cluster) ke identitas yang sudah ada
(nama manual + ID anon_) memakai embedding pass1. Juga dipakai nanti untuk chapter baru.

Cara kerja: embedding dipusatkan (dikurangi rata-rata) lalu dinormalkan, sama seperti pass2.
Skor sebuah identitas = rata-rata 3 kemiripan cosine tertinggi ke wajah identitas itu.
Wajah diberi identitas terbaik HANYA kalau skornya >= ambang DAN unggul >= margin dari identitas kedua.

Ambang dipilih dari UJI tanpa label baru (leave-cluster-out): setiap wajah bernama ditebak tanpa
melihat cluster asalnya sendiri. Kalau identitasnya hanya punya 1 cluster, jawaban benarnya tidak
tersedia -> satu-satunya jawaban benar adalah TIDAK menebak. Ini meniru wajah noise yang mungkin
milik orang yang belum dikenal.

  python pass3_match.py                       # uji + pilih ambang + tulis names_p3.json
  python pass3_match.py --embed both          # coba gabungan wajah + badan
  python apply_names.py --names output/pass2/names_p3.json --vlm output_vlm_text/vlm_results.jsonl
"""
import argparse, csv, json, warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--pass1", default="output/pass1")
ap.add_argument("--clusters", default="output/pass2/clusters.json")
ap.add_argument("--names", default="output/pass2/names_auto.json", help="hasil auto_ids.py (atau names.json)")
ap.add_argument("--out", default="output/pass2/names_p3.json")
ap.add_argument("--embed", choices=["face", "body", "both"], default="face")
ap.add_argument("--topk", type=int, default=3)
ap.add_argument("--margin", type=float, default=0.05)
ap.add_argument("--target-precision", type=float, default=0.95)
ap.add_argument("--dialog-dir", default="output_speaker", help="untuk menghitung berapa dialog yang terselamatkan")
a = ap.parse_args()

P1 = Path(a.pass1)
def load(name):
    X = np.load(P1 / name).astype(np.float32)
    X = X - X[np.linalg.norm(X, axis=1) > 0].mean(0)            # pemusatan seperti pass2
    n = np.linalg.norm(X, axis=1, keepdims=True); n[n == 0] = 1
    return X / n
if a.embed == "face":
    X = load("embeddings.npy")
elif a.embed == "body":
    X = load("body_embeddings.npy")
else:
    X = np.hstack([load("embeddings.npy"), load("body_embeddings.npy")]) / np.sqrt(2)
N = len(X)

cl = json.loads(Path(a.clusters).read_text(encoding="utf-8"))
row2c = {}
for i, c in enumerate(cl["clusters"]):
    for r in c.get("all_rows", c["rows"]):
        row2c[int(r)] = c.get("id", i)
nm = json.loads(Path(a.names).read_text(encoding="utf-8"))
cn = {str(k): v for k, v in nm.get("cluster_names", {}).items() if v}
rn = {int(k): v for k, v in nm.get("row_names", {}).items() if v}
excl = {int(r) for r in nm.get("excluded_rows", [])}
if max(list(row2c) + list(rn) + [0]) >= N:
    raise SystemExit(f"Jumlah embedding ({N}) tidak cocok dengan nomor baris di clusters/names.")

def name_of(r):
    if r in excl:
        return None
    return rn.get(r) or cn.get(str(row2c.get(r)))
names = [name_of(r) for r in range(N)]
lab = [r for r in range(N) if names[r]]
noise = [r for r in range(N) if r not in row2c and r not in excl and not names[r]]
ids = sorted({names[r] for r in lab})
print(f"{N} wajah | bernama {len(lab)} ({len(ids)} identitas) | noise tanpa nama {len(noise)} | embedding: {a.embed}")

lab_arr = np.array(lab)
lab_cl = np.array([row2c.get(r, -1) if row2c.get(r) is not None else -1 for r in lab])
id_idx = {i: np.where(np.array([names[r] == i for r in lab]))[0] for i in ids}


def score(qrows, exclude_cluster=False):
    """skor setiap identitas untuk setiap wajah query -> list (best_id, s1, s2). Tervektorisasi."""
    qrows = np.array(qrows)
    S = X[qrows] @ X[lab_arr].T
    if exclude_cluster:                          # jangan lihat wajah dari cluster asal query
        q_cl = np.array([row2c.get(int(r), -1) for r in qrows])
        for c in set(q_cl.tolist()) - {-1}:
            S[np.ix_(np.where(q_cl == c)[0], np.where(lab_cl == c)[0])] = -np.inf
    sc = np.full((len(qrows), len(ids)), -1.0, dtype=np.float32)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for j, i in enumerate(ids):
            sub = S[:, id_idx[i]]
            k = min(a.topk, sub.shape[1])
            top = np.sort(sub, axis=1)[:, -k:]
            top = np.where(np.isfinite(top), top, np.nan)
            m = np.nanmean(top, axis=1)
            sc[:, j] = np.where(np.isnan(m), -1.0, m)
    order = np.argsort(-sc, axis=1)
    out = []
    for qi in range(len(qrows)):
        b1 = order[qi, 0]
        s2 = sc[qi, order[qi, 1]] if len(ids) > 1 else -1.0
        out.append((ids[b1] if sc[qi, b1] > -1 else None, float(sc[qi, b1]), float(s2)))
    return out


# ─── uji leave-cluster-out pada wajah bernama yang punya cluster ───
test = [r for r in lab if r in row2c]
pred = score(test, exclude_cluster=True)
print("\nUJI (tebak wajah bernama tanpa melihat cluster asalnya):")
print(f"{'ambang':>7}{'ditebak':>9}{'benar':>7}{'presisi':>9}{'cakupan':>9}")
best_t = None
for t in np.round(np.arange(0.10, 0.951, 0.01), 2):          # dicari halus, dicetak tiap 0.05
    ok = [(names[r], i) for r, (i, s1, s2) in zip(test, pred) if s1 >= t and s1 - s2 >= a.margin]
    tp = sum(1 for truth, i in ok if truth == i)
    prec = tp / len(ok) if ok else 0
    pick = best_t is None and ok and prec >= a.target_precision
    if pick:
        best_t = float(t)
    if pick or abs(t * 20 - round(t * 20)) < 1e-6:
        print(f"{t:>7.2f}{len(ok):>9}{tp:>7}{prec:>9.0%}{len(ok) / len(test):>9.0%}" + ("   <- dipakai" if pick else ""))
if best_t is None:
    raise SystemExit(f"\nTidak ada ambang dengan presisi >= {a.target_precision:.0%}. Pass 3 tidak aman dengan embedding '{a.embed}'"
                     " (coba --embed both / body, atau turunkan --target-precision dengan sadar risikonya).")
print(f"-> ambang dipakai: {best_t:.2f} (presisi uji pertama yang >= {a.target_precision:.0%})")
wrong = Counter((names[r], i) for r, (i, s1, s2) in zip(test, pred)
                if s1 >= best_t and s1 - s2 >= a.margin and names[r] != i)
if wrong:
    print("  salah tebak terbanyak (asli -> tebakan):", ", ".join(f"{x}->{y} {k}" for (x, y), k in wrong.most_common(6)))

# ─── terapkan ke noise ───
res = score(noise)
assign = {r: i for r, (i, s1, s2) in zip(noise, res) if s1 >= best_t and s1 - s2 >= a.margin}
out = dict(nm)
out["row_names"] = {**{str(k): v for k, v in nm.get("row_names", {}).items()}, **{str(r): i for r, i in assign.items()}}
out["pass3"] = {"threshold": best_t, "margin": a.margin, "embed": a.embed, "assigned": len(assign)}
Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
with open(Path(a.out).with_name("pass3_assignments.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f); w.writerow(["row", "identitas", "skor", "skor_kedua"])
    for r, (i, s1, s2) in zip(noise, res):
        if r in assign:
            w.writerow([r, i, round(s1, 3), round(s2, 3)])
print(f"\nNoise diberi identitas: {len(assign)}/{len(noise)} wajah")
print("  per identitas:", ", ".join(f"{k} {v}" for k, v in Counter(assign.values()).most_common(12)))

dd = Path(a.dialog_dir)
if dd.exists():
    got = Counter()
    for jf in dd.glob("ch*.json"):
        for p in json.loads(jf.read_text(encoding="utf-8"))["panels"]:
            for b in p["bubbles"]:
                if b["class"] == "dialog_bubble" and (b.get("text") or "").strip() and b.get("speaker_row") in assign:
                    got[assign[b["speaker_row"]]] += 1
    print(f"  dialog bubble yang pembicaranya wajah-wajah ini: {sum(got.values())} (label Magi; setelah VLM bisa beda)")
print(f"-> {a.out}\nBerikutnya: python apply_names.py --names {a.out} --vlm output_vlm_text/vlm_results.jsonl")
