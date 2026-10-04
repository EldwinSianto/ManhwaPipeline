"""
pass2_cluster.py — clustering global atas embedding wajah pass 1, lalu
buat halaman tinjau (review.html) untuk menamai cluster.

Kalau pass1_augment.py sudah dijalankan (ada body_embeddings.npy dan
magi_labels.json), script ini juga menghitung SARAN PENGGABUNGAN:
cluster wajah yang kemungkinan orang yang sama, berdasarkan

  - tautan magi   : dua crop di halaman yang sama diberi label sama oleh magi
  - tautan badan  : dua crop di chapter yang sama dengan badan (baju) sangat
                    mirip DAN wajah cukup mirip

dan juga VETO: dua cluster yang crop-nya muncul di halaman yang sama dengan
label magi berbeda kemungkinan dua orang berbeda.

Ambang badan dikalibrasi dari datamu sendiri tanpa label buatan: pasangan
di halaman yang sama dengan label magi BERBEDA adalah dua orang di satu
adegan (sering teman sekelas berseragam sama) — kasus paling berbahaya.
Ambang dipasang supaya hanya sebagian kecil pasangan seperti itu lolos.

Saran TIDAK pernah digabung otomatis; semuanya diputuskan di review.html.

Alur kerja:
  1. python pass2_cluster.py --pass1 output\\pass1 --out output\\pass2
  2. buka output\\pass2\\review.html, namai cluster, terima/tolak saran
  3. "Unduh names.json" -> simpan ke output\\pass2\\names.json
  4. jalankan ulang langkah 1 kapan saja: nama, crop yang dikeluarkan, dan
     saran yang ditolak terbawa (lewat names.json dan juga penyimpanan
     browser, keduanya per crop, bukan per nomor cluster)
"""

import argparse
import json
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def unit_rows(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


def geometry(x, rng, max_n=3000):
    s = x if len(x) <= max_n else x[rng.choice(len(x), max_n, replace=False)]
    sims = s @ s.T
    np.fill_diagonal(sims, -np.inf)
    nn = sims.max(axis=1)
    allp = sims[np.triu_indices(len(s), k=1)]
    return {"pair_mean": float(allp.mean()), "pair_p95": float(np.percentile(allp, 95)),
            "nn_mean": float(nn.mean()), "nn_p10": float(np.percentile(nn, 10))}


def load_prev(path: Path):
    if not path.exists():
        return {}, set(), set()
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"PERINGATAN: names.json tidak terbaca ({e}), diabaikan.")
        return {}, set(), set()
    row_names = {int(k): v for k, v in d.get("row_names", {}).items() if v}
    excluded = {int(r) for r in d.get("excluded_rows", [])}
    rejected = {f"{min(a, b)}-{max(a, b)}" for a, b in d.get("rejected_links", [])}
    return row_names, excluded, rejected


def load_link_inputs(p1: Path, N: int):
    bp, mp = p1 / "body_embeddings.npy", p1 / "magi_labels.json"
    if not (bp.exists() and mp.exists()):
        return None
    B = np.load(bp).astype(np.float32)
    if len(B) != N:
        print(f"PERINGATAN: body_embeddings.npy ({len(B)}) tidak sejajar dengan "
              f"embeddings.npy ({N}); saran penggabungan dimatikan.")
        return None
    m = json.loads(mp.read_text(encoding="utf-8"))
    has_body = np.array(m.get("has_body", [True] * N), dtype=bool)
    magi = [(x.get("page_key"), x.get("magi_label")) for x in m["rows"]]
    return B, has_body, magi


def compute_links(X, labels, rows, B, has_body, magi, args):
    """
    Kembalikan (bukti per pasangan cluster, jumlah pasangan dalam-cluster yang
    dianggap magi orang berbeda, ringkasan kalibrasi).
    """
    N = len(X)
    Bc = unit_rows(B - B[has_body].mean(axis=0, keepdims=True))
    Bc[~has_body] = 0.0

    by_page = defaultdict(list)
    for i, (pk, lab) in enumerate(magi):
        if pk is not None and lab is not None and has_body[i]:
            by_page[pk].append((i, lab))

    # ── Kalibrasi dari label magi di halaman yang sama ──
    pos_f, pos_b, neg_f, neg_b = [], [], [], []
    for items in by_page.values():
        for a in range(len(items)):
            i, li = items[a]
            for b in range(a + 1, len(items)):
                j, lj = items[b]
                f, bb = float(X[i] @ X[j]), float(Bc[i] @ Bc[j])
                (pos_f if li == lj else neg_f).append(f)
                (pos_b if li == lj else neg_b).append(bb)
    pos_f, pos_b, neg_f, neg_b = map(np.array, (pos_f, pos_b, neg_f, neg_b))

    calib = {"n_pos": len(pos_b), "n_neg": len(neg_b)}
    if args.body_thresh is not None:
        tau_b = args.body_thresh
        calib["body_src"] = "manual"
    elif len(neg_b) >= 50:
        tau_b = float(np.percentile(neg_b, 100 - args.body_leak))
        calib["body_src"] = f"p{100 - args.body_leak:g} pasangan beda-orang"
    else:
        tau_b = 0.6
        calib["body_src"] = "default (data kalibrasi kurang)"
    if args.face_gate is not None:
        tau_f = args.face_gate
        calib["face_src"] = "manual"
    elif len(pos_f) >= 50:
        tau_f = float(np.percentile(pos_f, 10))
        calib["face_src"] = "p10 pasangan orang-sama"
    else:
        tau_f = 0.3
        calib["face_src"] = "default (data kalibrasi kurang)"
    calib["tau_body"], calib["tau_face"] = tau_b, tau_f
    if len(pos_b):
        calib["pos_pass"] = float(((pos_b >= tau_b) & (pos_f >= tau_f)).mean())
    if len(neg_b):
        calib["neg_pass"] = float(((neg_b >= tau_b) & (neg_f >= tau_f)).mean())

    ev = defaultdict(lambda: {"magi": 0, "body": 0, "cannot": 0})
    mixed, within = Counter(), Counter()

    def key(a, b):
        return (a, b) if a < b else (b, a)

    same_page_diff = set()
    for items in by_page.values():
        for a in range(len(items)):
            i, li = items[a]
            for b in range(a + 1, len(items)):
                j, lj = items[b]
                ci, cj = int(labels[i]), int(labels[j])
                if li != lj:
                    same_page_diff.add(key(i, j))
                if ci < 0 or cj < 0:
                    continue
                if ci == cj:
                    within[ci] += 1
                if li == lj and ci != cj:
                    ev[key(ci, cj)]["magi"] += 1
                elif li != lj:
                    if ci == cj:
                        mixed[ci] += 1
                    else:
                        ev[key(ci, cj)]["cannot"] += 1

    by_chap = defaultdict(list)
    for i, r in enumerate(rows):
        if labels[i] >= 0 and has_body[i]:
            by_chap[r["chapter"]].append(i)
    for idx in by_chap.values():
        if len(idx) < 2:
            continue
        idx = np.array(idx)
        F = X[idx] @ X[idx].T
        Bm = Bc[idx] @ Bc[idx].T
        L = labels[idx]
        iu = np.triu_indices(len(idx), k=1)
        m = (L[iu[0]] != L[iu[1]]) & (Bm[iu] >= tau_b) & (F[iu] >= tau_f)
        for a, b in zip(iu[0][m], iu[1][m]):
            i, j = int(idx[a]), int(idx[b])
            if key(i, j) in same_page_diff:
                continue   # magi bilang dua orang berbeda di adegan ini
            ev[key(int(L[a]), int(L[b]))]["body"] += 1

    return ev, mixed, within, calib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pass1", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-center", action="store_true",
                    help="matikan centering embedding wajah (default aktif)")
    ap.add_argument("--min-cluster-size", type=int, default=4)
    ap.add_argument("--min-samples", type=int, default=2)
    ap.add_argument("--max-thumbs", type=int, default=60)
    ap.add_argument("--no-links", action="store_true",
                    help="jangan hitung saran penggabungan walau data augment ada")
    ap.add_argument("--body-leak", type=float, default=5.0,
                    help="persen pasangan BEDA-orang di halaman sama yang boleh lolos "
                         "ambang badan. Lebih kecil = lebih ketat = saran lebih sedikit "
                         "tapi lebih bisa dipercaya.")
    ap.add_argument("--body-thresh", type=float, default=None,
                    help="ambang kemiripan badan manual (menggantikan kalibrasi)")
    ap.add_argument("--face-gate", type=float, default=None,
                    help="kemiripan wajah minimum untuk tautan badan (menggantikan kalibrasi)")
    ap.add_argument("--magi-negative", action="store_true",
                    help="pakai label 'beda orang' dari magi (veto saran + tanda 'Periksa'). "
                         "MATI secara default: diuji pada ch006-ch060, tanda ini jatuh di "
                         "6 dari 8 cluster yang terverifikasi bersih secara visual.")
    ap.add_argument("--mixed-rate", type=float, default=0.30,
                    help="proporsi minimum pasangan halaman-sama di dalam satu cluster yang "
                         "dianggap magi beda orang, agar cluster diberi tanda 'Periksa'")
    ap.add_argument("--min-links", type=int, default=2,
                    help="bukti minimum (tautan magi + badan) agar saran ditampilkan")
    args = ap.parse_args()

    p1, out = Path(args.pass1), Path(args.out)
    for p in (p1 / "embeddings.npy", p1 / "index.json"):
        if not p.exists():
            sys.exit(f"Tidak ada: {p}. Jalankan pass1_collect.py dulu.")
    out.mkdir(parents=True, exist_ok=True)

    try:
        from sklearn.cluster import HDBSCAN
    except ImportError:
        sys.exit("Butuh scikit-learn >= 1.3: pip install -U scikit-learn")

    embs = unit_rows(np.load(p1 / "embeddings.npy").astype(np.float32))
    rows = json.loads((p1 / "index.json").read_text(encoding="utf-8"))["rows"]
    if len(rows) != len(embs):
        sys.exit("index.json dan embeddings.npy tidak sinkron. Jalankan verify_pass1.py.")
    N = len(embs)
    rng = np.random.default_rng(0)

    centered = unit_rows(embs - embs.mean(axis=0, keepdims=True))
    g_raw, g_cen = geometry(embs, rng), geometry(centered, rng)
    print(f"{N} embedding dari {len({r['chapter'] for r in rows})} chapter\n")
    print("─── Geometri ruang embedding wajah ───")
    print(f'{"":<28}{"mentah":>10}{"centered":>11}')
    for k, label in [("pair_mean", "pasangan acak, rata-rata"), ("pair_p95", "pasangan acak, p95"),
                     ("nn_mean", "tetangga terdekat, rata-rata"), ("nn_p10", "tetangga terdekat, p10")]:
        print(f"{label:<28}{g_raw[k]:>10.3f}{g_cen[k]:>11.3f}")

    use_center = not args.no_center
    X = centered if use_center else embs
    print(f"\nClustering memakai ruang: {'centered' if use_center else 'mentah'}")

    t0 = time.time()
    D = np.sqrt(np.clip(2.0 - 2.0 * (X @ X.T), 0.0, None)).astype(np.float64)
    kw = dict(min_cluster_size=args.min_cluster_size, min_samples=args.min_samples,
              metric="precomputed")
    try:
        model = HDBSCAN(copy=True, **kw)
    except TypeError:
        model = HDBSCAN(**kw)
    raw_labels = model.fit_predict(D)
    del D
    print(f"HDBSCAN selesai dalam {time.time() - t0:.1f} detik")

    # ── Susun cluster, urut dari terbesar; relabel supaya id = urutan ──
    tmp = []
    for cid in sorted(set(raw_labels) - {-1}):
        members = np.where(raw_labels == cid)[0]
        c = X[members].mean(axis=0)
        c /= np.linalg.norm(c)
        sims = X[members] @ c
        order = np.argsort(-sims)
        tmp.append((members[order], sims[order], c))
    tmp.sort(key=lambda t: -len(t[0]))
    labels = np.full(N, -1, dtype=np.int64)
    clusters, cents = [], []
    for new_id, (members, sims, c) in enumerate(tmp):
        labels[members] = new_id
        clusters.append({"id": new_id, "rows": [int(i) for i in members],
                         "sims": [round(float(s), 3) for s in sims],
                         "chapters": sorted({rows[i]["chapter"] for i in members})})
        cents.append(c)
    C = np.array(cents) if cents else np.zeros((0, X.shape[1]))
    noise = [int(i) for i in np.where(labels == -1)[0]]

    prev_names, prev_excl, prev_rej = load_prev(out / "names.json")
    for c in clusters:
        votes = Counter(prev_names[r] for r in c["rows"] if r in prev_names)
        c["name"] = votes.most_common(1)[0][0] if votes else ""

    # ── Saran penggabungan ──
    link_in = None if args.no_links else load_link_inputs(p1, N)
    n_sug = n_veto = 0
    if link_in is not None:
        B, has_body, magi = link_in
        ev, mixed, within, calib = compute_links(X, labels, rows, B, has_body, magi, args)

        print("\n─── Kalibrasi tautan (dari label magi, tanpa label buatanmu) ───")
        print(f"pasangan di halaman sama: {calib['n_pos']} orang-sama, "
              f"{calib['n_neg']} beda-orang (menurut magi)")
        print(f"ambang badan : {calib['tau_body']:.3f}  ({calib['body_src']})")
        print(f"gerbang wajah: {calib['tau_face']:.3f}  ({calib['face_src']})")
        if "pos_pass" in calib:
            print(f"lolos kedua syarat: {calib['pos_pass'] * 100:.1f}% pasangan orang-sama, "
                  f"{calib.get('neg_pass', 0) * 100:.1f}% pasangan beda-orang")
        if calib.get("pos_pass", 1) < 0.15:
            print("  Tautan badan hanya menangkap sedikit pasangan orang-sama. Saran akan")
            print("  jarang; sebagian besar bukti datang dari tautan magi.")

        per = defaultdict(list)
        for (a, b), e in ev.items():
            support = e["magi"] + e["body"]
            if support < args.min_links:
                continue
            if args.magi_negative and e["cannot"] > 0 and e["cannot"] >= 0.25 * support:
                n_veto += 1
                continue
            score = 2 * e["magi"] + e["body"]
            fs = round(float(C[a] @ C[b]), 3)
            per[a].append({"to": b, "magi": e["magi"], "body": e["body"],
                           "cannot": e["cannot"], "fsim": fs, "score": score})
            per[b].append({"to": a, "magi": e["magi"], "body": e["body"],
                           "cannot": e["cannot"], "fsim": fs, "score": score})
            n_sug += 1
        for c in clusters:
            c["suggest"] = sorted(per.get(c["id"], []), key=lambda s: -s["score"])[:4]
            m_, w_ = int(mixed.get(c["id"], 0)), int(within.get(c["id"], 0))
            c["mixed"], c["within"] = m_, w_
            c["mixed_rate"] = round(m_ / w_, 3) if w_ else 0.0
            # Jumlah mentah bias ke cluster besar: cluster 353 crop pasti
            # mengumpulkan beberapa pasangan salah-label dari magi walau bersih.
            c["flag"] = bool(args.magi_negative and m_ >= 2 and w_
                             and m_ / w_ >= args.mixed_rate)

        print(f"\nsaran penggabungan: {n_sug} pasangan cluster"
              + (f" ({n_veto} dibatalkan karena bukti 'beda orang' dari magi)"
                 if args.magi_negative else ""))
        if args.magi_negative:
            flag = sum(1 for c in clusters if c["flag"])
            print(f"cluster yang mungkin tercampur (menurut magi): {flag} "
                  f"(>= {args.mixed_rate * 100:.0f}% pasangan halaman-sama dianggap beda orang)")
        else:
            print("label 'beda orang' dari magi: tidak dipakai (tidak andal di data ini; "
                  "aktifkan dengan --magi-negative)")

        # ── Evaluasi dengan nama buatanmu, kalau ada ──
        named = {c["id"]: c["name"] for c in clusters if c["name"]}
        if len(named) >= 4:
            pairs = {(min(c["id"], s["to"]), max(c["id"], s["to"]))
                     for c in clusters for s in c["suggest"]}
            judged = [(a, b) for a, b in pairs if a in named and b in named]
            if judged:
                ok = sum(1 for a, b in judged if named[a] == named[b])
                print("\n─── Evaluasi saran terhadap names.json ───")
                print(f"saran yang kedua cluster-nya sudah bernama: {len(judged)}")
                print(f"benar (nama sama)                         : {ok} "
                      f"({ok / len(judged) * 100:.0f}%)")
                same_name = [(a, b) for a in named for b in named
                             if a < b and named[a] == named[b]]
                if same_name:
                    hit = sum(1 for p in same_name if p in pairs)
                    print(f"pasangan bernama sama yang tersarankan    : {hit}/{len(same_name)}")
            if prev_rej:
                print(f"saran yang pernah kamu tolak             : {len(prev_rej)}")
    else:
        for c in clusters:
            c["suggest"], c["mixed"], c["within"], c["mixed_rate"], c["flag"] = [], 0, 0, 0.0, False
        if not args.no_links:
            print("\n(saran penggabungan dilewati: jalankan pass1_augment.py untuk mengaktifkan)")

    # ── Ringkasan ──
    sizes = [len(c["rows"]) for c in clusters]
    print("\n─── Hasil ───")
    print(f"cluster          : {len(clusters)}")
    print(f"crop ter-cluster : {N - len(noise)} ({(N - len(noise)) / N * 100:.1f}%)")
    print(f"noise            : {len(noise)} ({len(noise) / N * 100:.1f}%)")
    if sizes:
        print(f"ukuran cluster   : terbesar {max(sizes)}, median {int(np.median(sizes))}, "
              f"terkecil {min(sizes)}")
    carried = sum(1 for c in clusters if c["name"])
    if prev_names:
        print(f"nama terbawa dari names.json: {carried} cluster")

    (out / "clusters.json").write_text(json.dumps({
        "config": {"center": use_center, "min_cluster_size": args.min_cluster_size,
                   "min_samples": args.min_samples},
        "geometry": {"raw": g_raw, "centered": g_cen},
        "clusters": clusters, "noise": noise,
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    # ── Halaman tinjau ──
    try:
        crops_rel = Path(os.path.relpath(p1 / "crops", out))
    except ValueError:
        crops_rel = (p1 / "crops").resolve()

    def pick(c):
        n, m = len(c["rows"]), args.max_thumbs
        if n <= m:
            return c["rows"], c["sims"], None
        head = min(10, m // 4)
        return (c["rows"][:head] + c["rows"][-(m - head):],
                c["sims"][:head] + c["sims"][-(m - head):], head)

    view, thumbs = [], set()
    for c in clusters:
        r, sm, gap = pick(c)
        thumbs.update(r)
        far = float(np.percentile(c["sims"], 15)) if len(c["sims"]) > 3 else -9
        view.append({"id": c["id"], "rows": r, "sims": sm, "gap_after": gap,
                     "hidden": len(c["rows"]) - len(r), "far_sim": round(far, 3),
                     "total": len(c["rows"]), "all_rows": c["rows"],
                     "chapters": c["chapters"], "name": c["name"],
                     "suggest": c["suggest"], "mixed": c["mixed"],
                     "within": c["within"], "flag": c["flag"]})
    thumbs.update(noise[:300])
    meta = {str(i): {"c": rows[i]["chapter"], "p": rows[i]["panel"],
                     "src": rows[i].get("crop", "")} for i in thumbs}

    data = {"clusters": view, "noise": noise[:300], "noise_total": len(noise),
            "meta": meta, "crops_base": str(crops_rel).replace("\\", "/"),
            "excluded": sorted(prev_excl), "rejected": sorted(prev_rej),
            "row_names": {str(k): v for k, v in prev_names.items()},
            "n_rows": N, "stamp": time.strftime("%Y-%m-%d %H:%M")}

    page = out / "review.html"
    if page.exists():
        bak = out / f"review_sebelum_{time.strftime('%Y%m%d_%H%M%S')}.html"
        shutil.copy2(page, bak)
        print(f"\nreview.html lama dicadangkan -> {bak.name}")
    page.write_text(HTML_TEMPLATE.replace(
        "__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")),
        encoding="utf-8")

    print(f"\nclusters.json -> {(out / 'clusters.json').resolve()}")
    print(f"review.html   -> {page.resolve()}")


HTML_TEMPLATE = r"""<!doctype html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tinjau cluster karakter</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Gothic+A1:wght@400;600&display=swap" rel="stylesheet">
<style>
:root{
  --paper:#EEF0F2; --sheet:#FFFFFF; --ink:#16181B; --graphite:#5B6168;
  --rule:#D5D9DE; --npblue:#4AA8DB; --npblue-wash:#DCEFFA;
  --f:"Gothic A1","Malgun Gothic","Apple SD Gothic Neo",system-ui,sans-serif;
}
*{box-sizing:border-box}
html,body{margin:0;background:var(--paper);color:var(--ink);font-family:var(--f);font-size:15px;line-height:1.5}
header{position:sticky;top:0;z-index:5;background:var(--ink);color:#fff;display:flex;gap:20px;
  align-items:center;flex-wrap:wrap;padding:12px 24px}
header h1{font-size:17px;font-weight:600;margin:0}
.meter{display:flex;align-items:center;gap:10px;flex:1;min-width:220px}
.bar{flex:1;max-width:260px;height:6px;background:#3A3F45;border-radius:3px;overflow:hidden}
.bar i{display:block;height:100%;width:0;background:var(--npblue);transition:width .25s}
.meter span{font-size:13px;color:#C9CED4;white-space:nowrap}
header button{font:inherit;font-size:14px;font-weight:600;background:var(--npblue);color:var(--ink);
  border:0;border-radius:6px;padding:8px 16px;cursor:pointer}
button:focus-visible,input:focus-visible{outline:2px solid var(--npblue);outline-offset:2px}
.help{max-width:80ch;margin:20px 24px 4px;color:var(--graphite);font-size:14px}
main{padding:8px 24px 64px}
.cl{display:grid;grid-template-columns:230px 1fr;gap:12px 20px;background:var(--sheet);
  border:1px solid var(--rule);border-radius:10px;padding:16px;margin-top:14px;scroll-margin-top:80px}
.cl.flash{box-shadow:0 0 0 3px var(--npblue)}
.side{display:flex;flex-direction:column;gap:8px}
.count{font-size:26px;font-weight:600;line-height:1}
.count small{font-size:13px;font-weight:400;color:var(--graphite);margin-left:4px}
.chaps{font-size:13px;color:var(--graphite)}
.side input{font:inherit;font-size:15px;padding:8px 10px;border:1px solid var(--rule);border-radius:6px;
  background:var(--paper);width:100%}
.side input.named{background:var(--sheet);border-color:var(--ink)}
.dupe{font-size:12px;color:var(--graphite);min-height:16px}
.warn{font-size:13px;border-left:3px solid var(--npblue);padding:2px 0 2px 8px}
.strip{display:flex;flex-wrap:wrap;gap:6px;align-content:flex-start}
.crop{position:relative;height:96px;border:0;padding:0;background:#ddd;border-radius:4px;overflow:hidden;cursor:pointer}
.crop img{height:96px;width:auto;display:block;filter:grayscale(1)}
.crop .s{position:absolute;left:0;right:0;bottom:0;font-size:11px;color:#fff;background:rgba(22,24,27,.62);
  padding:1px 4px;text-align:right}
.crop.far{box-shadow:inset 0 -3px 0 var(--npblue)}
.crop.out img{opacity:.28}
.crop.out::after{content:"";position:absolute;inset:0;background:linear-gradient(to top right,transparent calc(50% - 1.5px),
  var(--npblue) calc(50% - 1.5px),var(--npblue) calc(50% + 1.5px),transparent calc(50% + 1.5px));background-color:rgba(220,239,250,.35)}
.more{font-size:13px;color:var(--graphite);align-self:center;padding:0 8px}
.sug{grid-column:2;display:flex;flex-direction:column;gap:8px;border-top:1px solid var(--rule);padding-top:10px}
.sug:empty{display:none}
.sug-item{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.mini{display:flex;gap:3px}
.mini img{height:48px;width:auto;border-radius:3px;filter:grayscale(1)}
.sug-text{font-size:13px;flex:1;min-width:200px}
.sug-text b{font-weight:600}
.sug-text span{color:var(--graphite)}
.btn{font:inherit;font-size:13px;padding:5px 11px;border:1px solid var(--rule);background:var(--paper);
  color:var(--ink);border-radius:6px;cursor:pointer}
.btn.primary{background:var(--ink);color:#fff;border-color:var(--ink)}
.btn:disabled{opacity:.45;cursor:default}
h2{font-size:17px;font-weight:600;margin:40px 0 4px}
.note{color:var(--graphite);font-size:14px;margin:0 0 8px;max-width:78ch}
.noise{background:var(--sheet);border:1px dashed var(--rule);border-radius:10px;padding:16px}
@media (max-width:720px){.cl{grid-template-columns:1fr}.sug{grid-column:auto}}
@media (prefers-reduced-motion:reduce){.bar i{transition:none}}
</style>
</head>
<body>
<header>
  <h1>Tinjau cluster karakter</h1>
  <div class="meter"><div class="bar"><i id="barfill"></i></div><span id="progress"></span></div>
  <button id="dl" type="button">Unduh names.json</button>
</header>
<p class="help">Tulis nama karakter di tiap cluster; nama sama di dua cluster berarti digabung. Klik crop yang bukan
orang itu untuk mengeluarkannya; crop bergaris biru paling jauh dari pusat, periksa itu dulu. Di bawah beberapa cluster
ada saran "mungkin orang yang sama" dari tautan magi dan kemiripan badan dalam satu chapter. Saran tidak pernah
digabung otomatis: bandingkan thumbnail-nya, lalu samakan nama atau tolak. Progres tersimpan otomatis di browser ini.</p>
<main id="app"></main>
<script>
const DATA = __DATA__;
const KEY = "pass2-review-rows:" + DATA.n_rows;
const byId = {}; DATA.clusters.forEach(c => byId[c.id] = c);
let excluded = new Set(DATA.excluded), rejected = new Set(DATA.rejected);
let baseRowNames = Object.assign({}, DATA.row_names);
try {
  const s = JSON.parse(localStorage.getItem(KEY) || "null");
  if (s) {
    Object.assign(baseRowNames, s.row_names || {});
    excluded = new Set(s.excluded || DATA.excluded);
    rejected = new Set(s.rejected || DATA.rejected);
  }
} catch (e) {}
const names = {};
DATA.clusters.forEach(c => {
  const cnt = {};
  c.all_rows.forEach(r => { const v = baseRowNames[r]; if (v) cnt[v] = (cnt[v] || 0) + 1; });
  let best = "", n = 0;
  for (const k in cnt) if (cnt[k] > n) { best = k; n = cnt[k]; }
  if (best) names[c.id] = best;
});
function rowNamesNow() {
  const out = Object.assign({}, baseRowNames);
  DATA.clusters.forEach(c => c.all_rows.forEach(r => {
    delete out[r];
    if (names[c.id] && !excluded.has(r)) out[r] = names[c.id];
  }));
  excluded.forEach(r => delete out[r]);
  return out;
}
function persist() {
  try { localStorage.setItem(KEY, JSON.stringify({row_names: rowNamesNow(),
        excluded: [...excluded], rejected: [...rejected]})); } catch (e) {}
}
const src = r => { const m = DATA.meta[r]; return m && m.src ? DATA.crops_base + "/" + m.src : ""; };
const pairKey = (a, b) => { const x = byId[a].all_rows[0], y = byId[b].all_rows[0]; return Math.min(x, y) + "-" + Math.max(x, y); };
const el = (t, cls, txt) => { const e = document.createElement(t); if (cls) e.className = cls; if (txt != null) e.textContent = txt; return e; };
const inputs = {}, sugBoxes = {}, dupes = {};

function cropEl(r, sim, far) {
  const b = el("button", "crop" + (far ? " far" : "") + (excluded.has(r) ? " out" : ""));
  b.type = "button";
  const m = DATA.meta[r] || {};
  b.title = (m.c || "") + " " + (m.p || "") + (sim != null ? "  sim " + sim : "");
  b.setAttribute("aria-pressed", excluded.has(r) ? "true" : "false");
  b.setAttribute("aria-label", "Crop " + (m.c || "") + " " + (m.p || "") + ", klik untuk mengeluarkan atau mengembalikan");
  const img = el("img"); img.loading = "lazy"; img.src = src(r); img.alt = ""; b.appendChild(img);
  if (sim != null) b.appendChild(el("span", "s", sim.toFixed(2)));
  b.onclick = () => {
    if (excluded.has(r)) excluded.delete(r); else excluded.add(r);
    b.classList.toggle("out"); b.setAttribute("aria-pressed", excluded.has(r) ? "true" : "false");
    persist();
  };
  return b;
}
function jump(id) {
  const s = document.getElementById("cl-" + id); if (!s) return;
  s.scrollIntoView({behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth"});
  s.classList.add("flash"); setTimeout(() => s.classList.remove("flash"), 1400);
}
function renderSuggestions(c) {
  const box = sugBoxes[c.id]; box.innerHTML = "";
  (c.suggest || []).forEach(s => {
    if (!byId[s.to] || rejected.has(pairKey(c.id, s.to))) return;
    const t = byId[s.to], item = el("div", "sug-item");
    const mini = el("div", "mini");
    t.rows.slice(0, 3).forEach(r => { const i = el("img"); i.loading = "lazy"; i.src = src(r); i.alt = ""; mini.appendChild(i); });
    const ev = [];
    if (s.magi) ev.push(s.magi + " tautan magi");
    if (s.body) ev.push(s.body + " tautan badan");
    const txt = el("div", "sug-text");
    const tn = names[t.id] ? " (" + names[t.id] + ")" : "";
    txt.innerHTML = "";
    txt.appendChild(el("b", null, "Mungkin sama dengan cluster " + t.total + " crop" + tn));
    txt.appendChild(document.createElement("br"));
    txt.appendChild(el("span", null, ev.join(", ") + ", kemiripan wajah pusat " + s.fsim.toFixed(2)));
    const see = el("button", "btn", "Lihat"); see.type = "button"; see.onclick = () => jump(t.id);
    const a = names[c.id], b = names[t.id];
    const same = el("button", "btn primary"); same.type = "button";
    if (a && b && a === b) { same.textContent = "Sudah sama"; same.disabled = true; }
    else if (a && b) { same.textContent = "Beda nama"; same.disabled = true; }
    else if (!a && !b) { same.textContent = "Namai salah satu dulu"; same.disabled = true; }
    else { same.textContent = "Samakan nama"; same.onclick = () => { names[a ? t.id : c.id] = a || b; persist(); refresh(); }; }
    const no = el("button", "btn", "Bukan"); no.type = "button";
    no.onclick = () => { rejected.add(pairKey(c.id, t.id)); persist(); refresh(); };
    item.append(mini, txt, see, same, no);
    box.appendChild(item);
  });
}
function render() {
  const app = document.getElementById("app");
  DATA.clusters.forEach(c => {
    const sec = el("section", "cl"); sec.id = "cl-" + c.id;
    const side = el("div", "side");
    const span = c.chapters.length > 2 ? c.chapters[0] + " sampai " + c.chapters[c.chapters.length - 1] : c.chapters.join(", ");
    const cnt = el("div", "count", String(c.total)); cnt.appendChild(el("small", null, "crop"));
    side.append(cnt, el("div", "chaps", c.chapters.length + " chapter: " + span));
    const inp = el("input"); inp.placeholder = "Nama karakter";
    inp.setAttribute("aria-label", "Nama untuk cluster dengan " + c.total + " crop");
    inp.oninput = () => {
      const v = inp.value.trim(); if (v) names[c.id] = v; else delete names[c.id];
      persist(); clearTimeout(inp._t); inp._t = setTimeout(() => refresh(inp), 250);
    };
    inputs[c.id] = inp;
    const dupe = el("div", "dupe"); dupes[c.id] = dupe;
    side.append(inp, dupe);
    if (c.flag) side.appendChild(el("div", "warn", "Periksa: dari " + c.within +
      " pasang crop di halaman yang sama, magi menganggap " + c.mixed + " pasang sebagai orang berbeda."));
    const strip = el("div", "strip");
    c.rows.forEach((r, i) => {
      if (c.gap_after !== null && i === c.gap_after)
        strip.appendChild(el("span", "more", c.hidden + " crop tengah disembunyikan; yang terdekat dan terjauh dari pusat tetap tampil"));
      strip.appendChild(cropEl(r, c.sims[i], c.sims[i] <= c.far_sim));
    });
    const sug = el("div", "sug"); sugBoxes[c.id] = sug;
    sec.append(side, strip, sug); app.appendChild(sec);
  });
  app.appendChild(el("h2", null, "Tidak masuk cluster mana pun"));
  app.appendChild(el("p", "note", DATA.noise_total + " crop. Biasanya karakter jarang muncul, ekspresi atau sudut ekstrem, atau crop buruk. " +
    "Tidak dinamai di sini; dilabeli nanti dengan mencocokkannya ke cluster bernama."));
  const box = el("div", "noise strip");
  DATA.noise.forEach(r => box.appendChild(cropEl(r, null, false)));
  app.appendChild(box);
  refresh();
}
function refresh(active) {
  const byName = {};
  DATA.clusters.forEach(c => { const v = names[c.id]; if (v) (byName[v] = byName[v] || []).push(c.id); });
  DATA.clusters.forEach(c => {
    const inp = inputs[c.id], v = names[c.id] || "";
    if (inp !== active && inp.value !== v) inp.value = v;
    inp.className = v ? "named" : "";
    dupes[c.id].textContent = v && byName[v].length > 1 ? "Digabung dengan " + (byName[v].length - 1) + " cluster lain bernama sama" : "";
    renderSuggestions(c);
  });
  const named = DATA.clusters.filter(c => names[c.id]).length;
  document.getElementById("progress").textContent = named + " dari " + DATA.clusters.length + " cluster bernama";
  document.getElementById("barfill").style.width = (DATA.clusters.length ? named / DATA.clusters.length * 100 : 0) + "%";
}
document.getElementById("dl").onclick = () => {
  const out = {row_names: rowNamesNow(), cluster_names: names,
               excluded_rows: [...excluded].sort((a, b) => a - b),
               rejected_links: [...rejected].map(k => k.split("-").map(Number)),
               generated_from: DATA.stamp};
  const blob = new Blob([JSON.stringify(out, null, 1)], {type: "application/json"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "names.json";
  document.body.appendChild(a); a.click(); a.remove();
};
render();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
