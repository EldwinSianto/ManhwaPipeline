"""
vlm_cluster_check.py — minta VLM memeriksa cluster di review.html: mana yang sebenarnya karakter X?

review.html dibuat dari clusters.json + crop pass1. Script ini memakai data yang sama: untuk setiap
cluster yang BELUM bernama, beberapa crop-nya disusun jadi satu lembar bernomor, lalu VLM ditanya
apakah itu orang yang sama dengan lembar REFERENSI (crop dari wajah yang sudah kamu namai X).

Hasilnya DAFTAR SARAN cluster (bukan langsung mengubah names.json). Kamu tinggal membuka nomor cluster
itu di review.html dan memberi nama kalau memang benar. Jauh lebih cepat daripada memeriksa semua cluster.

  --eval   : uji dulu, tanpa label manual. Cluster yang sudah bernama ORANG LAIN tidak boleh dinyatakan
             sama (= alarm palsu), dan sebagian wajah X yang disisihkan dari referensi harus dikenali.
  --noise  : periksa juga wajah noise (tidak masuk cluster) per 8 crop -> overrides_noise_<X>.json
             untuk apply_names.py --overrides. Hanya pakai kalau hasil --eval bagus.

  python vlm_cluster_check.py 박동 --eval --load-4bit
  python vlm_cluster_check.py 박동 --load-4bit
  python vlm_cluster_check.py 박동 --load-4bit --noise
"""
import argparse, csv, json, random, re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

import vlm_speaker as V          # font, tag_layout, tag_draw, load_model
import link_speakers as L        # load_names

PROMPT = """Image 1 shows REFERENCE pictures of ONE webtoon character (same person, different scenes; \
clothes and angle may differ).
Image 2 shows {n} numbered face crops ({labels}). Judge each crop separately: is it the SAME person as the \
reference? Use face shape, eyes, eyebrows and hairstyle, not clothing. Many characters look alike \
(e.g. short black hair); if unsure, leave the crop out.
Reply with JSON only: {{"match": [<numbers of crops that are the same person>], "confidence": "high|medium|low"}}"""


def rows_and_src(index_path):
    d = json.loads(Path(index_path).read_text(encoding="utf-8"))
    if isinstance(d, dict) and all(k.isdigit() for k in d):
        items = [(int(k), d[k]) for k in d]
    else:
        rows = d if isinstance(d, list) else next(v for v in d.values() if isinstance(v, list))
        items = list(enumerate(rows))
    return {row: str(r.get("src") or r.get("crop") or r.get("path")) for row, r in items}


def reference_sheet(paths, h=190, cols=4):
    ims = [Image.open(p).convert("RGB") for p in paths]
    ims = [im.resize((max(1, int(im.width * h / im.height)), h)) for im in ims]
    rows_ = [ims[i:i + cols] for i in range(0, len(ims), cols)]
    W = max(sum(im.width for im in r) + 10 * (len(r) + 1) for r in rows_)
    sheet = Image.new("RGB", (W, len(rows_) * (h + 10) + 10), "white")
    y = 10
    for r in rows_:
        x = 10
        for im in r:
            sheet.paste(im, (x, y)); x += im.width + 10
        y += h + 10
    return sheet


def ask_multi(model, proc, images, prompt):
    import torch
    msgs = [{"role": "user", "content": [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], images=images, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=80, do_sample=False)
    return proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


def gallery(paths, h=170, cols=4):
    tiles = []
    for n, p in enumerate(paths, 1):
        im = Image.open(p).convert("RGB")
        im = im.resize((max(1, int(im.width * h / im.height)), h))
        t = Image.new("RGB", (im.width + 8, h + 8), "white"); t.paste(im, (4, 4))
        d = ImageDraw.Draw(t)
        lay = V.tag_layout(d, [], [4, 4, im.width + 4, h + 4], str(n), 34, t.width, t.height)
        V.tag_draw(d, lay, (224, 0, 0))
        tiles.append(t)
    rows = [tiles[i:i + cols] for i in range(0, len(tiles), cols)]
    W = max(sum(t.width for t in r) + 10 * (len(r) + 1) for r in rows)
    sheet = Image.new("RGB", (W, len(rows) * (h + 18) + 10), (235, 235, 235))
    y = 10
    for r in rows:
        x = 10
        for t in r:
            sheet.paste(t, (x, y)); x += t.width + 10
        y += h + 18
    return sheet


def parse(raw, n):
    m = re.search(r"\{.*?\}", raw or "", re.S)
    try:
        j = json.loads(m.group(0)) if m else {}
    except Exception:
        j = {}
    match = sorted({int(x) for x in (j.get("match") or []) if str(x).strip().isdigit() and 1 <= int(x) <= n})
    return match, j.get("confidence")


def spread(rows, k):
    rows = sorted(rows)
    if len(rows) <= k:
        return rows
    step = len(rows) / k
    return [rows[int(i * step)] for i in range(k)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--index", default="output/pass1/index.json")
    ap.add_argument("--crops", default="output/pass1/crops")
    ap.add_argument("--clusters", default="output/pass2/clusters.json")
    ap.add_argument("--names", default="output/pass2/names.json")
    ap.add_argument("--out", default="output_vlm_cluster")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--n-ref", type=int, default=8)
    ap.add_argument("--per-cluster", type=int, default=8, help="crop per cluster yang ditunjukkan")
    ap.add_argument("--min-size", type=int, default=3, help="cluster lebih kecil dari ini dilewati")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--noise", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--sec-per-call", type=float, default=2.5, help="perkiraan waktu (belum diukur)")
    a = ap.parse_args()

    out = Path(a.out); (out / "preview").mkdir(parents=True, exist_ok=True)
    row2src = rows_and_src(a.index)
    name_of = L.load_names(a.clusters, a.names)
    crop = lambda r: Path(a.crops) / row2src[r]

    # nama & cluster setiap baris
    by_cluster = defaultdict(list)
    for r in row2src:
        nm, cid = name_of(r)
        if cid is not None:
            by_cluster[cid].append(r)
    cl_name = {cid: Counter(name_of(r)[0] for r in rs).most_common(1)[0][0] for cid, rs in by_cluster.items()}
    target_rows = [r for r in row2src if name_of(r)[0] == a.name]
    if len(target_rows) < 4:
        raise SystemExit(f"Wajah bernama '{a.name}' terlalu sedikit ({len(target_rows)}) untuk referensi.")

    random.seed(1)
    if a.eval:                                   # sisihkan separuh wajah target sebagai uji
        shuffled = random.sample(target_rows, len(target_rows))
        ref_rows, held = shuffled[: len(shuffled) // 2], shuffled[len(shuffled) // 2:]
    else:
        ref_rows, held = target_rows, []
    ref_paths = [crop(r) for r in spread(ref_rows, a.n_ref)]
    if not all(p.exists() for p in ref_paths):
        raise SystemExit(f"Crop tidak ditemukan (mis. {ref_paths[0]}). Cek --crops.")
    ref = reference_sheet(ref_paths)
    ref.save(out / f"ref_{a.name}.png")

    jobs = []          # (jenis, id, rows)
    if a.eval:
        for i in range(0, len(held), a.per_cluster):
            jobs.append(("uji_target", f"sisihan_{i // a.per_cluster}", held[i:i + a.per_cluster]))
        for cid, nm in cl_name.items():
            if nm != a.name and not str(nm).startswith("UNK") and len(by_cluster[cid]) >= a.min_size:
                jobs.append(("uji_orang_lain", cid, spread(by_cluster[cid], a.per_cluster)))
    else:
        for cid, nm in sorted(cl_name.items(), key=lambda kv: -len(by_cluster[kv[0]])):
            if str(nm).startswith("UNK") and len(by_cluster[cid]) >= a.min_size:
                jobs.append(("cluster", cid, spread(by_cluster[cid], a.per_cluster)))
        if a.noise:
            noise = sorted(r for r in row2src if name_of(r)[1] is None and name_of(r)[0] == "UNK")
            for i in range(0, len(noise), 8):
                jobs.append(("noise", f"noise_{i // 8}", noise[i:i + 8]))
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"Referensi: {len(ref_paths)} crop -> {out / f'ref_{a.name}.png'}")
    print(f"{len(jobs)} lembar diperiksa; perkiraan {len(jobs) * a.sec_per_call / 60:.0f} menit "
          f"({a.sec_per_call}s/lembar, belum diukur)")

    model = proc = None
    if not a.dry_run and jobs:
        print("Memuat model...", a.model)
        model, proc = V.load_model(a.model, a.load_4bit, 256 * 28 * 28, 1024 * 28 * 28)

    results = []
    for n, (kind, jid, rows) in enumerate(jobs, 1):
        g = gallery([crop(r) for r in rows])
        if a.dry_run:
            g.save(out / "preview" / f"{kind}_{jid}.png")
            if n >= 10:
                break
            continue
        raw = ask_multi(model, proc, [ref, g], PROMPT.format(n=len(rows), labels=", ".join(map(str, range(1, len(rows) + 1)))))
        match, conf = parse(raw, len(rows))
        results.append({"kind": kind, "id": jid, "rows": rows, "match": match, "confidence": conf, "raw": raw})
        if n % 20 == 0 or n == len(jobs):
            print(f"  {n}/{len(jobs)}")
    if a.dry_run:
        print(f"Preview: {out / 'preview'} (cek lembar referensi: semuanya benar {a.name}?)")
        return
    tag = "eval" if a.eval else "run"
    (out / f"{tag}_{a.name}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n", encoding="utf-8")

    frac = lambda r: len(r["match"]) / len(r["rows"])
    if a.eval:
        pos = [r for r in results if r["kind"] == "uji_target"]
        neg = [r for r in results if r["kind"] == "uji_orang_lain"]
        tp = sum(len(r["match"]) for r in pos); npos = sum(len(r["rows"]) for r in pos)
        fp_crop = sum(len(r["match"]) for r in neg); nneg = sum(len(r["rows"]) for r in neg)
        fp_cl = [(r["id"], cl_name[r["id"]], len(r["match"]), len(r["rows"])) for r in neg if frac(r) >= 0.5]
        print(f"\nHASIL UJI")
        print(f"  wajah {a.name} yang disisihkan dikenali : {tp}/{npos} ({tp / max(npos, 1):.0%})")
        print(f"  wajah orang lain dinyatakan {a.name}    : {fp_crop}/{nneg} ({fp_crop / max(nneg, 1):.0%})")
        print(f"  cluster orang lain yang akan DISARANKAN : {len(fp_cl)}/{len(neg)}  {fp_cl}")
        print("  Saran cluster tetap kamu periksa manual, jadi alarm palsu hanya membuang sedikit waktu.")
        print("  Untuk --noise (langsung dipakai tanpa diperiksa) butuh wajah orang lain yang lolos mendekati 0%.")
        return

    cl = sorted((r for r in results if r["kind"] == "cluster"), key=lambda r: (-frac(r), -len(by_cluster[r["id"]])))
    with open(out / f"saran_cluster_{a.name}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["cluster", "ukuran", "cocok", "ditunjukkan", "porsi", "confidence", "saran"])
        for r in cl:
            s = "CEK" if frac(r) >= 0.5 else ("campur?" if r["match"] else "")
            w.writerow([r["id"], len(by_cluster[r["id"]]), len(r["match"]), len(r["rows"]), round(frac(r), 2), r["confidence"], s])
    top = [r for r in cl if frac(r) >= 0.5]
    print(f"\n{len(top)} cluster disarankan untuk dicek sebagai {a.name}:")
    for r in top[:15]:
        print(f"  cluster {r['id']:>5}  ukuran {len(by_cluster[r['id']]):>4}  cocok {len(r['match'])}/{len(r['rows'])}  ({r['confidence']})")
    print(f"-> {out / f'saran_cluster_{a.name}.csv'}  (buka nomor cluster di review.html, beri nama kalau benar)")

    if a.noise:
        ov = []
        src_re = re.compile(r"(ch\d+)[/\\](.+)_(\d+)\.\w+$")
        for r in results:
            if r["kind"] != "noise":
                continue
            for k in r["match"]:
                row = r["rows"][k - 1]
                m = src_re.search(row2src[row])
                ov.append({"chapter": m.group(1), "panel": m.group(2) + ".jpg", "det": int(m.group(3)),
                           "row": row, "name": a.name, "previous": "UNK", "confidence": r["confidence"]})
        (out / f"overrides_noise_{a.name}.json").write_text(json.dumps(ov, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"Noise: {len(ov)} wajah dicocokkan -> {out / f'overrides_noise_{a.name}.json'} (untuk apply_names.py --overrides)")


if __name__ == "__main__":
    main()
