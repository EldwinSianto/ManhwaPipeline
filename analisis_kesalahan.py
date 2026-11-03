"""
analisis_kesalahan.py — pecah akurasi pembaca adegan (hasil scene_eval.py) menurut jenis kasus, supaya terlihat
bagian mana yang paling perlu diperbaiki.

  python analisis_kesalahan.py finetune_scene_v2/eval_lora_scene8b_scene_seq.jsonl
  python analisis_kesalahan.py eval_seq.jsonl --gold eval_gold.jsonl      # + selisih memori benar vs tebakan sendiri
  python analisis_kesalahan.py --write-meta meta_balon.csv                # metadata balon (untuk dibawa ke Colab)
  python analisis_kesalahan.py eval_seq.jsonl --meta meta_balon.csv --out laporan.txt

Kategori:
  kotak      : balon dialog vs kotak teks (narasi / pikiran tanpa balon)
  tipe       : ucapan / pikiran / narasi / tulisan (label manual)
  magi       : MAGI menghubungkan balon ke kotak tokoh atau tidak — perkiraan kasar "pembicara terlihat di panel"
               vs "di luar panel / ambigu" (tidak ada label ekor balon yang sebenarnya)
  pembicara  : tokoh utama (8 terbanyak) / tokoh lain bernama / Unknown (figuran) / Narration-SFX
Ditambah: akurasi per chapter (terburuk), ch173 (uji buta), deret salah berurutan (tanda kesalahan menular lewat
memori pada mode seq), dan pasangan salah terbanyak.
"""
import argparse, csv, json
from collections import Counter, defaultdict
from pathlib import Path

NON_NAMED = {"Unknown", "Narration", "SFX", "UNK"}


def build_meta(labels="annotations/manual_labels.csv", vf="output_speaker_vf"):
    from prepare_finetune import canon
    from prepare_scene import default_tipe
    lab = {r["bubble_id"]: r for r in csv.DictReader(open(labels, encoding="utf-8-sig"))}
    fix = {r["bubble_id"]: r["tipe_usulan"] for r in csv.DictReader(open("annotations/koreksi_tipe.csv", encoding="utf-8-sig"))} \
        if Path("annotations/koreksi_tipe.csv").exists() else {}
    freq = Counter(canon(r["speaker"]) for r in lab.values())
    main = {n for n, _ in Counter({k: v for k, v in freq.items() if k and k not in NON_NAMED}).most_common(8)}
    meta = {}
    for f in sorted(Path(vf).glob("ch*.json")):
        for p in json.loads(f.read_text(encoding="utf-8"))["panels"]:
            for b in p["bubbles"]:
                r = lab.get(b["id"])
                if not r:
                    continue
                sp = canon(r["speaker"])
                if not sp:
                    continue
                meta[b["id"]] = {"kotak": "balon" if b["class"] == "dialog_bubble" else "kotak_teks",
                                 "tipe": default_tipe(sp, fix.get(b["id"], r.get("tipe", "")), b["class"]),
                                 "magi": "terhubung" if b.get("speaker_box") else "tidak_terhubung",
                                 "pembicara": ("utama" if sp in main else "Unknown" if sp == "Unknown"
                                               else "Narration/SFX" if sp in ("Narration", "SFX") else "tokoh_lain")}
    return meta


def load_meta(path):
    return {r["bubble_id"]: r for r in csv.DictReader(open(path, encoding="utf-8-sig"))}


def acc_table(res, meta, key, out):
    by = defaultdict(lambda: [0, 0])
    for r in res:
        k = meta.get(r["id"], {}).get(key, "?")
        by[k][1] += 1
        by[k][0] += r["pred"] == r["target"]
    out.append(f"\n[{key}]")
    for k, (ok, n) in sorted(by.items(), key=lambda x: -x[1][1]):
        out.append(f"  {k:16s} {ok:5d}/{n:5d} = {ok / n:6.1%}")
    return {k: ok / n for k, (ok, n) in by.items()}


def analyse(res, meta, title):
    out = [f"=== {title} ({len(res)} balon) ==="]
    ok = sum(r["pred"] == r["target"] for r in res)
    out.append(f"akurasi pembicara: {ok}/{len(res)} = {ok / len(res):.1%}")
    inv = sum(r["pred"].startswith("INVALID") for r in res)
    if inv:
        out.append(f"jawaban di luar daftar label: {inv}")
    typed = [r for r in res if r.get("tipe")]
    if typed:
        t = sum(r.get("pred_tipe") == r["tipe"] for r in typed)
        out.append(f"akurasi tipe: {t}/{len(typed)} = {t / len(typed):.1%}")
    tabs = {k: acc_table(res, meta, k, out) for k in ("kotak", "tipe", "magi", "pembicara")}
    # per chapter
    by = defaultdict(lambda: [0, 0])
    for r in res:
        ch = r["id"][:5]
        by[ch][1] += 1
        by[ch][0] += r["pred"] == r["target"]
    out.append("\n[chapter terburuk]")
    for ch, (a, n) in sorted(by.items(), key=lambda x: x[1][0] / x[1][1])[:10]:
        out.append(f"  {ch} {a:4d}/{n:4d} = {a / n:6.1%}")
    if "ch173" in by:
        a, n = by["ch173"]
        out.append(f"  uji buta ch173: {a}/{n} = {a / n:.1%}")
    # deret salah berurutan (urutan baca = urutan baris file)
    runs, cur, last_ch = [], 0, None
    for r in res:
        if r["id"][:5] != last_ch and cur:
            runs.append(cur); cur = 0
        last_ch = r["id"][:5]
        if r["pred"] != r["target"]:
            cur += 1
        elif cur:
            runs.append(cur); cur = 0
    if cur:
        runs.append(cur)
    if runs:
        long = sum(x for x in runs if x >= 3)
        out.append(f"\n[deret salah] {len(runs)} deret, rata-rata {sum(runs) / len(runs):.2f} balon; "
                   f"{long}/{sum(runs)} = {long / sum(runs):.0%} kesalahan ada di deret >= 3 (tinggi = menular lewat memori)")
    err = Counter((r["target"], r["pred"]) for r in res if r["pred"] != r["target"])
    out.append("\n[salah terbanyak] (benar -> tebakan)")
    out.append("  " + ", ".join(f"{x}->{y} {k}" for (x, y), k in err.most_common(15)))
    return out, tabs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("eval", nargs="?", help="jsonl hasil scene_eval.py (mode seq/nomem/gold)")
    ap.add_argument("--gold", default="", help="jsonl mode gold dari adapter yang sama: tampilkan selisih per kategori")
    ap.add_argument("--meta", default="", help="meta_balon.csv (default: dibangun dari annotations/ + output_speaker_vf/)")
    ap.add_argument("--write-meta", default="", help="tulis metadata balon ke CSV lalu selesai")
    ap.add_argument("--out", default="", help="simpan laporan ke file teks")
    a = ap.parse_args()
    if a.write_meta:
        meta = build_meta()
        with open(a.write_meta, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["bubble_id", "kotak", "tipe", "magi", "pembicara"])
            for k, m in meta.items():
                w.writerow([k, m["kotak"], m["tipe"], m["magi"], m["pembicara"]])
        print(f"{len(meta)} balon -> {a.write_meta}")
        return
    if not a.eval:
        ap.error("butuh file eval")
    meta = load_meta(a.meta) if a.meta else build_meta()
    load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    res = load(a.eval)
    out, tabs = analyse(res, meta, Path(a.eval).name)
    if a.gold:
        out_g, tabs_g = analyse(load(a.gold), meta, Path(a.gold).name)
        out += ["", *out_g, "", "=== selisih gold - seq (poin %; besar = kesalahan menular lewat memori) ==="]
        for key in tabs:
            for k, v in sorted(tabs[key].items()):
                if k in tabs_g[key]:
                    out.append(f"  {key:9s} {k:16s} {100 * (tabs_g[key][k] - v):+6.1f}")
    text = "\n".join(out)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
