"""
filter_speakers.py — bersihkan label speaker hasil link_speakers.py + isi listener otomatis.

Aturan (tiap aturan diturunkan dari 41 penilaian manual, lihat speaker_check.csv):
  1. JARAK   : kotak karakter yang dipilih Magi berjarak >= --max-gap px dari bubble
               -> speaker jadi UNK_far. (Di sampel: 0 dari 12 bubble berjarak >= 400 px yang benar.)
  1b. TEPI   : bubble di tepi potongan (<= --edge-px dari batas atas/bawah file panel) dan jaraknya
               >= --edge-gap px -> UNK_edge. Pembicaranya sering ada di potongan sebelah yang tidak
               dilihat Magi, sehingga Magi memilih orang lain yang kebetulan ada di potongan ini.
               (Di sampel: bubble tepi yang benar berjarak 0-4 px; nilai --edge-gap belum diuji rapat.)
  2. DIRI    : bubble memanggil nama speaker-nya sendiri ("수원아!" diucapkan 지수원)
               -> speaker jadi UNK_self. Orang tidak memanggil dirinya sendiri.
  3. LISTENER: nama yang DIPANGGIL (vokatif/alias, bukan sebutan orang ketiga) dan berbeda
               dari speaker -> listener. Berlaku juga untuk bubble ber-speaker UNK.

Label asli tidak dihapus: disimpan di `speaker_raw`, alasan di `filter_reason`.
Tidak ada nama yang ditebak; aturan ini hanya memindahkan bubble ke UNK atau mengisi listener.

Contoh:
  python filter_speakers.py
  python filter_speakers.py --max-gap 300 --gazetteer gazetteer_byeolisam.txt
Hasil: output_speaker_f/chXXX.json + output_speaker_f/dialog.csv
"""
import argparse, csv, json
from collections import Counter
from pathlib import Path

import auto_name as an


def box_gap(b, s):
    gx = max(0, max(b[0], s[0]) - min(b[2], s[2]))
    gy = max(0, max(b[1], s[1]) - min(b[3], s[3]))
    return round((gx * gx + gy * gy) ** 0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="output_speaker")
    ap.add_argument("--out", default="output_speaker_f")
    ap.add_argument("--gazetteer", default="gazetteer_byeolisam.txt")
    ap.add_argument("--max-gap", type=int, default=400)
    ap.add_argument("--edge-gap", type=int, default=100, help="ambang jarak khusus bubble di tepi potongan")
    ap.add_argument("--edge-px", type=int, default=80, help="jarak ke batas file panel yang dianggap 'tepi'")
    ap.add_argument("--no-self-rule", action="store_true")
    ap.add_argument("--no-kiwi", action="store_true", help="lewati filter nama Kiwi (alias jadi lebih ketat)")
    a = ap.parse_args()

    src, out = Path(a.dir), Path(a.out)
    out.mkdir(exist_ok=True)
    check = None if a.no_kiwi else an.make_name_check(-17.0)
    entries = an.load_gazetteer(a.gazetteer, check)
    mentions = an.gazetteer_mentions(str(src), None, entries)
    by_box = {}
    for m in mentions:
        if m["kind"] in ("voc", "alias"):
            by_box.setdefault((m["chapter"], m["panel"], tuple(m["box"])), []).append(m["name"])

    before, after, reasons = Counter(), Counter(), Counter()
    n_listener, missing_box = 0, 0
    rows = []
    for jf in sorted(src.glob("ch*.json")):
        d = json.loads(jf.read_text(encoding="utf-8"))
        for p in d["panels"]:
            for b in p["bubbles"]:
                if b["class"] != "dialog_bubble":
                    continue
                raw = b.get("speaker")
                b["speaker_raw"] = raw
                names = by_box.get((d["chapter"], Path(p["panel"]).stem, tuple(b["box"])), [])
                gap = None
                if raw and not str(raw).startswith("UNK"):
                    before[raw] += 1
                    sb = b.get("speaker_box")
                    if sb is None:
                        missing_box += 1
                    else:
                        gap = box_gap(b["box"], sb)
                        h = p.get("height", 1600)
                        at_edge = b["box"][1] < a.edge_px or b["box"][3] > h - a.edge_px
                        if gap >= a.max_gap:
                            b["speaker"], b["filter_reason"] = "UNK_far", f"jarak {gap}px"
                        elif at_edge and gap >= a.edge_gap:
                            b["speaker"], b["filter_reason"] = "UNK_edge", f"tepi + jarak {gap}px"
                    if b["speaker"] == raw and not a.no_self_rule and raw in names:
                        b["speaker"], b["filter_reason"] = "UNK_self", "memanggil nama sendiri"
                if b.get("filter_reason"):
                    reasons[b["speaker"]] += 1
                heard = [n for n in dict.fromkeys(names) if n != raw]
                if heard:
                    b["listener"], b["listener_source"] = "|".join(heard), "vokatif"
                    n_listener += 1
                if b.get("speaker") and not str(b["speaker"]).startswith("UNK"):
                    after[b["speaker"]] += 1
                if (b.get("text") or "").strip():
                    rows.append({"chapter": d["chapter"], "panel": p["panel"], "bubble_id": b["id"],
                                 "bubble_type": "dialog", "speaker": b.get("speaker") or "",
                                 "speaker_raw": raw or "", "filter_reason": b.get("filter_reason", ""),
                                 "listener": b.get("listener", ""), "gap_px": "" if gap is None else gap,
                                 "speaker_cluster": b.get("speaker_cluster", ""), "text": b["text"],
                                 "ocr_confidence": b.get("ocr_confidence", ""),
                                 "needs_visual": b.get("needs_visual", "")})
        (out / jf.name).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")

    cols = list(rows[0].keys()) if rows else []
    with open(out / "dialog.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader(); w.writerows(rows)

    tb, ta = sum(before.values()), sum(after.values())
    print(f"Baris bernama: {tb} -> {ta}  ({tb - ta} dipindah ke UNK)")
    print(f"  alasan: {dict(reasons)}   |   listener terisi: {n_listener}")
    if missing_box:
        print(f"PERINGATAN: {missing_box} bubble bernama tidak punya speaker_box (hasil link_speakers.py lama) "
              "-> aturan jarak dilewati untuk bubble itu. Jalankan link_speakers.py --overwrite.")
    print(f"\n{'speaker':<10}{'sebelum':>8}{'sesudah':>9}")
    for k, v in before.most_common(15):
        print(f"{k:<10}{v:>8}{after.get(k, 0):>9}")
    print(f"\n-> {out / 'dialog.csv'}")


if __name__ == "__main__":
    main()
