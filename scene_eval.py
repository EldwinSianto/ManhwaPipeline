"""
scene_eval.py — evaluasi tahap 3 (pembaca adegan): baca chapter uji adegan demi adegan, memori dibawa.

  .venv-vlm\\Scripts\\python scene_eval.py --adapter finetune_scene/lora_scene --mode seq    # memori dari tebakan model (realistis)
  .venv-vlm\\Scripts\\python scene_eval.py --adapter finetune_scene/lora_scene --mode nomem  # tanpa memori
  .venv-vlm\\Scripts\\python scene_eval.py --adapter finetune_scene/lora_scene --mode gold   # memori dari label manual
  python scene_eval.py --data finetune_scene_infer --adapter .../lora_scene32b_full --mode infer --out hasil.jsonl --resume
      # tebak chapter tanpa label: memori = label manual bila ada, selain itu tebakan model; --skip-full melewati
      # adegan yang semua balonnya sudah berlabel manual/MAGI (memori diisi label itu)
"""
import argparse, json, re, shutil, time
from collections import Counter, defaultdict
from pathlib import Path

import torch

from prepare_scene import CLASSES, EN2TIPE, build_prompt, data_config, memory_text, update_memory
from train_speaker_lora import encode, load, load_jsonl, report, MODEL


def memory_summary(cast, recent, count, last_scene):
    """memori + ringkasan: tokoh diurutkan dari yang paling banyak bicara, dan siapa yang bicara di adegan sebelumnya"""
    if not cast and not recent:
        return memory_text(cast, recent)
    order = sorted(cast, key=lambda c: -count[c])
    seen = ", ".join(f"{c} ({count[c]} lines{', spoke in previous scene' if c in last_scene else ''})" for c in order)
    lines = "\n".join(f"{sp}: {txt[:40]}" for sp, txt in recent) or "(none)"
    prev = ", ".join(dict.fromkeys(s for s in last_scene if s != "?")) or "(none)"
    return (f"Memory from earlier in this chapter:\nCharacters seen so far (most lines first): {seen or '(none)'}\n"
            f"Speakers in the previous scene: {prev}\n"
            f"Recent dialogue (oldest first):\n{lines}")


VALID = CLASSES          # + nama tokoh di galeri bila --refs (jawaban boleh nama dari lembar referensi)


def to_class(s):
    s = s.split("|")[0].strip().strip('."\'` ')          # "nama | thought" (data --with-type) -> nama
    if s in VALID:
        return s
    hits = [c for c in VALID if c in s]
    return max(hits, key=len) if hits else f"INVALID:{s[:20]}"


def to_tipe(s):
    """bagian tipe dari 'nama | thought' -> 'pikiran'; None bila tidak ada / tidak dikenal"""
    if "|" not in s:
        return None
    t = s.split("|", 1)[1].strip().strip('."\'` ').lower()
    return EN2TIPE.get(t) or next((v for k, v in EN2TIPE.items() if k in t), None)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="finetune_scene")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--max-px", type=int, default=1_400_000)
    ap.add_argument("--mode", choices=["seq", "gold", "nomem", "infer"], default="seq")
    ap.add_argument("--chapters", default="", help="mis. ch010,ch015 (kosong = semua chapter uji)")
    ap.add_argument("--mem-keep", type=int, default=10, help="jumlah dialog terakhir di memori")
    ap.add_argument("--mem-style", choices=["base", "summary"], default="base", help="summary = + ringkasan tokoh & adegan sebelumnya")
    ap.add_argument("--tag", default="", help="akhiran nama file hasil, mis. _B1")
    ap.add_argument("--out", default="", help="file hasil (default: <data>/eval_<nama>.jsonl)")
    ap.add_argument("--resume", action="store_true", help="lanjutkan --out: adegan yang sudah ada dilewati")
    ap.add_argument("--skip-full", action="store_true", help="mode infer: lewati adegan yang semua balonnya sudah berlabel")
    ap.add_argument("--max-hours", type=float, default=0, help="berhenti rapi setelah N jam (Kaggle memutus sesi di 12 jam)")
    ap.add_argument("--bits", default="4", choices=["4", "16"], help="16 = model dasar bf16 tanpa kompresi (32B: GPU 80 GB); "
                    "adapter dilatih di atas 4-bit, jadi bandingkan dulu")
    ap.add_argument("--refs", action="store_true", help="lembar referensi tokoh terbaru sebagai gambar kedua (ref_select.py); "
                    "adapter harus dilatih dengan prepare_scene.py --refs")
    ap.add_argument("--guesses", default="", help="--refs: jsonl tebakan chapter lain (koma) untuk skor signifikansi, "
                    "mis. tebakan_32b.jsonl saat menguji ch173")
    ap.add_argument("--mirror", default="", help="salinan --out (mis. di Google Drive), disalin utuh tiap 20 adegan. "
                    "Drive di Colab baru mengunggah file yang sudah DITUTUP, jadi jangan menulis langsung ke Drive")
    ap.add_argument("--extra-classes", default="", help="roster.json: nama tokoh di luar daftar latih ikut ditawarkan di prompt "
                    "(tanpa latih ulang); hasil diberi akhiran _xc")
    ap.add_argument("--split", default="test", help="file data <data>/<split>.jsonl; 'trainseq' = chapter latih "
                    "(prepare_scene.py --trainseq) untuk tebakan scheduled sampling (ss_memory.py)")
    args = ap.parse_args()
    cfg = data_config(args.data)          # format prompt/jawaban harus sama dengan saat data latih dibuat
    if args.extra_classes:
        new = [r["nama"] for r in json.load(open(args.extra_classes, encoding="utf-8")) if r["nama"] not in CLASSES]
        CLASSES[:] = sorted(CLASSES + new)          # urutan sama gaya dengan daftar latih (sorted)
        args.tag += "_xc"
        print(f"+{len(new)} label baru: {', '.join(new)}", flush=True)
    data = load_jsonl(Path(args.data) / f"{args.split}.jsonl")
    if args.chapters:
        keep = set(args.chapters.split(","))
        data = [r for r in data if r["chapter"] in keep]
    js = {r["id"]: r.get("json_speaker") for r in load_jsonl("finetune/test.jsonl")} if Path("finetune/test.jsonl").exists() else {}
    by = defaultdict(list)
    for r in data:
        by[r["chapter"]].append(r)
    model, proc = load(args, train=False)
    tag = "" if args.model == MODEL else Path(args.model).name.replace("Qwen3-VL-", "").replace("-Instruct", "") + "_"
    name = (tag + (Path(args.adapter).name if args.adapter else "base") + f"_scene_{args.mode}" + args.tag
            + ("_bf16" if args.bits == "16" else "") + ("" if args.split == "test" else f"_{args.split}"))
    outp = Path(args.out) if args.out else Path(args.data) / f"eval_{name}.jsonl"
    mirror = Path(args.mirror) if args.mirror else None
    if args.resume and mirror and mirror.exists() and (not outp.exists() or mirror.stat().st_size > outp.stat().st_size):
        shutil.copy(mirror, outp)                    # sesi baru: lanjutkan dari salinan di Drive
    prev = defaultdict(dict)
    if args.resume and outp.exists():
        for r in load_jsonl(outp):
            prev[r["window"]][r["id"]] = r["pred"]
        print(f"lanjut: {len(prev)} adegan sudah ada", flush=True)
    picker = None
    if args.refs:
        global VALID
        from ref_select import RefPicker, sheet
        picker = RefPicker(guesses=([outp] if args.resume else []) + [g for g in args.guesses.split(",") if g])
        VALID = list(CLASSES) + [n for n in picker.gal if n not in CLASSES]
        (Path(args.data) / "refs_eval").mkdir(exist_ok=True)
    known = lambda b: (b["target"] if b["target"] != "UNK" else
                       b.get("magi") if b.get("magi") in CLASSES and b.get("magi") != "Unknown" else None)
    res, t0, nwin, nskip = [], time.time(), 0, 0
    with open(outp, "a" if args.resume else "w", encoding="utf-8") as f:
        stop = False
        for ch in sorted(by):
            if stop:
                break
            cast, recent, count, last_scene = [], [], Counter(), []
            for rec in sorted(by[ch], key=lambda r: r["w0"]):
                if args.max_hours and rec["id"] not in prev and time.time() - t0 > args.max_hours * 3600:
                    print(f"batas {args.max_hours} jam tercapai — berhenti di {rec['id']}; jalankan lagi dengan --resume", flush=True)
                    stop = True
                    break
                bubbles = rec["bubbles"]
                if args.mode == "nomem":
                    mem = memory_text([], [])
                elif args.mem_style == "summary":
                    mem = memory_summary(cast, recent, count, last_scene)
                else:
                    mem = memory_text(cast, recent)
                if rec["id"] in prev:
                    preds = [prev[rec["id"]].get(b["id"], "INVALID:missing") for b in bubbles]
                elif args.mode == "infer" and args.skip_full and all(known(b) for b in bubbles):
                    preds = [known(b) for b in bubbles]
                    nskip += 1
                else:
                    names = None
                    if picker:
                        refs = picker.pick(ch, cast=cast if args.mode != "nomem" else (), texts=[b["text"] for b in bubbles])
                        rec["refs"] = (Path(args.data) / "refs_eval" / f"{rec['id']}_{args.mode}.jpg").as_posix()
                        sheet(refs, rec["refs"])
                        names = [n for n, _, _ in refs]
                    rec["prompt"] = build_prompt(mem, bubbles, CLASSES, names, cfg["narasi"], cfg["with_type"],
                                                 cfg["box_names"])
                    inp = encode(proc, rec, [], CLASSES).to(model.device)
                    o = model.generate(**inp, max_new_tokens=(20 if cfg["with_type"] else 14) * len(bubbles) + 12, do_sample=False)
                    raw = proc.batch_decode(o[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
                    lines = {int(m.group(1)): m.group(2) for m in re.finditer(r"B(\d+)\s*:\s*([^\n]+)", raw)}
                    preds = [to_class(lines[b["n"]]) if b["n"] in lines else "INVALID:missing" for b in bubbles]
                    for b, p in zip(bubbles, preds):
                        r = {"id": b["id"], "target": b["target"], "pred": p, "json": js.get(b["id"]), "window": rec["id"]}
                        if cfg["with_type"]:
                            r["tipe"], r["pred_tipe"] = b.get("tipe"), to_tipe(lines.get(b["n"], ""))
                        if args.mode == "infer":
                            r["magi"] = b.get("magi")
                        res.append(r)
                        if picker and args.mode in ("seq", "infer"):
                            picker.add_guess(b["id"], p if b["target"] == "UNK" else b["target"])
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    f.flush()
                if args.mode != "nomem":
                    pp = [p if not p.startswith("INVALID") else "?" for p in preds]
                    if args.mode == "seq":
                        sps = pp
                    elif args.mode == "infer":      # label manual menang atas tebakan
                        sps = [b["target"] if b["target"] != "UNK" else p for b, p in zip(bubbles, pp)]
                    else:
                        sps = [b["target"] for b in bubbles]
                    update_memory(cast, recent, bubbles, sps, keep=args.mem_keep)
                    count.update(sp for sp in sps if sp in cast)
                    last_scene = sps
                nwin += 1
                if nwin % 20 == 0 and res:
                    if mirror:
                        f.flush()
                        shutil.copy(outp, mirror)
                    sp = (time.time() - t0) / max(1, nwin - len(prev))
                    if args.mode == "infer":     # chapter belum berlabel: akurasi tidak bermakna
                        print(f"{nwin}/{len(data)} adegan, {len(res)} balon baru | {sp:.1f} s/adegan | "
                              f"sisa ~{(len(data) - nwin) * sp / 3600:.1f} jam", flush=True)
                    else:
                        acc = sum(x["pred"] == x["target"] for x in res) / len(res)
                        print(f"{nwin} adegan, {len(res)} bubble | akurasi sementara {acc:.1%} | {sp:.1f} s/adegan", flush=True)
    if mirror:
        shutil.copy(outp, mirror)
        print("disalin ke", mirror, flush=True)
    if args.mode == "infer":
        print(f"selesai: {nwin} adegan ({nskip} dilewati karena sudah berlabel), {len(res)} balon ditebak -> {outp}")
        return
    report(res, name)
    typed = [r for r in res if r.get("tipe")]
    if typed:
        ok = sum(r["pred_tipe"] == r["tipe"] for r in typed)
        pk = [r for r in typed if r["tipe"] == "pikiran"]
        print(f"akurasi tipe            : {ok}/{len(typed)} = {ok / len(typed):.1%}"
              + (f" | pikiran dikenali {sum(r['pred_tipe'] == 'pikiran' for r in pk)}/{len(pk)}" if pk else ""))


if __name__ == "__main__":
    main()
