"""
train_speaker_lora.py — QLoRA Qwen3-VL-8B untuk menebak pembicara bubble (data dari prepare_finetune.py).

Latih (adapter disimpan berkala ke --out, bisa dilanjutkan dengan --resume):
  .venv-vlm\\Scripts\\python train_speaker_lora.py train --epochs 1
  .venv-vlm\\Scripts\\python train_speaker_lora.py train --max-steps 5          # uji memori/kecepatan

Evaluasi pada chapter uji (mode konteks: hidden = pembicara sebelumnya disembunyikan,
seq = pakai tebakan model sendiri berurutan, gold = pakai label manual / batas atas):
  .venv-vlm\\Scripts\\python train_speaker_lora.py eval --adapter finetune/lora --mode seq
  .venv-vlm\\Scripts\\python train_speaker_lora.py eval --mode hidden --limit 300   # model mentah (baseline)
"""
import argparse, json, math, random, re, time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from PIL import Image

MODEL = "Qwen/Qwen3-VL-8B-Instruct"
IM_START, NEWLINE = 151644, 198


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def build_prompt(rec, speakers, classes):
    if rec.get("prompt"):
        return rec["prompt"]
    lines = "\n".join(f"- {sp}: {txt}" for (_, txt, _), sp in zip(rec["ctx"], speakers)) or "- (none)"
    return ("Korean webtoon speaker identification.\n"
            "Image: the BLUE box is the target speech bubble. Red/green boxes are detected characters; "
            "their name labels are automatic hints and may be wrong.\n"
            f"Previous bubbles in reading order (speaker: text, '?' = unknown speaker):\n{lines}\n"
            f"Target bubble text: {rec['text']}\n"
            f"Who says the target bubble? Answer with exactly one label from: {', '.join(classes)}.")


def noisy_speakers(rec, classes, rng):
    gold = [c[2] for c in rec["ctx"]]
    if rng.random() < 0.25:
        return ["?"] * len(gold)
    out = []
    for g in gold:
        r = rng.random()
        out.append("?" if r < 0.15 else (rng.choice(classes) if r < 0.25 else g))
    return out


def load(args, train):
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    dt = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16   # T4/P100 (Kaggle): bf16 hanya emulasi
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                           bnb_4bit_compute_dtype=dt)
    if getattr(args, "bits", "4") == "16" and not train:     # model dasar tanpa kompresi (32B: butuh GPU 80 GB)
        q = None
    ng = torch.cuda.device_count()
    if ng > 1 and not train:        # mis. Kaggle 2x T4: model dibagi ke semua GPU, sisakan ruang untuk aktivasi
        dm = "auto"
        mm = {i: f"{int(torch.cuda.get_device_properties(i).total_memory / 2**30) - 3}GiB" for i in range(ng)}
    else:
        dm, mm = {"": 0}, None
    model = AutoModelForImageTextToText.from_pretrained(args.model, quantization_config=q, device_map=dm,
                                                        max_memory=mm, dtype=dt)
    proc = AutoProcessor.from_pretrained(args.model, min_pixels=64 * 32 * 32, max_pixels=args.max_px)
    if train:
        from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                                gradient_checkpointing_kwargs={"use_reentrant": False})
        if args.resume and Path(args.out, "adapter_config.json").exists():
            model = PeftModel.from_pretrained(model, args.out, is_trainable=True)
        elif args.init_adapter:
            model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
        else:
            tm = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
            if not args.no_vision_lora:
                tm += r"|.*visual\.blocks\.\d+\.(attn\.qkv|attn\.proj|mlp\.linear_fc1|mlp\.linear_fc2)"
            cfg = LoraConfig(r=args.r, lora_alpha=args.r * 2, lora_dropout=0.05, target_modules=tm, task_type="CAUSAL_LM")
            model = get_peft_model(model, cfg)
        if args.freeze_vision:
            for n, p in model.named_parameters():
                if "visual" in n:
                    p.requires_grad = False
        model.print_trainable_parameters()
    elif args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval() if not train else model.train()
    return model, proc


def encode(proc, rec, speakers, classes, answer=None):
    imgs = [Image.open(rec["image"]).convert("RGB")]
    if rec.get("refs"):                     # gambar kedua: lembar referensi tokoh (penampilan terbaru)
        imgs.append(Image.open(rec["refs"]).convert("RGB"))
    msgs = [{"role": "user", "content": [{"type": "image"} for _ in imgs] +
             [{"type": "text", "text": build_prompt(rec, speakers, classes)}]}]
    if answer is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=answer is None)
    inp = proc(text=[text], images=imgs, return_tensors="pt")
    if answer is not None:
        ids = inp["input_ids"][0]
        start = (ids == IM_START).nonzero()[-1].item() + 3
        labels = ids.clone()
        labels[:start] = -100
        if labels[-1].item() == NEWLINE:
            labels[-1] = -100
        inp["labels"] = labels[None]
    return inp


def train(args):
    classes = json.load(open(Path(args.data) / "classes.json", encoding="utf-8"))["classes"]
    data = load_jsonl(Path(args.data) / "train.jsonl")
    if args.limit:
        data = data[:args.limit]
    if args.resume and (Path(args.out) / "selesai.txt").exists():
        print("latihan sudah selesai sebelumnya ->", args.out, "(hapus selesai.txt untuk melatih lagi)")
        return
    model, proc = load(args, train=True)
    params = [p for p in model.parameters() if p.requires_grad]
    # lapisan tanpa checkpointing menyimpan aktivasinya (tidak dihitung ulang saat backward): lebih cepat, butuh VRAM
    layers = [m for m in model.modules() if type(m).__name__.endswith("TextDecoderLayer")]
    gc_off = len(layers) if args.gc_off < 0 else min(args.gc_off, len(layers))

    def set_gc(k):
        for i, layer in enumerate(layers):
            layer.gradient_checkpointing = i >= k
    if gc_off:
        set_gc(gc_off)
        print(f"gradient checkpointing mati di {gc_off}/{len(layers)} lapisan bahasa", flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total = args.max_steps or math.ceil(len(data) * args.epochs / args.accum)
    warm = min(30, max(1, total // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    state = json.loads((out / "state.json").read_text()) if args.resume and (out / "state.json").exists() else {"step": 0}
    if args.resume and (out / "optimizer.pt").exists():
        opt.load_state_dict(torch.load(out / "optimizer.pt", map_location=model.device))
    for _ in range(state["step"]):
        sched.step()
    if state["step"]:
        print(f"lanjut dari checkpoint: langkah {state['step']}/{total}", flush=True)

    def log_line(msg):          # buka-tutup tiap baris: Drive di Colab baru mengunggah file yang sudah ditutup
        with open(out / "train_log.txt", "a", encoding="utf-8") as fh:
            fh.write(msg + "\n")
    rng = random.Random(1234)
    if args.balance:
        freq = Counter(r["target"] for r in data)
        w = [1 / math.sqrt(freq[r["target"]]) for r in data]
        order = rng.choices(range(len(data)), weights=w, k=int(len(data) * args.epochs))
    else:
        order = [i for e in range(math.ceil(args.epochs)) for i in rng.sample(range(len(data)), len(data))]
        order = order[:int(len(data) * args.epochs)]
    step, micro, run_loss, t0 = state["step"], 0, [], time.time()
    skip = state["step"] * args.accum
    torch.cuda.reset_peak_memory_stats()
    for n, idx in enumerate(order):
        if n < skip:
            rng.random()
            continue
        rec = data[idx]
        inp = encode(proc, rec, noisy_speakers(rec, classes, rng), classes, answer=rec["target"]).to(model.device)
        while True:
            bak = [None if p.grad is None else p.grad.clone() for p in params] if gc_off else None
            try:
                loss = model(**inp).loss / args.accum
                loss.backward()
                break
            except torch.cuda.OutOfMemoryError:
                if not gc_off:
                    raise
            # VRAM habis: kembalikan gradien sebelum contoh ini, nyalakan lagi checkpointing di 8 lapisan, ulangi contohnya
            loss = None
            for p, g in zip(params, bak):
                p.grad = g
            bak = None
            gc_off = max(0, gc_off - 8)
            set_gc(gc_off)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            msg = f"VRAM habis -> checkpointing mati di {gc_off}/{len(layers)} lapisan bahasa, contoh diulang"
            print(msg, flush=True)
            log_line(msg)
        run_loss.append(loss.item() * args.accum)
        micro += 1
        if micro % args.accum:
            continue
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        step += 1
        if step % 10 == 0 or step == 1:
            dt = (time.time() - t0) / micro
            msg = (f"step {step}/{total} | loss {sum(run_loss) / len(run_loss):.4f} | {dt:.2f} s/contoh | "
                   f"sisa ~{dt * (len(order) - n) / 3600:.1f} jam | VRAM puncak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
            print(msg, flush=True)
            log_line(msg)
            run_loss = []
        if step % args.save_every == 0 or step >= total:
            model.save_pretrained(out)
            torch.save(opt.state_dict(), out / "optimizer.pt")
            (out / "state.json").write_text(json.dumps({"step": step}))      # ditulis TERAKHIR: penanda checkpoint utuh
            log_line(f"checkpoint langkah {step} disimpan")
        if step >= total:
            break
    model.save_pretrained(out)
    (out / "state.json").write_text(json.dumps({"step": step}))
    if step >= total:
        (out / "selesai.txt").write_text(f"{step}/{total}\n")
    print("selesai ->", out)


def parse(raw, classes):
    s = raw.strip().splitlines()[0].strip().strip('."\'` ') if raw.strip() else ""
    if s in classes:
        return s
    hits = [c for c in classes if c in raw]
    return max(hits, key=len) if hits else f"INVALID:{s[:20]}"


@torch.no_grad()
def evaluate(args):
    classes = json.load(open(Path(args.data) / "classes.json", encoding="utf-8"))["classes"]
    data = load_jsonl(Path(args.data) / f"{args.split}.jsonl")
    if args.limit:
        rng = random.Random(7)
        keep = set(rng.sample(range(len(data)), min(args.limit, len(data))))
        data = [r for i, r in enumerate(data) if i in keep]
    model, proc = load(args, train=False)
    tag = "" if args.model == MODEL else Path(args.model).name.replace("Qwen3-VL-", "").replace("-Instruct", "") + "_"
    name = (tag + (Path(args.adapter).name if args.adapter else "base") + f"_{args.mode}" + (f"_n{args.limit}" if args.limit else "")
            + ("" if args.split == "test" else f"_{args.split}"))
    outp = Path(args.data) / f"eval_{name}.jsonl"
    pred, res = {}, []
    t0 = time.time()
    with open(outp, "w", encoding="utf-8") as f:
        for n, rec in enumerate(data):
            if args.mode == "hidden":
                sp = ["?"] * len(rec["ctx"])
            elif args.mode == "gold":
                sp = [c[2] for c in rec["ctx"]]
            else:
                sp = [pred.get(c[0], "?") for c in rec["ctx"]]
            inp = encode(proc, rec, sp, classes).to(model.device)
            o = model.generate(**inp, max_new_tokens=12, do_sample=False)
            raw = proc.batch_decode(o[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
            p = parse(raw, classes)
            pred[rec["id"]] = p
            r = {"id": rec["id"], "target": rec["target"], "pred": p, "json": rec.get("json_speaker"), "raw": raw}
            res.append(r)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if (n + 1) % 50 == 0:
                acc = sum(x["pred"] == x["target"] for x in res) / len(res)
                print(f"{n + 1}/{len(data)} akurasi sementara {acc:.1%} | {(time.time() - t0) / (n + 1):.2f} s/bubble", flush=True)
    report(res, name)


def report(res, name):
    N = len(res)
    ok = sum(r["pred"] == r["target"] for r in res)
    js = sum(r["json"] == r["target"] for r in res)
    top = Counter(r["target"] for r in res).most_common(1)[0]
    print(f"\n=== {name} ({N} bubble uji) ===")
    print(f"akurasi model           : {ok}/{N} = {ok / N:.1%}")
    print(f"pembanding JSON Magi    : {js}/{N} = {js / N:.1%}")
    print(f"pembanding selalu '{top[0]}': {top[1] / N:.1%}")
    by = defaultdict(lambda: [0, 0])
    for r in res:
        by[r["target"]][1] += 1
        by[r["target"]][0] += r["pred"] == r["target"]
    print("recall per label (jumlah uji >= 5):")
    for c, (a, t) in sorted(by.items(), key=lambda x: -x[1][1]):
        if t >= 5:
            print(f"  {c:10s} {a:3d}/{t:3d} = {a / t:.0%}")
    err = Counter((r["target"], r["pred"]) for r in res if r["pred"] != r["target"])
    print("salah terbanyak (benar -> tebakan):", ", ".join(f"{x}->{y} {k}" for (x, y), k in err.most_common(8)))
    inv = sum(r["pred"].startswith("INVALID") for r in res)
    if inv:
        print("jawaban di luar daftar label:", inv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval", "report"])
    ap.add_argument("--data", default="finetune")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--out", default="finetune/lora")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--max-px", type=int, default=576 * 1024)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--no-vision-lora", action="store_true")
    ap.add_argument("--freeze-vision", action="store_true", help="LoRA penglihatan dipakai tapi tidak dilatih (hemat VRAM)")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--gc-off", type=int, default=0, help="jumlah lapisan bahasa tanpa gradient checkpointing (-1 = semua): "
                    "lebih cepat tapi butuh VRAM; kalau VRAM habis otomatis dikurangi 8 lapisan dan contohnya diulang")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init-adapter", help="mulai dari adapter tahap sebelumnya")
    ap.add_argument("--balance", action="store_true", help="sampling ~ 1/sqrt(frekuensi kelas)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mode", choices=["hidden", "seq", "gold"], default="seq")
    ap.add_argument("--split", choices=["test", "train"], default="test")
    ap.add_argument("--file", help="report: file eval_*.jsonl")
    args = ap.parse_args()
    if args.cmd == "train":
        train(args)
    elif args.cmd == "eval":
        evaluate(args)
    else:
        report(load_jsonl(args.file), Path(args.file).stem)


if __name__ == "__main__":
    main()
