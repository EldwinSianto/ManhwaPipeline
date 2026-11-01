"""
train_assoc.py — model DL pengait balon -> kotak tokoh (data dari prepare_assoc.py).

Model: ResNet-34 (ImageNet) dengan saluran ke-4 = topeng balon. Fitur peta /16 diambil dengan ROI-align di kotak
balon, kotak tokoh, dan gabungan keduanya (jalur ekor balon), ditambah geometri dan pilihan MAGI. Setiap kotak
tokoh diberi skor; satu skor "null" (pembicara tidak di kotak mana pun). Softmax atas [kotak..., null].

  .venv-vlm\\Scripts\\python train_assoc.py train                  # latih (val = chapter latih berakhiran 3)
  .venv-vlm\\Scripts\\python train_assoc.py eval                   # akurasi uji vs MAGI
  .venv-vlm\\Scripts\\python train_assoc.py predict --split test   # assoc_data/pred_test.jsonl (untuk digabung VLM)
"""
import argparse, json, math, random, time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image
from torchvision.ops import roi_align

W, H = 384, 704                      # ukuran masukan (lebar tetap, tinggi diisi/diperkecil)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
NON_NAME = ("UNK", "anon", "None", "Unknown", "Figuran")
NG = 18


def load_rows(path, labelled=True, weak=False):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if weak:                      # target cluster (ch006-060) diutamakan; sisanya label otomatis weak_assoc.py
        for r in rows:
            if r["target"] is None:
                r["target"] = r.get("target_weak")
    return [r for r in rows if r["target"] is not None] if labelled else rows


def geom(bub, box, slices, is_magi, n):
    bx, by = (bub[0] + bub[2]) / 2, (bub[1] + bub[3]) / 2
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    ix = max(0, min(bub[2], box[2]) - max(bub[0], box[0])); iy = max(0, min(bub[3], box[3]) - max(bub[1], box[1]))
    ab = max(1, (bub[2] - bub[0]) * (bub[3] - bub[1]))
    return [box[0] / W, box[1] / W, box[2] / W, box[3] / W, (cx - bx) / W, (cy - by) / W,
            math.hypot(cx - bx, cy - by) / W, (box[1] - by) / W, (box[3] - by) / W,
            (box[2] - box[0]) * (box[3] - box[1]) / W / W, ix * iy / ab, min(slices), max(slices),
            float(is_magi), n / 10, (bub[2] - bub[0]) / W, (bub[3] - bub[1]) / W, by / W]


class DS(torch.utils.data.Dataset):
    def __init__(self, rows, train=False):
        self.rows, self.train = rows, train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(r["image"]).convert("RGB")
        s = min(1.0, H / img.height)
        if s < 1:
            img = img.resize((W, round(img.height * s)))
        sc = lambda b: [b[0] * s, b[1] * s, b[2] * s, b[3] * s]
        bub, boxes = sc(r["bubble"]), [sc(b) for b in r["boxes"]]
        x = torch.zeros(4, H, W)
        t = torchvision.transforms.functional.pil_to_tensor(img).float() / 255
        if self.train:
            t = (t * random.uniform(0.85, 1.15) + random.uniform(-0.08, 0.08)).clamp(0, 1)
        x[:3] = 1.0                              # latar putih di bawah gambar
        x[:3, :t.shape[1]] = t
        if self.train and random.random() < 0.5:     # cermin kiri-kanan: geometri ekor tetap konsisten
            x = x.flip(2)
            fl = lambda b: [W - b[2], b[1], W - b[0], b[3]]
            bub, boxes = fl(bub), [fl(b) for b in boxes]
        x[:3] = (x[:3] - MEAN) / STD
        x[3, int(bub[1]):int(math.ceil(bub[3])), int(bub[0]):int(math.ceil(bub[2]))] = 1.0
        n = len(boxes)
        g = [geom(bub, b, r["slices"][j], r["magi"] == j, n) for j, b in enumerate(boxes)]
        tgt = r["target"] if r["target"] is not None else -1
        return x, torch.tensor(bub), torch.tensor(boxes).view(-1, 4), torch.tensor(g).view(-1, NG), \
            (n if tgt < 0 else tgt), i


def collate(batch):
    xs, bubs, boxes, gs, tg, idx = zip(*batch)
    m = max(1, max(len(b) for b in boxes))
    B = len(batch)
    box_t = torch.zeros(B, m, 4); g_t = torch.zeros(B, m, NG); mask = torch.zeros(B, m, dtype=torch.bool)
    for i, (b, g) in enumerate(zip(boxes, gs)):
        box_t[i, :len(b)] = b; g_t[i, :len(b)] = g; mask[i, :len(b)] = True
    # target: indeks kotak, atau m (= kolom null setelah dipadatkan)
    tgt = torch.tensor([t if t < len(b) else m for t, b in zip(tg, boxes)])
    return torch.stack(xs), torch.stack(bubs), box_t, g_t, mask, tgt, list(idx)


class AssocNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        r = torchvision.models.resnet34(weights="IMAGENET1K_V1" if pretrained else None)
        w = r.conv1.weight.data
        r.conv1 = nn.Conv2d(4, 64, 7, 2, 3, bias=False)
        r.conv1.weight.data.zero_()
        r.conv1.weight.data[:, :3] = w
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3)
        self.l4 = r.layer4
        self.fuse = nn.Sequential(nn.Conv2d(256 + 512, 256, 1), nn.BatchNorm2d(256), nn.ReLU())
        self.roi = nn.Sequential(nn.Conv2d(256, 128, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(128 * 49, 256), nn.ReLU())
        self.gm = nn.Sequential(nn.Linear(NG, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.pair = nn.Sequential(nn.Linear(256 * 4 + 64, 512), nn.ReLU(), nn.Dropout(0.2), nn.Linear(512, 256), nn.ReLU(),
                                  nn.Linear(256, 1))
        self.null = nn.Sequential(nn.Linear(256 * 2 + 1, 256), nn.ReLU(), nn.Linear(256, 1))

    def pool(self, f, boxes):           # boxes: list per gambar [k,4] koordinat masukan
        return self.roi(roi_align(f, boxes, output_size=7, spatial_scale=1 / 16, sampling_ratio=2, aligned=True))

    def forward(self, x, bub, box, g, mask):
        f3 = self.stem(x)
        f4 = F.interpolate(self.l4(f3), size=f3.shape[-2:], mode="bilinear", align_corners=False)
        f = self.fuse(torch.cat([f3, f4], 1))
        B, m = mask.shape
        fb = self.pool(f, [b[None] for b in bub])                                    # [B,256]
        uni = torch.cat([torch.minimum(box[..., :2], bub[:, None, :2]), torch.maximum(box[..., 2:], bub[:, None, 2:])], -1)
        fc = self.pool(f, [b for b in box]).view(B, m, -1)
        fu = self.pool(f, [u for u in uni]).view(B, m, -1)
        fbe = fb[:, None].expand(-1, m, -1)
        s = self.pair(torch.cat([fc, fbe, fu, fc * fbe, self.gm(g)], -1)).squeeze(-1).masked_fill(~mask, -1e4)
        glob = f.mean((2, 3))
        sn = self.null(torch.cat([fb, glob, mask.sum(1, keepdim=True).float() / 10], -1))
        return torch.cat([s, sn], 1)          # [B, m+1]; kolom terakhir = null


def run_eval(model, rows, dev, bs=24):
    dl = torch.utils.data.DataLoader(DS(rows), batch_size=bs, collate_fn=collate, num_workers=4)
    model.eval()
    out = {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, bub, box, g, mask, tgt, idx in dl:
            p = model(x.to(dev), bub.to(dev), box.to(dev), g.to(dev), mask.to(dev)).float().softmax(-1).cpu()
            m = mask.shape[1]
            for i, k in enumerate(idx):
                n = int(mask[i].sum())
                probs = p[i, :n].tolist() + [p[i, m].item()]
                out[k] = probs
    return out


def score(rows, preds):
    res = []
    for k, r in enumerate(rows):
        pr = preds[k]
        n = len(r["boxes"])
        j = int(np.argmax(pr))
        res.append({"pred": -1 if j == n else j, "magi": r["magi"], "target": r["target"], "conf": max(pr),
                    "chapter": r["chapter"], "n": n})
    return res


def report(res, title):
    def acc(xs, key):
        return f"{sum(x[key] == x['target'] for x in xs)}/{len(xs)} = {sum(x[key] == x['target'] for x in xs) / max(1, len(xs)):.1%}"
    print(f"\n=== {title} ({len(res)} balon) ===")
    print(f"model        : {acc(res, 'pred')}")
    print(f"pembanding MAGI: {acc(res, 'magi')}")
    for name, sel in [("target kotak", lambda x: x["target"] >= 0), ("target null", lambda x: x["target"] < 0),
                      (">=1 kotak", lambda x: x["n"] >= 1), ("1 kotak", lambda x: x["n"] == 1), ("2 kotak", lambda x: x["n"] == 2), (">=3 kotak", lambda x: x["n"] >= 3),
                      ("ch010-060", lambda x: x["chapter"] <= "ch060"), ("ch061+", lambda x: x["chapter"] >= "ch061"), ("ch173", lambda x: x["chapter"] == "ch173")]:
        xs = [x for x in res if sel(x)]
        if xs:
            print(f"  {name:13s} model {acc(xs, 'pred'):22s} | MAGI {acc(xs, 'magi')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval", "predict"])
    ap.add_argument("--data", default="assoc_data")
    ap.add_argument("--out", default="assoc_data/assoc_resnet34.pt")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--split", default="test")
    ap.add_argument("--weak", action="store_true", help="pakai juga target_weak (weak_assoc.py) untuk balon tanpa target cluster")
    a = ap.parse_args()
    dev = "cuda"
    D = Path(a.data)
    if a.cmd == "train":
        rows = [r for r in load_rows(D / "train.jsonl", weak=a.weak) if r["boxes"]]     # tanpa kotak tokoh: tidak ada yang dipelajari
        val = [r for r in rows if int(r["chapter"][2:]) % 10 == 3]
        tr = [r for r in rows if int(r["chapter"][2:]) % 10 != 3]
        print(f"latih {len(tr)} | val {len(val)} | target: {Counter('null' if r['target'] < 0 else 'kotak' for r in tr)}", flush=True)
        model = AssocNet().to(dev)
        bb = [p for n, p in model.named_parameters() if n.startswith(("stem", "l4"))]
        hd = [p for n, p in model.named_parameters() if not n.startswith(("stem", "l4"))]
        opt = torch.optim.AdamW([{"params": bb, "lr": a.lr / 3}, {"params": hd, "lr": a.lr}], weight_decay=1e-4)
        dl = torch.utils.data.DataLoader(DS(tr, train=True), batch_size=a.bs, shuffle=True, collate_fn=collate,
                                         num_workers=a.workers, drop_last=True, persistent_workers=True)
        total = a.epochs * len(dl)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr / 3, a.lr], total_steps=total, pct_start=0.05)
        best, step, t0 = -1, 0, time.time()
        for ep in range(a.epochs):
            model.train()
            run = []
            for x, bub, box, g, mask, tgt, _ in dl:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logit = model(x.to(dev), bub.to(dev), box.to(dev), g.to(dev), mask.to(dev))
                loss = F.cross_entropy(logit.float(), tgt.to(dev))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step(); sched.step(); step += 1
                run.append(loss.item())
                if step % 200 == 0:
                    print(f"ep {ep + 1} langkah {step}/{total} | loss {np.mean(run[-200:]):.4f} | "
                          f"{(time.time() - t0) / step:.2f} s/langkah", flush=True)
            res = score(val, run_eval(model, val, dev))
            v = sum(x["pred"] == x["target"] for x in res) / len(res)
            vm = sum(x["magi"] == x["target"] for x in res) / len(res)
            print(f"== epoch {ep + 1}: val {v:.1%} (MAGI {vm:.1%})", flush=True)
            if v > best:
                best = v
                torch.save(model.state_dict(), a.out)
                print("   disimpan ->", a.out, flush=True)
        print(f"selesai; val terbaik {best:.1%}")
        return
    model = AssocNet(pretrained=False).to(dev)
    model.load_state_dict(torch.load(a.out, map_location=dev))
    if a.cmd == "eval":
        rows = load_rows(D / "test.jsonl", weak=a.weak)
        report(score(rows, run_eval(model, rows, dev)), "uji " + Path(a.out).stem + (" (+ target otomatis)" if a.weak else ""))
        return
    rows = load_rows(D / f"{a.split}.jsonl", labelled=False)
    preds = run_eval(model, rows, dev)
    with open(D / f"pred_{a.split}.jsonl", "w", encoding="utf-8") as f:
        for k, r in enumerate(rows):
            pr = preds[k]
            n = len(r["boxes"])
            j = int(np.argmax(pr))
            names = r["names"][j] if j < n else []
            proper = [x for x in names if not x.startswith(NON_NAME)]
            f.write(json.dumps({"id": r["id"], "probs": [round(p, 4) for p in pr], "pred": -1 if j == n else j,
                                "conf": round(max(pr), 4), "name": proper[0] if len(proper) == 1 else None,
                                "magi": r["magi"], "target": r["target"], "speaker": r["speaker"]},
                               ensure_ascii=False) + "\n")
    print(f"{len(rows)} balon -> {D / f'pred_{a.split}.jsonl'}")


if __name__ == "__main__":
    main()
