"""
train_ident.py — pengenal tokoh DL: crop kotak tokoh MAGI -> nama (untuk petunjuk nama ke VLM).

Label kotak: nama cluster wajah (ch006-060, sudah dicek) + label otomatis weak_assoc.py (kotak pembicara yang namanya
diketahui dari label manual). Kotak dengan label otomatis yang saling bertentangan dibuang.
Kelas "lain" (figuran / tak dikenal, supaya figuran tidak dipaksa jadi tokoh bernama): kotak cluster anon (ch006-060) +
kotak yang dipilih model asosiasi (yakin >= 0,9, assoc_data/pred_*.jsonl) untuk balon berlabel Figuran/Unknown, kecuali
kotak itu sudah punya nama.
Uji = chapter ch%5==0 + ch173 (sama dengan assoc); val = chapter latih berakhiran 3.
Pembanding: kecocokan galeri (embedder MAGI, galeri chapter yang sama dikeluarkan).

  .venv-vlm\\Scripts\\python train_ident.py linear     # pembanding cepat: klasifier linear di atas embedding MAGI
  .venv-vlm\\Scripts\\python train_ident.py train      # fine-tune ConvNeXt-T -> assoc_data/ident_convnext.pt
  .venv-vlm\\Scripts\\python train_ident.py eval
  .venv-vlm\\Scripts\\python train_ident.py label --out assoc_data/ident_convnext_lain.pt
        # nama + keyakinan untuk SEMUA kotak MAGI -> assoc_data/ident_pred.json {"ch|panel|i": [nama, yakin, sumber]}
        # sumber "klasifier": nama kelas + keyakinan softmax (seperti sebelumnya, termasuk yang tidak yakin).
        # sumber "katalog" (hanya dengan --katalog, EKSPERIMEN): tokoh BARU (bukan kelas klasifier) dari katalog; yakin = kemiripan MAGI ke prototipenya.
        #   Dipakai hanya kalau klasifier tidak yakin (< --yakin atau 'lain') DAN kotak lebih mirip ke prototipe tokoh
        #   baru daripada ke tokoh lama terdekat (rata-rata top-3). Sudah lolos aturan -> pakai tanpa ambang lagi.
        # Katalog = characters/galeri.json + kotak berlabel, hanya dari chapter latih/val (chapter uji tidak bocor).
        # Tokoh baru: tambahkan 3-10 gambar ke galeri.json, lalu `embed_boxes.py --galeri` (.venv-magi), lalu label.
        # Sekitar 15 kotak berlabel -> latih ulang supaya tokoh itu jadi kelas.
        # Mati secara bawaan: di data penuh 9/9 kotak berlabel figuran yang dinamai katalog ternyata salah orang
        # (dicek pengguna, annotations/cek_katalog_figuran); katalog dari label otomatis tokoh jarang masih kotor.
  .venv-vlm\\Scripts\\python train_ident.py koreksi --tebakan finetune_scene_v3/eval_32B_v3_seq.jsonl
        # aturan pascaproses: kotak pilihan model asosiasi (yakin >= 0,9) + nama pengenal (yakin >= 0,7) menggantikan
        # tebakan 32B -> <tebakan>_koreksi.jsonl (format sama; pred_32b = tebakan asli, koreksi = nama pengganti/null).
        # Butuh assoc_data/{train,test}.jsonl + pred_*.jsonl + ident_pred.json untuk chapter itu. Uji ch006-217:
        # seq 68,5 -> 70,4%, gold 75,7 -> 77,0%; di blok chapter yang tak pernah dilatih manfaatnya ~0.
  .venv-vlm\\Scripts\\python train_ident.py chapter --ch ch218-ch220 --out assoc_data/ident_convnext_lain.pt
        # kenali semua tokoh di chapter (butuh MAGI di output_speaker_vf + embed_boxes.py untuk chapter itu):
        # 1) kotak per chapter dikelompokkan (ConvNeXt + MAGI; satu panel = orang berbeda), kelompok dinamai lewat
        #    voting kotak yang yakin; 2) kelompok tak dikenal -> galeri tokoh baru otomatis (aktif setelah muncul di 2
        #    chapter). Galeri disimpan (assoc_data/galeri_baru.json/.npz) dan dipakai lagi di chapter berikutnya.
        # -> assoc_data/ident_chapter.json (format sama dengan ident_pred.json; sumber klasifier/kelompok/galeri#N)
        #    + annotations/galeri_baru/lembar_*.png + nama_galeri.csv: isi kolom nama (nama sama = digabung,
        #    "figuran" = figuran; kolom keluarkan = nomor kotak di lembar yang bukan orang itu, mis. 6,7,8 -> kotak itu
        #    keluar dari galeri dan jadi tak dikenal), lalu jalankan `chapter` lagi (tanpa --ch pun boleh) supaya dipakai.
        # Chapter yang sudah dibaca dilewati. Uji ch191-217 (5 tokoh disembunyikan): tokoh baru tertangkap 46%,
        # salah nama 23%, kemurnian galeri 92%, ~1,7 galeri per chapter untuk dinamai. Galeri mirip tidak digabung
        # otomatis dan tidak dinamai tokoh lama secara otomatis (keduanya memperburuk di uji).
        # `koreksi --pred_out assoc_data/ident_chapter.json` hanya memakai nama sumber klasifier: di uji blok, nama
        # galeri/kelompok yang menimpa 32B lebih sering merusak (galeri: 14 diganti, 1 jadi benar, 8 tadinya benar).
"""
import argparse, json, random, time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from PIL import Image

NON_NAME = ("UNK", "anon", "None", "Unknown", "Figuran")
D = Path("assoc_data")
S = 224
MIN_N = 15                                   # nama dengan < MIN_N kotak latih tidak jadi kelas
LAIN = "lain"
HOLD = None                                  # (awal, akhir): blok chapter utuh yang dikeluarkan dari latih -> uji
LABEL_ASOSIASI = False                       # --label_asosiasi
KEPALA = None                                # --kepala: kepala.json {"ch|panel|i": {"kepala": [...], "pilih": [x1,y1,x2,y2]}}
KEPALA_RASIO = 2.0                           # --kepala: kepala terpilih harus >= 2x skor kandidat kedua di kotak
KLP_JARAK, KLP_SUARA = 0.5, 0.6              # chapter: jarak kelompok maksimal; porsi suara minimal untuk nama tokoh
GAL_COCOK, GAL_MIN, GAL_N = 0.6, 3, 60       # chapter: kemiripan masuk galeri; kotak minimal galeri baru; entri terbaru
PUSAT_MIN = 1500                             # chapter: kotak minimal run pertama untuk pusat embedding
CONTOH_MAKS = 32                             # chapter: kotak galeri maksimal yang tampil (bernomor) di lembar
FIGURAN_KATA = ("figuran", "lain", "-")      # isian kolom nama galeri yang berarti figuran


def labels():
    lab = {}
    for f in sorted(Path("output_speaker_vf").glob("ch*.json")):
        if f.stem > "ch060":
            continue
        for j, p in enumerate(json.loads(f.read_text(encoding="utf-8"))["panels"]):
            for i, m in enumerate(p.get("magi_characters") or []):
                n = str(m.get("name"))
                if not n.startswith(NON_NAME):
                    lab[(f.stem, j, i)] = ("cluster", n)
    weak = {}
    for s in ("train", "test"):
        for r in map(json.loads, open(D / f"{s}.jsonl", encoding="utf-8")):
            t = r.get("target_weak")
            if r["target"] is None and t is not None and t >= 0:
                for j, i in r["orig"][t]:
                    weak.setdefault((r["chapter"], j, i), set()).add(r["speaker"])
    for k, v in weak.items():
        if len(v) == 1 and k not in lab:
            lab[k] = ("weak", next(iter(v)))
    for f in sorted(Path("output_speaker_vf").glob("ch*.json")):
        if f.stem > "ch060":
            continue
        for j, p in enumerate(json.loads(f.read_text(encoding="utf-8"))["panels"]):
            for i, m in enumerate(p.get("magi_characters") or []):
                if str(m.get("name")).startswith("anon"):
                    lab[(f.stem, j, i)] = ("anon", LAIN)
    for s in ("train", "test"):
        rows = {r["id"]: r for r in map(json.loads, open(D / f"{s}.jsonl", encoding="utf-8"))}
        for p in map(json.loads, open(D / f"pred_{s}.jsonl", encoding="utf-8")):
            r = rows[p["id"]]
            if r["speaker"] in ("Figuran", "Unknown") and p["pred"] >= 0 and p["conf"] >= 0.9:
                for j, i in r["orig"][p["pred"]]:
                    if (r["chapter"], j, i) not in lab:
                        lab[(r["chapter"], j, i)] = ("figuran", LAIN)
    if LABEL_ASOSIASI:
        # tokoh tanpa contoh galeri (weak_assoc tak bisa memilih kotaknya, mis. 이창범 252 balon di ch191-217 tanpa
        # satu kotak berlabel): kotak pilihan model asosiasi (yakin >= 0,9) untuk balon tokoh bernama, kecuali kotak
        # itu dapat nama berbeda dari balon lain atau pengenal (ident_pred.json) yakin >= 0,7 itu tokoh lain.
        # Uji ch%5==0 vs nama cluster ch006-060: 90,8% benar (tanpa saringan pengenal 87,0%).
        ip = json.load(open(D / "ident_pred.json", encoding="utf-8"))
        asc = {}
        for s in ("train", "test"):
            rows = {r["id"]: r for r in map(json.loads, open(D / f"{s}.jsonl", encoding="utf-8"))}
            for p in map(json.loads, open(D / f"pred_{s}.jsonl", encoding="utf-8")):
                r = rows[p["id"]]; sp = r["speaker"] or ""
                if sp.startswith(NON_NAME) or sp.lower().startswith("unknown") or sp in ("Narration", "SFX") \
                        or p["pred"] < 0 or p["conf"] < 0.9:
                    continue
                for j, i in r["orig"][p["pred"]]:
                    asc.setdefault((r["chapter"], j, i), set()).add(sp)
        for k, v in asc.items():
            sp = next(iter(v))
            q = ip.get("|".join(map(str, k)))
            if len(v) == 1 and k not in lab and not (q and q[0] not in (LAIN, sp) and q[1] >= 0.7):
                lab[k] = ("asosiasi", sp)
    return lab


def split(ch):
    if HOLD and HOLD[0] <= ch <= HOLD[1]:
        return "test"
    n = int(ch[2:])
    return "test" if n % 5 == 0 or ch == "ch173" else "val" if n % 10 == 3 else "train"


def data():
    lab = labels()
    tr_counts = Counter(n for k, (_, n) in lab.items() if split(k[0]) == "train")
    classes = sorted(n for n, c in tr_counts.items() if c >= MIN_N)
    boxes = {}
    for f in sorted(Path("output_speaker_vf").glob("ch*.json")):
        for j, p in enumerate(json.loads(f.read_text(encoding="utf-8"))["panels"]):
            for i, m in enumerate(p.get("magi_characters") or []):
                boxes[(f.stem, j, i)] = (p["panel"], m["box"])
    items = [{"key": list(k), "panel": boxes[k][0], "box": boxes[k][1], "name": n, "src": s, "split": split(k[0])}
             for k, (s, n) in lab.items() if n in classes and k in boxes]
    return items, classes


def kepala_jelas(v, box, rasio=KEPALA_RASIO):
    """kepala terpilih (deteksi_kepala.py) hanya bila jelas milik kotak: satu-satunya kandidat di dalam kotak, atau skornya
    >= rasio x kandidat kedua. Cek 24 kotak berisi >1 kepala: ~2-3 salah pilih (orang di sebelahnya) -> dianggap tanpa kepala."""
    if not v or not v["pilih"]:
        return None
    x1, y1, x2, y2 = box
    sc = sorted((s * ((c - a) * (d - b)) ** 0.5 for a, b, c, d, s in v["kepala"]
                 if x1 <= (a + c) / 2 <= x2 and (b + d) / 2 <= y1 + 0.7 * (y2 - y1)), reverse=True)
    return v["pilih"] if len(sc) < 2 or sc[0] >= rasio * sc[1] else None


class DS(torch.utils.data.Dataset):
    def __init__(self, items, classes, train=False, kepala=None):
        self.items, self.cls, self.train = items, {c: i for i, c in enumerate(classes)}, train
        self.kepala = kepala                              # kepala.json (crop kepala jelas) atau None (kotak utuh)
        norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        self.tf = T.Compose([T.RandomResizedCrop(S, scale=(0.6, 1), ratio=(0.75, 1.33)), T.RandomHorizontalFlip(),
                             T.ColorJitter(0.3, 0.3, 0.3, 0.05), T.RandomGrayscale(0.2), T.ToTensor(), norm]) if train \
            else T.Compose([T.ToTensor(), norm])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        im = Image.open(Path("panels") / it["key"][0] / it["panel"]).convert("RGB")
        x1, y1, x2, y2 = it["box"]
        kp = kepala_jelas(self.kepala.get("|".join(map(str, it["key"]))), it["box"]) if self.kepala else None
        if kp:                                            # kepala dulu: crop kepala (+15%); tanpa kepala -> kotak utuh
            px, py = (kp[2] - kp[0]) * 0.15, (kp[3] - kp[1]) * 0.15
            x1, y1, x2, y2 = kp[0] - px, kp[1] - py, kp[2] + px, kp[3] + py
        c = im.crop((max(0, int(x1)), max(0, int(y1)), min(im.width, int(x2)), min(im.height, int(y2))))
        w, h = c.size                                     # letterbox ke persegi putih (bentuk tubuh tidak diregangkan)
        sq = Image.new("RGB", (max(w, h), max(w, h)), "white")
        sq.paste(c, ((max(w, h) - w) // 2, (max(w, h) - h) // 2))
        sq = sq.resize((S, S)) if not self.train else sq.resize((int(S * 1.15), int(S * 1.15)))
        return self.tf(sq), self.cls[it["name"]], i


def model(n, pretrained=True):
    m = torchvision.models.convnext_tiny(weights="IMAGENET1K_V1" if pretrained else None)
    m.classifier[2] = nn.Linear(m.classifier[2].in_features, n)
    return m


def report(items, classes, prob, title):
    """akurasi + presisi/cakupan pada ambang keyakinan, dipisah sumber label."""
    pred = prob.argmax(1); conf = prob.max(1)
    y = np.array([classes.index(it["name"]) for it in items])
    src = np.array([it["src"] for it in items]); ch = np.array([it["key"][0] for it in items])
    print(f"\n=== {title} ===")
    for name, sel in [("cluster ch010-060 (sudah dicek)", src == "cluster"), ("label otomatis ch061+", (src == "weak") & (ch >= "ch061"))]:
        if not sel.any():
            continue
        acc = (pred[sel] == y[sel]).mean()
        line = f"  {name}: {sel.sum()} kotak, benar {acc:.1%} |"
        for t in (0.5, 0.7, 0.9):
            m = sel & (conf >= t)
            line += f" yakin>={t}: {(pred[m] == y[m]).mean():.1%} ({m.sum() / sel.sum():.0%})"
        print(line)
    li = classes.index(LAIN) if LAIN in classes else -1
    for name, sel in [("figuran (cluster anon)", src == "anon"), ("figuran (balon Figuran/Unknown)", src == "figuran")]:
        if sel.any():
            print(f"  {name}: {sel.sum()} kotak | ditebak 'lain' {(pred[sel] == li).mean():.0%} | diberi nama tokoh "
                  f"yakin>=0.5: {((pred[sel] != li) & (conf[sel] >= 0.5)).mean():.0%}, >=0.7: {((pred[sel] != li) & (conf[sel] >= 0.7)).mean():.0%}")
    sel = src == "cluster"
    print(f"  tokoh bernama (cluster) salah ditebak 'lain': {(pred[sel] == li).mean():.1%}")
    per = Counter(y[sel]); ok = Counter(y[sel & (pred == y)])
    print("  per tokoh (cluster, >=15 kotak):", ", ".join(f"{classes[c]} {ok[c] / k:.0%}/{k}" for c, k in per.most_common() if k >= 15))


def katalog_pred(classes, lab, keys, prob, yakin):
    """tokoh baru lewat katalog embedding MAGI (embed_boxes.py) -> {indeks kotak: (nama, kemiripan)}."""
    E = np.load(D / "box_emb.npy")
    bkey = {tuple(k): n for n, k in enumerate(json.load(open(D / "box_index.json", encoding="utf-8")))}
    mu = E.mean(0)
    nrm = lambda x: (x - mu) / np.linalg.norm(x - mu, axis=1, keepdims=True)
    E = nrm(E)
    G = nrm(np.load(D / "gal_emb.npy")); gidx = json.load(open(D / "gal_index.json", encoding="utf-8"))
    vecs, names = [], []                                # entri katalog, hanya chapter latih/val
    for k, (src, n) in lab.items():
        if src in ("cluster", "weak") and n != LAIN and k in bkey and split(k[0]) != "test":
            vecs.append(E[bkey[k]]); names.append(n)
    for g, (n, ch, _) in zip(G, gidx):
        if not n.startswith(NON_NAME) and split(ch) != "test":
            vecs.append(g); names.append(n)
    V, names = np.array(vecs), np.array(names)
    old = np.isin(names, classes)
    new_names = sorted(set(names[~old]))
    if not new_names:
        return {}
    Pn = np.stack([V[names == n].mean(0) for n in new_names]); Pn /= np.linalg.norm(Pn, axis=1, keepdims=True)
    Vo = V[old]
    li = classes.index(LAIN)
    q = [z for z, k in enumerate(keys) if tuple(k) in bkey and (prob[z].argmax() == li or prob[z].max() < yakin)]
    out = {}
    for a in range(0, len(q), 2048):
        zs = q[a:a + 2048]
        X = E[[bkey[tuple(keys[z])] for z in zs]]
        s_new = X @ Pn.T
        s_old = np.sort(X @ Vo.T, 1)[:, -3:].mean(1)               # tokoh lama terdekat
        for z, sn, so in zip(zs, s_new, s_old):
            b = sn.argmax()
            if sn[b] > so:
                out[z] = (str(new_names[b]), float(sn[b]))
    cnt = Counter(names[~old])
    print(f"katalog: {len(new_names)} tokoh baru ({', '.join(f'{n} {cnt[n]}' for n in new_names)}) | "
          f"{len(Vo)} entri tokoh lama | {len(q)} kotak tidak yakin dicek", flush=True)
    return out


def koreksi(a):
    """aturan pascaproses ke tebakan 32B: kotak tokoh yang dipilih model asosiasi (yakin >= --yakin_assoc) dan diberi
    nama oleh pengenal (klasifier yakin >= --yakin, atau katalog) menggantikan tebakan 32B kalau berbeda."""
    from prepare_finetune import canon
    bad = ("Unknown", "Narration", "SFX", "Figuran", LAIN, None)
    ip = json.load(open(a.pred_out, encoding="utf-8"))
    rows, pa = {}, {}
    for s in ("train", "test"):
        rows.update({r["id"]: r for r in map(json.loads, open(D / f"{s}.jsonl", encoding="utf-8"))})
        pa.update({r["id"]: r for r in map(json.loads, open(D / f"pred_{s}.jsonl", encoding="utf-8"))})
    src = Path(a.tebakan)
    dst = Path(a.hasil) if a.hasil else src.with_name(src.stem + "_koreksi.jsonl")
    st = Counter()
    with open(dst, "w", encoding="utf-8") as f:
        for l in open(src, encoding="utf-8"):
            if not l.strip():
                continue
            e = json.loads(l)
            e["pred_32b"], e["koreksi"] = e["pred"], None
            r, p = rows.get(e["id"]), pa.get(e["id"])
            st["balon"] += 1
            if r is not None and p is not None:
                st["ada data kotak"] += 1
                if p["pred"] >= 0 and p["conf"] >= a.yakin_assoc:
                    best = None
                    for j, i in r["orig"][p["pred"]]:
                        nm, c, *sumber = ip.get(f"{r['chapter']}|{j}|{i}", (LAIN, 0, ""))
                        sumber = sumber[0] if sumber else "klasifier"       # format lama: [nama, yakin]
                        if sumber not in ("klasifier", "katalog"):
                            continue                    # nama kelompok/galeri (perintah chapter) tidak menimpa 32B
                        if nm != LAIN and (sumber == "katalog" or c >= a.yakin) and (best is None or c > best[1]):
                            best = (canon(nm), c)
                    if best and best[0] not in bad and best[0] != e["pred"]:
                        e["pred"] = e["koreksi"] = best[0]
                        st["diganti"] += 1
            if "target" in e and e["target"] not in (None, "UNK"):
                st["berlabel"] += 1
                st["benar 32B"] += e["pred_32b"] == e["target"]
                st["benar koreksi"] += e["pred"] == e["target"]
                st["di chapter latih"] += r is not None and split(r["chapter"]) != "test"
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"{st['balon']} balon | ada data kotak {st['ada data kotak']} | diganti {st['diganti']} -> {dst}")
    if st["berlabel"]:
        n = st["berlabel"]
        print(f"  akurasi terhadap label: 32B {st['benar 32B'] / n:.1%} -> koreksi {st['benar koreksi'] / n:.1%}  "
              + (f"(perhatian: {st['di chapter latih']} balon di chapter latih pengenal/asosiasi -> terlalu optimis)"
                 if st["di chapter latih"] else "(semua di chapter uji)"))


def avg_link(D, t):
    """average linkage sampai jarak rata-rata antar kelompok > t. D: matriks jarak (n x n) -> label kelompok."""
    n = len(D)
    cl = {i: [i] for i in range(n)}
    S = D.copy().astype(np.float64); np.fill_diagonal(S, np.inf)
    act = list(range(n))
    while len(act) > 1:
        sub = S[np.ix_(act, act)]
        k = np.argmin(sub); x, y = act[k // len(act)], act[k % len(act)]
        if S[x, y] > t:
            break
        nx, ny = len(cl[x]), len(cl[y])
        for c in act:
            if c not in (x, y):
                S[x, c] = S[c, x] = (S[x, c] * nx + S[y, c] * ny) / (nx + ny)
        cl[x] += cl.pop(y); act.remove(y)
        S[y, :] = S[:, y] = np.inf
    lab = np.zeros(n, int)
    for z, m in enumerate(cl.values()):
        lab[m] = z
    return lab


def fitur(net, items, classes, dev, kepala=None):
    """embedding ConvNeXt sebelum lapisan terakhir + probabilitas kelas."""
    head, net.classifier[2] = net.classifier[2], nn.Identity()
    net.eval()
    dl = torch.utils.data.DataLoader(DS(items, classes, kepala=kepala), batch_size=128, num_workers=6)
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, _, _ in dl:
            out.append(net(x.to(dev)).float().cpu().numpy())
    net.classifier[2] = head
    E = np.vstack(out)
    with torch.no_grad():
        P = (torch.tensor(E) @ head.weight.float().cpu().T + head.bias.float().cpu()).softmax(1).numpy()
    return E, P


def pilih_chapter(spec, ada):
    """'ch191-ch217,ch220' -> chapter yang ada di output_speaker_vf."""
    out = []
    for part in (spec or "").split(","):
        part = part.strip()
        if "-" in part:
            x, y = part.split("-")
            out += [c for c in ada if x <= c <= y]
        elif part:
            out.append(part) if part in ada else print(f"PERINGATAN: {part} tidak ada di output_speaker_vf")
    return sorted(set(out))


def contoh(G):
    """kotak galeri yang tampil di lembar, urutan = nomor kotak di lembar (semua bila <= CONTOH_MAKS)."""
    ent = G["ent"]
    if len(ent) <= CONTOH_MAKS:
        return ent
    return [ent[round(q * (len(ent) - 1) / (CONTOH_MAKS - 1))] for q in range(CONTOH_MAKS)]


def nama_galeri(G):
    if not G["aktif"] or not G["ent"]:
        return LAIN                                      # masih kandidat (baru di 1 chapter)
    return G["nama"] or f"baru#{G['id']}"


def chapter(a):
    """langkah 1 + 2 (lihat docstring): kelompok per chapter + galeri tokoh baru yang disimpan antar-run."""
    import csv
    st_path = Path(a.galeri_baru).with_suffix(".json"); vec_path = st_path.with_suffix(".npz")
    out_path = Path(a.hasil) if a.hasil else D / "ident_chapter.json"
    sheet = Path(a.lembar); csv_path = sheet / "nama_galeri.csv"
    for p in (st_path, out_path):
        p.parent.mkdir(parents=True, exist_ok=True)
    gab = bool(a.out_kepala)
    st = json.load(open(st_path, encoding="utf-8")) if st_path.exists() and not a.ulang else \
        {"model": a.out, "model_kepala": a.out_kepala, "chapters": [], "galeri": []}
    if (st["model"], st.get("model_kepala")) != (a.out, a.out_kepala):
        print(f"PERINGATAN: galeri dibangun dengan {st['model']} / {st.get('model_kepala')}, sekarang {a.out} / "
              f"{a.out_kepala} (kemiripan bisa tidak sebanding)")
    z = np.load(vec_path) if vec_path.exists() and not a.ulang else None
    if z is not None and gab != ("K" in z):
        raise SystemExit(f"{vec_path} dibuat {'dengan' if 'K' in z else 'tanpa'} --out_kepala; pakai --ulang atau "
                         f"--galeri_baru lain")
    vec = {} if z is None else {str(k): tuple(r) for k, *r in zip(z["keys"], z["C"], z["M"], *((z["K"], z["H"]) if gab else ()))}
    mu_c, mu_m = (None, None) if z is None else (z["mu_c"], z["mu_m"])
    mu_k = z["mu_k"] if z is not None and gab else None
    pred = json.load(open(out_path, encoding="utf-8")) if out_path.exists() and not a.ulang else {}

    if csv_path.exists():                                # nama dari pengguna (dicocokkan id + kotak pertama)
        n_nama = n_kel = 0
        for r in csv.DictReader(open(csv_path, encoding="utf-8-sig")):
            g = int(r["galeri"])
            if g >= len(st["galeri"]) or not st["galeri"][g]["ent"] or st["galeri"][g]["ent"][0] != r["kotak_pertama"]:
                print(f"PERINGATAN: baris galeri {g} di {csv_path} tidak cocok dengan galeri tersimpan, dilewati")
                continue
            G = st["galeri"][g]
            nm = r["nama"].strip()
            nm = LAIN if nm.lower() in FIGURAN_KATA else nm or None
            n_nama += G["nama"] != nm
            G["nama"] = nm
            tampak = contoh(G)                           # nomor kotak di lembar -> kotak; dikeluarkan dari galeri
            ex = {tampak[int(x) - 1] for x in (r.get("keluarkan") or "").replace(" ", "").split(",")
                  if x.isdigit() and 1 <= int(x) <= len(tampak)}
            if ex:
                G["ent"] = [k for k in G["ent"] if k not in ex]
                G.setdefault("keluar", []).extend(sorted(ex))
                G["ch"] = sorted({k.split("|")[0] for k in G["ent"]})
                for k in ex:
                    pred[k] = [LAIN, 0.0, "dikeluarkan"]; vec.pop(k, None)
                n_kel += len(ex)
        print(f"nama galeri dari {csv_path}: {n_nama} berubah, {n_kel} kotak dikeluarkan")

    files = {f.stem: f for f in sorted(Path("output_speaker_vf").glob("ch*.json"))}
    want = pilih_chapter(a.ch, list(files))
    baru = [c for c in want if c not in st["chapters"]]
    if len(baru) < len(want):
        print(f"sudah dibaca, dilewati: {', '.join(c for c in want if c in st['chapters'])} (pakai --ulang untuk mulai dari awal)")
    if baru:
        if "ch173" in baru:
            print("PERINGATAN: ch173 adalah chapter uji buta")
        net, cls = muat(a.out, KEPALA if not gab else None)
        li = cls.index(LAIN)
        Em = np.load(D / "box_emb.npy")
        bkey = {tuple(k): n for n, k in enumerate(json.load(open(D / "box_index.json", encoding="utf-8")))}
        boxes = [{"key": [c, j, i], "panel": p["panel"], "box": m["box"], "name": cls[0]} for c in baru
                 for j, p in enumerate(json.loads(files[c].read_text(encoding="utf-8"))["panels"])
                 for i, m in enumerate(p.get("magi_characters") or [])]
        F_, P = fitur(net, boxes, cls, "cuda", None if gab else KEPALA)
        if gab:                                          # kepala dulu: model kepala untuk kotak dengan kepala jelas
            netk, clsk = muat(a.out_kepala, KEPALA)
            assert clsk == cls, "--out dan --out_kepala harus dilatih dengan kelas yang sama"
            Fk, Pk = fitur(netk, boxes, cls, "cuda", KEPALA)
            H = np.array([bool(kepala_jelas(KEPALA.get("|".join(map(str, b["key"]))), b["box"])) for b in boxes], np.float32)
            P = np.where(H[:, None] > 0, 0.5 * P + 0.5 * Pk, P)
            if mu_k is None:
                mu_k = Fk[H > 0].mean(0)
            Ek = (Fk - mu_k) / np.linalg.norm(Fk - mu_k, axis=1, keepdims=True)
        if mu_c is None:                                 # pusat embedding dibekukan saat galeri pertama dibuat
            if len(boxes) >= PUSAT_MIN:                  # dari chapter yang dibaca (uji: kemurnian 92% vs 88% sampel umum)
                mu_c = F_.mean(0)
            else:
                allk = [(f.stem, p["panel"], m["box"]) for f in files.values()
                        for p in json.loads(f.read_text(encoding="utf-8"))["panels"] for m in p.get("magi_characters") or []]
                smp = random.Random(0).sample(allk, min(3000, len(allk)))
                F0, _ = fitur(net, [{"key": [c, 0, 0], "panel": p, "box": b, "name": cls[0]} for c, p, b in smp], cls, "cuda",
                              None if gab else KEPALA)
                mu_c = F0.mean(0)
                print(f"PERINGATAN: run pertama hanya {len(boxes)} kotak (< {PUSAT_MIN}); pusat embedding dari sampel semua "
                      f"chapter -> galeri sedikit kurang murni. Lebih baik run pertama >= ~10 chapter.")
            mu_m = Em.mean(0)
        Ec = (F_ - mu_c) / np.linalg.norm(F_ - mu_c, axis=1, keepdims=True)
        M = np.zeros((len(boxes), Em.shape[1]), np.float32)
        tanpa = 0
        for n, b in enumerate(boxes):
            k = bkey.get(tuple(b["key"]))
            if k is None:
                tanpa += 1
            else:
                v = Em[k] - mu_m; M[n] = v / np.linalg.norm(v)
        if tanpa:
            print(f"PERINGATAN: {tanpa}/{len(boxes)} kotak belum punya embedding MAGI (jalankan embed_boxes.py) -> "
                  f"pengelompokan hanya memakai ConvNeXt untuk kotak itu")
        keys = ["|".join(map(str, b["key"])) for b in boxes]
        FT = (Ec, M, Ek, H) if gab else (Ec, M)          # fitur per kotak (urutan sama dengan isi vec)
        SIM = lambda x, y: kemiripan(tuple(f[x] for f in FT), tuple(f[y] for f in FT))
        conf, top = P.max(1), P.argmax(1)
        stat = Counter()
        for ch in baru:
            ids = np.array([n for n, b in enumerate(boxes) if b["key"][0] == ch])
            if len(ids) == 0:
                st["chapters"].append(ch); continue
            Dm = 1 - SIM(ids, ids)
            pan = np.array([boxes[n]["key"][1] for n in ids])
            Dm[pan[:, None] == pan[None, :]] += 1.0             # satu panel -> biasanya orang berbeda
            np.fill_diagonal(Dm, 0)
            L = avg_link(Dm, KLP_JARAK)
            for c in sorted(set(L)):
                mem = ids[L == c]
                vote = Counter()
                for n in mem:
                    if conf[n] >= a.yakin:
                        vote[top[n]] += conf[n]
                known, share = None, 0
                if vote:
                    b, vb = vote.most_common(1)[0]
                    share = vb / sum(vote.values())
                    if share >= KLP_SUARA and b != li:
                        known = cls[b]
                rest = []
                for n in mem:
                    if conf[n] >= a.yakin and (known or top[n] != li):
                        pred[keys[n]] = [cls[top[n]], round(float(conf[n]), 4), "klasifier"]
                    elif known:
                        pred[keys[n]] = [known, round(float(share), 4), "kelompok"]
                    else:
                        rest.append(n)
                stat["kelompok dikenal" if known else "kelompok tak dikenal"] += 1
                if not rest:
                    continue
                rest = np.array(rest)
                best, bs = None, -1
                for G in st["galeri"]:
                    if ch in G["ch"] or not G["ent"]:
                        continue                                # galeri dari chapter yang sama = orang lain
                    ent = G["ent"][-GAL_N:]
                    s = kemiripan(tuple(f[rest] for f in FT), tuple(np.array([vec[k][z] for k in ent])
                                                                    for z in range(len(FT)))).max(1).mean()
                    if s > bs:
                        best, bs = G, s
                if best is not None and bs >= GAL_COCOK:
                    G = best; s_ = round(float(bs), 4)
                    G["ch"].append(ch); G["aktif"] = G["aktif"] or len(G["ch"]) >= 2
                    stat["masuk galeri"] += 1
                elif len(rest) >= GAL_MIN:
                    G = {"id": len(st["galeri"]), "ent": [], "ch": [ch], "aktif": False, "nama": None}
                    st["galeri"].append(G); s_ = 1.0
                    stat["kandidat galeri baru"] += 1
                else:
                    for n in rest:
                        pred[keys[n]] = [cls[top[n]], round(float(conf[n]), 4), "klasifier"]
                    continue
                for n in rest:
                    G["ent"].append(keys[n]); vec[keys[n]] = tuple(f[n] for f in FT)
                    pred[keys[n]] = [None, s_, f"galeri#{G['id']}"]
            st["chapters"].append(ch)
        st["chapters"].sort()
        print(f"{len(baru)} chapter, {len(boxes)} kotak | " + ", ".join(f"{k} {v}" for k, v in stat.items()))
        ent = [k for G in st["galeri"] for k in G["ent"]]
        kol = lambda z, dim: np.array([vec[k][z] for k in ent] or np.zeros((0,) + dim))
        np.savez(vec_path, keys=np.array(ent, dtype=str), C=kol(0, (Ec.shape[1],)), M=kol(1, (M.shape[1],)), mu_c=mu_c, mu_m=mu_m,
                 **({"K": kol(2, (Ek.shape[1],)), "H": kol(3, ()), "mu_k": mu_k} if gab else {}))
    for k, v in pred.items():                                   # nama galeri terbaru (aktif / dinamai pengguna)
        if v[2].startswith("galeri#"):
            v[0] = nama_galeri(st["galeri"][int(v[2][7:])])
    json.dump(st, open(st_path, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(pred, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
    act = [G for G in st["galeri"] if G["aktif"] and G["ent"]]
    print(f"{len(st['chapters'])} chapter dibaca | galeri aktif {len(act)} (dinamai {sum(bool(G['nama']) for G in act)}), "
          f"kandidat {len(st['galeri']) - len(act)} | {len(pred)} kotak -> {out_path}")
    print("  nama per kotak:", dict(Counter(v[2].split("#")[0] for v in pred.values())))
    lembar_galeri(st, vec, act, sheet, csv_path)


def lembar_galeri(st, vec, act, sheet, csv_path):
    """lembar penamaan galeri aktif (yang belum dinamai di depan) + nama_galeri.csv."""
    import csv, shutil, sys
    sys.path.insert(0, ".")
    from PIL import ImageDraw
    import make_cards as MC
    sheet.mkdir(parents=True, exist_ok=True)
    if csv_path.exists() and any(r["nama"].strip() for r in csv.DictReader(open(csv_path, encoding="utf-8-sig"))):
        shutil.copy(csv_path, csv_path.with_name(f"backup_{time.strftime('%Y%m%d_%H%M%S')}_{csv_path.name}"))
    for f in sheet.glob("lembar_*.png"):
        f.unlink()
    act = sorted(act, key=lambda G: (bool(G["nama"]), G["id"]))
    nf = len(next(iter(vec.values()))) if vec else 2
    stack = {G["id"]: tuple(np.array([vec[k][z] for k in G["ent"][-GAL_N:]]) for z in range(nf)) for G in act}
    mirip = {}
    for G in act:                                               # saran: galeri lain yang paling mirip (bukan chapter sama)
        sc = []
        for H in act:
            if H is G or set(G["ch"]) & set(H["ch"]):
                continue
            S_ = kemiripan(stack[G["id"]], stack[H["id"]])
            sc.append((0.5 * (S_.max(1).mean() + S_.max(0).mean()), H))
        mirip[G["id"]] = sorted(sc, key=lambda x: -x[0])[:2]
    tampil = lambda G: "figuran" if G["nama"] == LAIN else G["nama"]
    saran = lambda G: "; ".join(f"#{H['id']}" + (f" ({tampil(H)})" if H["nama"] else "") + f" {s:.2f}"
                                for s, H in mirip[G["id"]])
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["galeri", "kotak_pertama", "chapter", "kotak", "mirip_dengan", "nama", "keluarkan", "catatan"])
        for G in act:
            w.writerow([G["id"], G["ent"][0], ",".join(G["ch"]), len(G["ent"]), saran(G),
                        tampil(G) or "", "", ""])
    fb, fs = MC.load_font(22), MC.load_font(15)
    TW, TH, K = 150, 200, 8
    rows = []
    for G in act:
        ent, pick = G["ent"], contoh(G)
        nb = (len(pick) + K - 1) // K
        row = Image.new("RGB", (K * (TW + 6) + 6, nb * TH + 60), "white")
        d = ImageDraw.Draw(row)
        nm = tampil(G) or "BELUM DINAMAI"
        lihat = "" if len(pick) == len(ent) else f" (tampil {len(pick)})"
        d.text((6, 4), f"#{G['id']}  {nm}  | {len(ent)} kotak{lihat}, {len(G['ch'])} chapter", fill="black", font=fb)
        d.text((6, 32), "mirip: " + (saran(G) or "-"), fill="#555", font=fs)
        for z, k in enumerate(pick):
            c, j, i = k.split("|")
            p = json.loads((Path("output_speaker_vf") / f"{c}.json").read_text(encoding="utf-8"))["panels"][int(j)]
            im = Image.open(Path("panels") / c / p["panel"]).convert("RGB")
            x1, y1, x2, y2 = p["magi_characters"][int(i)]["box"]
            px, py = (x2 - x1) * 0.1, (y2 - y1) * 0.1
            im = im.crop((max(0, int(x1 - px)), max(0, int(y1 - py)), min(im.width, int(x2 + px)), min(im.height, int(y2 + py))))
            im.thumbnail((TW, TH - 18))
            x, y = 6 + z % K * (TW + 6), 56 + z // K * TH
            row.paste(im, (x, y))
            d.text((x, y + TH - 18), f"{z + 1}  {c}", fill="#666", font=fs)   # nomor untuk kolom keluarkan
        rows.append(row)
    PER = 6
    for s in range(0, len(rows), PER):
        part = rows[s:s + PER]
        S_ = Image.new("RGB", (part[0].width, sum(r.height + 8 for r in part)), "#ccc")
        y = 0
        for r in part:
            S_.paste(r, (0, y)); y += r.height + 8
        S_.save(sheet / f"lembar_{s // PER + 1:02d}.png")
    print(f"lembar penamaan: {len(act)} galeri ({sum(not G['nama'] for G in act)} belum dinamai), "
          f"{(len(rows) + PER - 1) // PER} lembar -> {sheet} | isi kolom nama di {csv_path}")


def gallery_baseline(items, classes):
    import sys
    sys.argv = ["weak_assoc.py"]
    g = {}
    exec(open("weak_assoc.py", encoding="utf-8").read().split("rows = {s:")[0], g)
    prob = np.zeros((len(items), len(classes)), dtype=np.float32)
    for n, it in enumerate(items):
        k = g["key"].get(tuple(it["key"]))
        if k is None:
            continue
        s = g["box_scores"](it["key"][0], [k], True)[0]
        for z, nm in enumerate(g["IDS"]):
            if nm in classes:
                prob[n, classes.index(nm)] = s[z]
    e = np.exp((prob - prob.max(1, keepdims=True)) * 20)            # skor -> pseudo-prob hanya untuk ambang
    return e / e.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["linear", "train", "eval", "label", "koreksi", "chapter"])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--out", default=str(D / "ident_convnext.pt"))
    ap.add_argument("--hold", help="blok chapter uji utuh, mis. ch191-ch217")
    ap.add_argument("--pred_out", default=str(D / "ident_pred.json"))
    ap.add_argument("--yakin", type=float, default=0.7, help="label: di bawah ini klasifier dianggap tidak yakin")
    ap.add_argument("--katalog", action="store_true", help="label: aktifkan langkah katalog tokoh baru (eksperimen)")
    ap.add_argument("--tebakan", help="koreksi: jsonl tebakan 32B (scene_eval.py, mode seq/gold/infer)")
    ap.add_argument("--hasil", help="koreksi: jsonl keluaran (default: <tebakan>_koreksi.jsonl); "
                                    "chapter: json keluaran (default: assoc_data/ident_chapter.json)")
    ap.add_argument("--yakin_assoc", type=float, default=0.9, help="koreksi: keyakinan minimal model asosiasi")
    ap.add_argument("--ch", help="chapter: chapter yang dibaca, mis. ch218-ch220,ch225")
    ap.add_argument("--galeri_baru", default=str(D / "galeri_baru.json"), help="chapter: simpanan galeri tokoh baru")
    ap.add_argument("--lembar", default="annotations/galeri_baru", help="chapter: folder lembar penamaan galeri")
    ap.add_argument("--ulang", action="store_true", help="chapter: abaikan galeri/hasil tersimpan, mulai dari awal")
    ap.add_argument("--label_asosiasi", action="store_true",
                    help="tambah label kotak dari model asosiasi untuk tokoh tanpa contoh galeri (lihat labels())")
    ap.add_argument("--kepala", help="kepala.json (deteksi_kepala.py): crop kepala terpilih, bukan kotak utuh")
    ap.add_argument("--out_kepala", help="label/chapter: model kepala (dilatih --kepala); --out = model kotak utuh -> "
                    "gabungan (rata-rata probabilitas + kemiripan kepala) untuk kotak berkepala jelas")
    a = ap.parse_args()
    global HOLD, LABEL_ASOSIASI, KEPALA
    HOLD = tuple(a.hold.split("-")) if a.hold else None
    LABEL_ASOSIASI = a.label_asosiasi
    KEPALA = json.load(open(a.kepala, encoding="utf-8")) if a.kepala else None
    if a.out_kepala and not KEPALA:
        raise SystemExit("--out_kepala butuh --kepala")
    if a.cmd == "koreksi":
        koreksi(a)
        return
    if a.cmd == "chapter":
        chapter(a)
        return
    items, classes = data()
    if a.cmd == "label":
        net, cls_ = muat(a.out, KEPALA if not a.out_kepala else None)
        ck = {"classes": cls_}
        allb = [{"key": [f.stem, j, i], "panel": p["panel"], "box": m["box"], "name": ck["classes"][0]}
                for f in sorted(Path("output_speaker_vf").glob("ch*.json"))
                for j, p in enumerate(json.loads(f.read_text(encoding="utf-8"))["panels"])
                for i, m in enumerate(p.get("magi_characters") or [])]
        prob = predict(net, allb, ck["classes"], "cuda", KEPALA if not a.out_kepala else None)
        if a.out_kepala:                                 # kepala dulu: rata-rata dengan model kepala bila kepala jelas
            netk, clsk = muat(a.out_kepala, KEPALA)
            assert clsk == cls_, "--out dan --out_kepala harus dilatih dengan kelas yang sama"
            H = np.array([bool(kepala_jelas(KEPALA.get("|".join(map(str, it["key"]))), it["box"])) for it in allb])
            prob = np.where(H[:, None], 0.5 * prob + 0.5 * predict(netk, allb, cls_, "cuda", KEPALA), prob)
            print(f"gabungan kotak utuh + kepala: {H.mean():.0%} kotak berkepala jelas")
        kat = {} if not a.katalog else katalog_pred(ck["classes"], labels(), [it["key"] for it in allb], prob, a.yakin)
        out = {}
        for z, (it, q) in enumerate(zip(allb, prob)):
            out["|".join(map(str, it["key"]))] = [kat[z][0], round(kat[z][1], 4), "katalog"] if z in kat else \
                [ck["classes"][int(q.argmax())], round(float(q.max()), 4), "klasifier"]
        print("dinamai lewat katalog:", dict(Counter(v[0] for v in out.values() if v[2] == "katalog").most_common()))
        json.dump(out, open(a.pred_out, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"{len(out)} kotak -> {a.pred_out}")
        return
    sp = {s: [it for it in items if it["split"] == s] for s in ("train", "val", "test")}
    print(f"{len(classes)} kelas | latih {len(sp['train'])} | val {len(sp['val'])} | uji {len(sp['test'])} "
          f"(cluster {sum(it['src'] == 'cluster' for it in sp['test'])})", flush=True)
    dev = "cuda"
    if a.cmd == "linear":
        E = np.load(D / "box_emb.npy")
        key = {tuple(k): n for n, k in enumerate(json.load(open(D / "box_index.json", encoding="utf-8")))}
        X = {s: torch.tensor(E[[key[tuple(it["key"])] for it in sp[s]]]) for s in sp}
        Y = {s: torch.tensor([classes.index(it["name"]) for it in sp[s]]) for s in sp}
        lin = nn.Linear(X["train"].shape[1], len(classes))
        opt = torch.optim.AdamW(lin.parameters(), lr=1e-2, weight_decay=1e-3)
        for _ in range(500):
            loss = F.cross_entropy(lin(X["train"] * 10), Y["train"]); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            report(sp["test"], classes, lin(X["test"] * 10).softmax(1).numpy(), "linear di atas embedding MAGI")
        report(sp["test"], classes, gallery_baseline(sp["test"], classes), "pembanding galeri (kNN, tanpa latih)")
        return
    if a.cmd == "train":
        if KEPALA:                                   # kotak berisi beberapa kepala tanpa pemenang jelas: tidak dilatih
            ragu = [it for it in sp["train"] if KEPALA.get("|".join(map(str, it["key"])), {}).get("pilih")
                    and not kepala_jelas(KEPALA["|".join(map(str, it["key"]))], it["box"])]
            sp["train"] = [it for it in sp["train"] if it not in ragu]
            print(f"--kepala: {len(ragu)} kotak latih dengan kepala ragu dikeluarkan -> latih {len(sp['train'])}", flush=True)
        net = model(len(classes)).to(dev).to(memory_format=torch.channels_last)
        cnt = Counter(it["name"] for it in sp["train"])
        w = torch.tensor([(len(sp["train"]) / len(classes) / cnt[c]) ** 0.5 for c in classes], device=dev)   # kelas jarang diberi bobot
        dl = torch.utils.data.DataLoader(DS(sp["train"], classes, True, KEPALA), batch_size=a.bs, shuffle=True, num_workers=6,
                                         drop_last=True, persistent_workers=True)
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(dl), pct_start=0.1)
        best, t0 = -1, time.time()
        for ep in range(a.epochs):
            net.train()
            for x, y, _ in dl:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = net(x.to(dev, memory_format=torch.channels_last))
                loss = F.cross_entropy(out.float(), y.to(dev), weight=w, label_smoothing=0.1)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            prob = predict(net, sp["val"], classes, dev, KEPALA)
            v = (prob.argmax(1) == np.array([classes.index(it["name"]) for it in sp["val"]])).mean()
            print(f"== epoch {ep + 1}: val {v:.1%} | loss {loss.item():.3f} | {(time.time() - t0) / 60:.1f} menit", flush=True)
            if v > best:
                best = v
                torch.save({"state": net.state_dict(), "classes": classes, "kepala": bool(KEPALA)}, a.out)
        print(f"selesai; val terbaik {best:.1%}", flush=True)
    net, _ = muat(a.out, KEPALA)
    prob = predict(net, sp["test"], classes, dev, KEPALA)
    report(sp["test"], classes, prob, "uji " + Path(a.out).stem)
    if HOLD:
        blk = np.array([HOLD[0] <= it["key"][0] <= HOLD[1] for it in sp["test"]])
        for nm, m in ((f"blok {a.hold} saja", blk), ("chapter uji di luar blok", ~blk)):
            report([it for it, b in zip(sp["test"], m) if b], classes, prob[m], nm)


def muat(path, kepala):
    """(net, kelas) dari checkpoint; peringatan bila crop (kepala / kotak utuh) tidak sama dengan saat latih."""
    ck = torch.load(path, map_location="cuda")
    if ck.get("kepala", False) != bool(kepala):
        print(f"PERINGATAN: {path} dilatih {'dengan' if ck.get('kepala') else 'tanpa'} crop kepala, sekarang "
              f"{'dengan' if kepala else 'tanpa'}")
    net = model(len(ck["classes"]), pretrained=False).to("cuda"); net.load_state_dict(ck["state"])
    return net, ck["classes"]


def kemiripan(A, B):
    """A, B: (ConvNeXt kotak utuh, MAGI[, ConvNeXt kepala, ada kepala jelas 0/1]) per baris, sudah dinormalkan ->
    matriks kemiripan = rata-rata komponen; komponen kepala hanya dihitung bila KEDUA kotak punya kepala jelas."""
    s = A[0] @ B[0].T + A[1] @ B[1].T
    if len(A) < 4:
        return s / 2
    hh = np.outer(A[3], B[3])
    return (s + hh * (A[2] @ B[2].T)) / (2 + hh)


def predict(net, items, classes, dev, kepala=None):
    net.eval()
    dl = torch.utils.data.DataLoader(DS(items, classes, kepala=kepala), batch_size=128, num_workers=6)
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, _, _ in dl:
            out.append(net(x.to(dev)).float().softmax(1).cpu().numpy())
    return np.vstack(out)


if __name__ == "__main__":
    main()
