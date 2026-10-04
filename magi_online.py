"""
magi_online.py — proses panel satu per satu berurutan; setiap wajah baru
yang tidak cocok siapa pun di bank langsung didaftarkan sebagai identitas
baru dan dipakai untuk mencocokkan panel-panel berikutnya.

Beda dari magi_speaker.py: di situ Magi memproses satu chapter sekaligus
lewat do_chapter_wide_prediction dan bank harus lengkap di awal. Di sini
deteksi per-panel (predict_detections_and_associations) dan pencocokan
identitas dilakukan sendiri secara berurutan, jadi bank benar-benar
tumbuh sambil berjalan.

Embedding wajah pakai ragavsachdeva/magiv2-crop-embedder — model
domain-spesifik yang sama yang dipakai Magi secara internal, BUKAN
embedding generik. Jauh lebih andal untuk kasus ini dibanding
crop_other_characters.py versi ResNet18.

Karakter yang sudah punya nama (dari characters/) dipakai sebagai
starting point. Wajah baru yang tidak cocok siapa pun diberi nama
sementara "char_01", "char_02", dst — lu tinggal rename setelah
selesai, atau proses ulang chapter yang sama dengan bank yang sudah
diperbarui untuk hasil yang lebih konsisten.

Contoh pakai:
  python magi_online.py \
      --pages    panels/ch006 \
      --chars    characters \
      --ocr-json output/ch006.json \
      --out      output/ch006_online.json \
      --thresh   0.75
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}


def read_image_np(path):
    with open(path, "rb") as f:
        return np.array(Image.open(f).convert("L").convert("RGB"))


def crop_box(image_arr, box, pad=8):
    H, W = image_arr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box[:4]]
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(W, x2 + pad), min(H, y2 + pad)
    if x2 <= x1 or y2 <= y1:
        return None
    return Image.fromarray(image_arr[y1:y2, x1:x2])


def containment(inner, outer):
    ax1, ay1, ax2, ay2 = inner
    bx1, by1, bx2, by2 = outer
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area = (ax2 - ax1) * (ay2 - ay1)
    return inter / area if area > 0 else 0.0


def apply_character_keep(res, keep):
    """
    Pertahankan hanya karakter pada indeks `keep`, lalu remap semua indeks
    yang menunjuk ke list characters.

    PENTING: text_character_associations menyimpan INDEKS ke list characters.
    Menghapus elemen tanpa remap membuat asosiasi speaker menunjuk ke
    karakter yang salah — dan kesalahan itu senyap, tidak memunculkan error.
    """
    n = len(res.get("characters", []))
    if len(keep) == n:
        return
    remap = {old: new for new, old in enumerate(keep)}

    res["characters"] = [res["characters"][i] for i in keep]
    for k in ("character_scores", "character_cluster_labels"):
        if k in res:
            res[k] = [res[k][i] for i in keep]

    res["text_character_associations"] = [
        [int(t), remap[int(c)]]
        for t, c in res.get("text_character_associations", [])
        if int(c) in remap
    ]
    res["character_character_associations"] = [
        [remap[int(a)], remap[int(b)]]
        for a, b in res.get("character_character_associations", [])
        if int(a) in remap and int(b) in remap
    ]


def build_face_gate(conf, level):
    """
    Kembalikan fungsi(PIL.Image) -> (ada_wajah, bbox_terbaik | None).

    bbox dalam koordinat crop, bukan koordinat halaman. Dipakai dua hal:
    menyaring crop tanpa wajah, DAN memotong ulang ke area wajah supaya
    embedding tidak didominasi baju/pose/latar.

    Mengembalikan None (fungsi-nya) kalau imgutils tidak terpasang.
    """
    try:
        from imgutils.detect import detect_faces
    except ImportError:
        print("PERINGATAN: dghs-imgutils tidak terpasang, face filter DIMATIKAN.")
        print("            Bank identitas akan tercemar figuran kerumunan.")
        print("            Pasang dengan: pip install dghs-imgutils")
        return None

    def gate(pil_img):
        try:
            dets = detect_faces(pil_img, level=level, conf_threshold=conf)
        except Exception as e:
            # Gagal deteksi != tidak ada wajah. Lolos-kan tanpa bbox supaya
            # kegagalan teknis tidak diam-diam menghapus karakter asli.
            print(f"  face detector error ({e}), crop diloloskan")
            return True, None
        if not dets:
            return False, None
        best = max(dets, key=lambda d: d[2])
        return True, [float(v) for v in best[0][:4]]

    return gate


def face_region(crop, fbox, scale):
    """
    Potong `crop` ke area wajah `fbox`, diperluas `scale` kali dari pusatnya.

    scale 1.0 = bbox wajah persis (dagu/rambut sering terpotong).
    scale 1.6 = menyertakan rambut dan garis rahang, yang biasanya justru
    ciri pembeda paling kuat di gaya manhwa.
    """
    if fbox is None:
        return crop
    W, H = crop.size
    x1, y1, x2, y2 = fbox
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    hw, hh = (x2 - x1) * scale / 2.0, (y2 - y1) * scale / 2.0
    nx1, ny1 = int(max(0, cx - hw)), int(max(0, cy - hh))
    nx2, ny2 = int(min(W, cx + hw)), int(min(H, cy + hh))
    if nx2 - nx1 < 8 or ny2 - ny1 < 8:
        return crop
    return crop.crop((nx1, ny1, nx2, ny2))


class GrowingBank:
    """
    Menyimpan BEBERAPA contoh embedding per identitas (bukan satu rata-rata),
    dibatasi max_exemplars per identitas (FIFO). Kecocokan dinilai dari
    similarity TERTINGGI ke exemplar mana pun milik identitas itu.

    Ini sengaja dibuat lebih ketat daripada rata-rata berjalan: rata-rata
    yang terus diperbarui gampang "bergeser" pelan-pelan ke arah wajah yang
    salah kalau ada satu-dua kecocokan meleset (concept drift), sampai
    akhirnya satu identitas berisi campuran beberapa orang. Dengan exemplar
    terpisah, satu kecocokan salah tidak merusak exemplar yang lain.

    margin: kalau similarity ke kandidat terbaik dan kedua-terbaik terlalu
    dekat, kecocokan ditandai ambigu (tetap diterima kalau di atas thresh,
    tapi confidence rendah -> perlu ditinjau manual).

    exemplar_thresh: ambang TERPISAH dan lebih tinggi untuk menambahkan
    exemplar baru. Alasannya, exemplar dibatasi max_exemplars secara FIFO:
    kalau satu identitas menerima puluhan crop, exemplar awal terdorong
    keluar dan digantikan yang baru. Satu crop orang lain yang lolos
    ambang pencocokan cukup untuk menanam exemplar asing, yang membuat
    crop orang itu makin mudah cocok berikutnya — identitas bergeser
    diam-diam. Dengan ambang ini, crop tetap boleh DICOCOKKAN di thresh,
    tapi hanya kecocokan yang benar-benar kuat dan tidak ambigu yang boleh
    MENGUBAH definisi identitasnya.
    """

    def __init__(self, thresh, margin=0.1, max_exemplars=4, next_id_start=1,
                 exemplar_thresh=None):
        self.thresh = thresh
        self.margin = margin
        self.max_exemplars = max_exemplars
        # None = perilaku lama (setiap kecocokan menambah exemplar)
        self.exemplar_thresh = exemplar_thresh
        self.names = []           # urutan kemunculan identitas
        self.exemplars = []       # list of list[np.array], sejajar dengan self.names
        self.n_exemplar_declined = 0
        self._next_id = next_id_start

    def seed(self, name, embeddings):
        """Daftarkan identitas awal dari character bank yang sudah ada."""
        embeddings = [e / np.linalg.norm(e) for e in embeddings]
        self.names.append(name)
        self.exemplars.append(list(embeddings)[: self.max_exemplars])

    def match_or_add(self, embedding):
        embedding = embedding / np.linalg.norm(embedding)

        if self.names:
            best_per_identity = []
            for exs in self.exemplars:
                sims = [embedding @ e for e in exs]
                best_per_identity.append(max(sims) if sims else -1.0)
            order = np.argsort(best_per_identity)[::-1]
            top1_i = int(order[0])
            top1 = best_per_identity[top1_i]
            top2 = best_per_identity[int(order[1])] if len(order) > 1 else -1.0

            if top1 >= self.thresh:
                ambiguous = (top1 - top2) < self.margin

                if self.exemplar_thresh is None:
                    admit = True
                else:
                    admit = (top1 >= self.exemplar_thresh) and not ambiguous

                if admit:
                    exs = self.exemplars[top1_i]
                    exs.append(embedding)
                    if len(exs) > self.max_exemplars:
                        exs.pop(0)  # buang yang paling lama, bukan rata-ratakan
                else:
                    self.n_exemplar_declined += 1

                return self.names[top1_i], float(top1), False, ambiguous

        # tidak cocok siapa pun di atas ambang -> identitas baru
        new_name = f"char_{self._next_id:02d}"
        self._next_id += 1
        self.names.append(new_name)
        self.exemplars.append([embedding])
        return new_name, 1.0, True, False


def load_seed_bank(chars_dir: Path, embed_fn):
    bank_images, bank_names = {}, []
    for person in sorted(d for d in chars_dir.iterdir() if d.is_dir()):
        imgs = [Image.open(f) for f in sorted(person.iterdir()) if f.suffix.lower() in IMG_EXT]
        if imgs:
            bank_images[person.name] = imgs
            bank_names.append(person.name)
    return bank_images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", required=True)
    ap.add_argument("--chars", required=True, help="character bank awal (boleh kosong)")
    ap.add_argument("--ocr-json", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-crops", default=None,
                    help="folder untuk simpan crop tiap identitas (termasuk char_XX baru)")
    ap.add_argument("--thresh", type=float, default=0.82,
                    help="ambang cosine similarity untuk dianggap wajah yang sama. "
                         "Turunkan kalau identitas yang sama malah kepecah jadi char_XX baru. "
                         "Naikkan kalau beberapa orang beda malah tergabung 1 identitas "
                         "(default dinaikkan dari 0.75 karena masalah ini).")
    ap.add_argument("--margin", type=float, default=0.04,
                    help="selisih minimum similarity ke kandidat terbaik vs kedua-terbaik "
                         "supaya kecocokan dianggap yakin, bukan ambigu. Kecocokan ambigu "
                         "tetap diterima tapi dicetak sebagai peringatan untuk ditinjau.")
    ap.add_argument("--max-exemplars", type=int, default=6,
                    help="berapa contoh wajah disimpan per identitas (FIFO). Lebih banyak "
                         "= lebih tahan variasi pose/ekspresi tapi lebih lambat.")
    ap.add_argument("--exemplar-thresh", type=float, default=0.90,
                    help="ambang TERPISAH untuk menambahkan exemplar baru ke "
                         "identitas yang cocok. Crop dengan sim antara --thresh "
                         "dan angka ini tetap diberi nama identitas itu, tapi "
                         "tidak mengubah definisinya — mencegah identitas "
                         "bergeser diam-diam ke orang lain (concept drift). "
                         "Kecocokan ambigu juga tidak pernah menambah exemplar. "
                         "Set sama dengan --thresh untuk perilaku lama.")
    ap.add_argument("--match-thresh", type=float, default=0.5,
                    help="ambang containment kotak teks ke bbox YOLO")
    ap.add_argument("--char-score-thresh", type=float, default=0.55,
                    help="ambang confidence deteksi karakter Magi. Deteksi di bawah ini "
                         "dibuang sebelum embedding, jadi potongan tipis/sliver tidak "
                         "mencemari bank identitas. Set 0 untuk mematikan filter.")
    ap.add_argument("--min-char-size", type=int, default=0,
                    help="lebar DAN tinggi minimum bbox karakter dalam piksel. "
                         "0 = mati. Coba 80 kalau masih ada crop tipis yang lolos.")
    ap.add_argument("--no-face-filter", action="store_true",
                    help="matikan penyaringan wajah. Tanpa ini, crop tanpa wajah "
                         "(figuran kerumunan, close-up tangan) tidak masuk bank.")
    ap.add_argument("--face-conf", type=float, default=0.15,
                    help="conf_threshold face detector. 0.15 diukur di ch006: "
                         "25/25 figuran ditolak, nol false positive.")
    ap.add_argument("--face-level", default="s", choices=["n", "s", "m", "x"],
                    help="ukuran model face detector imgutils")
    ap.add_argument("--face-min-kpx", type=float, default=15.0,
                    help="crop di bawah luas ini (ribu piksel) langsung ditolak "
                         "tanpa memanggil face detector. Penghemat waktu; di ch006 "
                         "memangkas ~40 persen panggilan tanpa mengubah hasil.")
    ap.add_argument("--save-rejected", default=None,
                    help="folder untuk menyimpan crop yang ditolak face filter, "
                         "supaya bisa diaudit manual")
    ap.add_argument("--embed-region", default="full",
                    choices=["full", "face", "face-pad"],
                    help="wilayah yang di-embed. full = bbox badan dari Magi "
                         "(default, wajah sering cuma 1-8 persen luas crop, jadi "
                         "embedding didominasi baju/pose/latar). face = bbox wajah "
                         "persis. face-pad = bbox wajah diperluas --face-pad-scale "
                         "supaya rambut dan rahang ikut. Bandingkan ketiganya "
                         "sebelum memilih.")
    ap.add_argument("--face-pad-scale", type=float, default=1.6,
                    help="faktor perluasan bbox wajah untuk --embed-region face-pad")
    ap.add_argument("--min-face-px", type=int, default=0,
                    help="sisi terpendek bbox wajah minimum (piksel). Crop dengan "
                         "wajah lebih kecil ditolak: embedding dari wajah ~40px "
                         "praktis noise. 0 = mati. Coba 60, lalu cek folder "
                         "--save-rejected — kalau ada karakter penting di situ, "
                         "turunkan. Diukur pada bbox wajah asli, bukan hasil "
                         "perluasan face-pad.")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--max-pages", type=int, default=0)
    args = ap.parse_args()

    pages_dir = Path(args.pages)
    page_files = sorted(f for f in pages_dir.iterdir() if f.suffix.lower() in IMG_EXT)
    if args.max_pages:
        page_files = page_files[: args.max_pages]
    if not page_files:
        raise SystemExit(f"Tidak ada gambar di {pages_dir}")

    ocr_data = json.loads(Path(args.ocr_json).read_text(encoding="utf-8"))
    by_panel = {p["panel"]: p for p in ocr_data["panels"]}

    import torch
    from transformers import AutoModel

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("GPU tidak tersedia. Pakai --device cpu untuk uji coba kecil.")

    print("Memuat magiv2-crop-embedder...")
    embedder = AutoModel.from_pretrained(
        "ragavsachdeva/magiv2-crop-embedder", trust_remote_code=True
    ).to(args.device).eval()

    def embed(pil_images):
        if not pil_images:
            return np.zeros((0, 768))
        with torch.no_grad():
            out = embedder(pil_images)
        return out.cpu().numpy()

    print("Memuat Magi v2 (deteksi per-panel)...")
    detector = AutoModel.from_pretrained(
        "ragavsachdeva/magiv2", trust_remote_code=True
    ).to(args.device).eval()

    # ── Seed bank dari characters/ yang sudah ada ──
    bank = GrowingBank(thresh=args.thresh, margin=args.margin,
                       max_exemplars=args.max_exemplars,
                       exemplar_thresh=args.exemplar_thresh)
    seed_images = load_seed_bank(Path(args.chars), embed)
    for name, imgs in seed_images.items():
        embs = embed(imgs)
        bank.seed(name, embs)
        print(f"  seed: {name} ({len(imgs)} gambar)")
    n_seed = len(bank.names)
    print(f"{n_seed} identitas awal, {len(page_files)} panel akan diproses berurutan.\n")

    crops_root = Path(args.save_crops) if args.save_crops else None
    if crops_root:
        crops_root.mkdir(parents=True, exist_ok=True)

    if args.no_face_filter:
        face_gate = None
        print("Face filter DIMATIKAN — figuran kerumunan akan masuk bank.")
    else:
        print(f"Memuat face detector (conf={args.face_conf}, level={args.face_level})...")
        face_gate = build_face_gate(args.face_conf, args.face_level)

    total_faces = 0
    total_chars_dropped = 0
    total_faceless_dropped = 0
    total_tinyface_dropped = 0
    total_matched_bubbles = 0
    new_identities_log = []
    ambiguous_log = []

    for page_file in page_files:
        img_arr = read_image_np(page_file)
        pil_full = Image.fromarray(img_arr)

        with torch.no_grad():
            res = detector.predict_detections_and_associations([img_arr])[0]

        # ── Tahap 1: buang deteksi berskor rendah / terlalu kecil ──
        n_before = len(res.get("characters", []))
        if n_before:
            scores = res.get("character_scores", [1.0] * n_before)

            def _keep(i):
                if scores[i] < args.char_score_thresh:
                    return False
                if args.min_char_size > 0:
                    x1, y1, x2, y2 = [float(v) for v in res["characters"][i][:4]]
                    if (x2 - x1) < args.min_char_size or (y2 - y1) < args.min_char_size:
                        return False
                return True

            keep = [i for i in range(n_before) if _keep(i)]
            apply_character_keep(res, keep)
            total_chars_dropped += n_before - len(keep)

        char_boxes = res.get("characters", [])
        if not char_boxes:
            continue

        crops = []
        for box in char_boxes:
            c = crop_box(img_arr, box)
            crops.append(c if c is not None else pil_full)

        # ── Tahap 2: buang crop tanpa wajah (figuran kerumunan) ──
        # Diukur di ch006: 25/25 figuran ditolak tanpa satu pun false
        # positive, dengan biaya beberapa karakter asli ikut terlewat.
        # Untuk bank identitas trade-off ini disengaja — satu figuran yang
        # lolos jadi identitas sampah permanen, sedangkan karakter asli yang
        # terlewat masih bisa terdaftar di panel berikutnya.
        if face_gate is not None:
            keep2, face_boxes = [], {}
            n_tiny_here = 0
            for i, c in enumerate(crops):
                w, h = c.size
                if (w * h / 1000.0) < args.face_min_kpx:
                    continue
                ok, fbox = face_gate(c)
                if not ok:
                    continue
                # Wajah terlalu kecil -> embedding-nya noise, bukan identitas.
                # Diukur di ch006: figuran latar menghasilkan wajah 33-46 px,
                # sedangkan karakter yang benar-benar berperan digambar jauh
                # lebih besar. fbox None berarti deteksi gagal secara teknis
                # (bukan "tidak ada wajah") -> jangan ikut dihukum di sini.
                if fbox is not None and args.min_face_px > 0:
                    fw, fh = fbox[2] - fbox[0], fbox[3] - fbox[1]
                    if min(fw, fh) < args.min_face_px:
                        total_tinyface_dropped += 1
                        n_tiny_here += 1
                        continue
                keep2.append(i)
                face_boxes[i] = fbox

            n_pre_face = len(crops)
            if len(keep2) < n_pre_face:
                if args.save_rejected:
                    rej_root = Path(args.save_rejected)
                    rej_root.mkdir(parents=True, exist_ok=True)
                    for i in sorted(set(range(n_pre_face)) - set(keep2)):
                        crops[i].save(rej_root / f"{page_file.stem}_{i:02d}.png")

                crops = [crops[i] for i in keep2]
                face_boxes = {new: face_boxes[old] for new, old in enumerate(keep2)}
                apply_character_keep(res, keep2)
                # total_tinyface_dropped sudah dihitung di loop di atas; kurangi
                # supaya kedua baris ringkasan tidak menghitung crop yang sama.
                total_faceless_dropped += (n_pre_face - len(keep2)) - n_tiny_here

            char_boxes = res.get("characters", [])
            if not char_boxes:
                continue

            # ── Pilih wilayah yang di-embed ──
            # Di crop bbox-badan, wajah sering cuma 1-8% dari luas gambar,
            # jadi embedding lebih banyak mengkodekan baju/pose/latar
            # daripada orangnya. Memotong ke wajah membuat yang dibandingkan
            # benar-benar wajah. Tapi magiv2-crop-embedder dilatih di crop
            # badan, jadi crop wajah adalah domain berbeda — bandingkan
            # ketiga mode secara empiris sebelum memilih.
            if args.embed_region != "full":
                scale = 1.0 if args.embed_region == "face" else args.face_pad_scale
                crops = [
                    face_region(c, face_boxes.get(i), scale)
                    for i, c in enumerate(crops)
                ]

        embs = embed(crops)

        page_names = []
        for i, e in enumerate(embs):
            name, sim, is_new, ambiguous = bank.match_or_add(e)
            page_names.append(name)
            total_faces += 1
            if is_new:
                new_identities_log.append((page_file.name, name))
                print(f"  [{page_file.name}] identitas baru terdaftar: {name}")
            elif ambiguous:
                ambiguous_log.append((page_file.name, name, sim))
                print(f"  [{page_file.name}] cocok '{name}' tapi ambigu (sim={sim:.3f}) — cek manual")
            if crops_root:
                sub = crops_root / name
                sub.mkdir(parents=True, exist_ok=True)
                crops[i].save(sub / f"{page_file.stem}_{i:02d}.png")

        # ── Kaitkan teks Magi -> nama, lalu nama -> bbox YOLO di JSON OCR ──
        panel = by_panel.get(page_file.name)
        if panel is None:
            continue

        texts = res.get("texts", [])
        assoc = res.get("text_character_associations", [])
        text_to_name = {}
        for pair in assoc:
            t_idx, c_idx = int(pair[0]), int(pair[1])
            if 0 <= c_idx < len(page_names):
                text_to_name[t_idx] = page_names[c_idx]

        idx_map = [i for i, b in enumerate(panel["bubbles"]) if b["class"] == "dialog_bubble"]
        bubbles = [panel["bubbles"][i] for i in idx_map]

        best_per_bubble = {}
        for t_idx, tbox in enumerate(texts):
            name = text_to_name.get(t_idx)
            if name is None:
                continue
            tb = [float(v) for v in tbox[:4]]
            best_i, best_score = None, 0.0
            for bi, b in enumerate(bubbles):
                score = containment(tb, b["box"])
                if score > best_score:
                    best_i, best_score = bi, score
            if best_i is not None and best_score >= args.match_thresh:
                prev = best_per_bubble.get(best_i)
                if prev is None or best_score > prev[1]:
                    best_per_bubble[best_i] = (name, best_score)

        for bi, (name, _) in best_per_bubble.items():
            panel["bubbles"][idx_map[bi]]["speaker"] = name
            panel["bubbles"][idx_map[bi]]["speaker_source"] = "magi_online"
            total_matched_bubbles += 1

    Path(args.out).write_text(json.dumps(ocr_data, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n─── Ringkasan ───")
    print(f"total wajah terdeteksi     : {total_faces}")
    print(f"deteksi dibuang oleh filter: {total_chars_dropped} "
          f"(score<{args.char_score_thresh}"
          + (f", size<{args.min_char_size}px" if args.min_char_size else "") + ")")
    print(f"crop dibuang karena no-face: {total_faceless_dropped}"
          + ("" if face_gate else "  (filter mati)"))
    print(f"crop dibuang wajah < {args.min_face_px}px : {total_tinyface_dropped}"
          + ("" if args.min_face_px else "  (gerbang mati)"))
    print(f"identitas awal (seed)      : {n_seed}")
    print(f"identitas baru ditemukan   : {len(bank.names) - n_seed}")
    print(f"exemplar ditolak (drift)   : {bank.n_exemplar_declined} "
          f"(cocok tapi sim < {args.exemplar_thresh} atau ambigu)")
    print(f"kecocokan ambigu           : {len(ambiguous_log)} (cek manual, kemungkinan salah identitas)")
    print(f"bubble dapat speaker       : {total_matched_bubbles}")
    if new_identities_log:
        print("\nIdentitas baru (belum ada nama asli, masih char_XX):")
        for panel_name, ident in new_identities_log:
            print(f"  {ident:10} pertama muncul di {panel_name}")
        print("\nCek folder crop (kalau pakai --save-crops), lalu rename foldernya")
        print("ke nama karakter asli di characters/, dan proses ulang kalau perlu")
        print("hasil yang lebih rapi (nama konsisten dari panel pertama).")
    if ambiguous_log:
        print("\nKecocokan ambigu (similarity ke identitas terbaik & kedua-terbaik dekat):")
        for panel_name, ident, sim in ambiguous_log[:15]:
            print(f"  [{panel_name}] -> {ident} (sim={sim:.3f})")
        if len(ambiguous_log) > 15:
            print(f"  ... dan {len(ambiguous_log) - 15} lainnya")
        print("Ini kandidat paling mungkin jadi sumber campur-identitas. Cek crop-nya")
        print("di folder identitas terkait — kalau memang beda orang, hapus crop itu")
        print("dari characters/ atau naikkan --margin di run berikutnya.")
    print(f"\nJSON -> {Path(args.out).resolve()}")
    if crops_root:
        print(f"crop  -> {crops_root.resolve()}")


if __name__ == "__main__":
    main()