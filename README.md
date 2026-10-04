# Manhwa OCR Pipeline

YOLO deteksi bubble -> crop -> PaddleOCR baca teks Korea -> JSON per chapter.

## 1. Install

```bash
pip install -r requirements.txt
```

Kalau punya GPU NVIDIA, ganti paddlepaddle dengan versi GPU:
```bash
pip install paddlepaddle-gpu==2.6.2
```

PENTING: paddleocr harus versi 2.x. Versi 3.x mengubah API dan akan error.

## 2. Taruh panel

```
panels/
  ch006/
    panel_001.jpg
    panel_002.jpg
  ch007/
    ...
```

## 3. Jalankan

```bash
python pipeline_ocr.py
```

Semua path sudah default ke folder ini — tidak perlu argumen apa pun.

Tanpa GPU:
```bash
python pipeline_ocr.py --device cpu --cpu-ocr
```

Coba satu chapter dulu sebelum sepuluh chapter: pindahkan sementara
chapter lain keluar dari panels/, atau pakai --panels ke folder lain.

## 4. Hasil

```
output/
  ch006.json          <- satu file per chapter
  ch007.json
  crops/
    ch006/
      dialog_bubble/  <- crop hasil deteksi, untuk dicek mata
      sfx/
      narration_box/
      flagged/        <- yang perlu review manual (lihat di bawah)
```

Struktur JSON:

```json
{
  "chapter": "ch006",
  "panels": [
    {
      "panel": "panel_002.jpg",
      "width": 690,
      "height": 1600,
      "bubbles": [
        {
          "id": "ch006_panel_002_00",
          "class": "dialog_bubble",
          "box": [215, 316, 334, 411],
          "det_confidence": 0.94,
          "text": "...",
          "ocr_confidence": 0.89,
          "raw_lines": [{"text": "...", "confidence": 0.91}],
          "speaker": null,
          "needs_visual": false
        }
      ]
    }
  ]
}
```

Bubble diurutkan sesuai urutan baca: atas ke bawah, kiri ke kanan
untuk yang sejajar.

## Tentang needs_visual

Ditandai true kalau teks kosong, ocr_confidence < 0.75, atau
det_confidence < 0.45. Region-nya TIDAK dibuang — cuma ditandai,
dan crop-nya ditaruh di folder flagged/ supaya review manual terarah.

Atur ambangnya dengan --low-conf dan --low-det-conf.

## Langkah berikutnya

Field `speaker` sengaja null. Itu yang diisi manual untuk 3-5 karakter
utama, sebelum masuk tahap text mining dan character profiling.

## Catatan

- --imgsz default 1280, sama dengan waktu training. Jangan diturunkan
  ke 640; hasilnya akan jauh lebih jelek.
- Crop yang tingginya di bawah 48px di-upscale dulu, karena model
  recognition dilatih pada tinggi 48. Tanpa ini, SFX kecil terbaca kacau.

## Memeriksa label speaker per chapter (kartu gambar)

`make_cards.py` membuat kartu gambar per bubble dari `output_speaker_vf/<chapter>.json`, supaya label
speaker bisa diperiksa dengan melihat gambarnya:

```bash
python make_cards.py ch007            # hasil: cards/ch007_cards/sheet_NN.png (3 kartu per gambar)
python make_cards.py ch007 --only-unnamed
```

Kotak BIRU = bubble yang dicek, HIJAU = speaker yang tertulis di JSON, MERAH = karakter lain hasil Magi
(`noface` = wajah tidak terdeteksi). Header kartu: ID bubble, speaker di JSON `[sumber]`, teks.
Perlu font Korea (Malgun Gothic di Windows, atau NanumGothic / Noto Sans CJK di Linux).

Catatan: nama karakter di kotak berasal dari `output/pass2/names.json` (cluster wajah -> nama). Wajah cluster
bisa dilihat di `output/pass2/sheets/` dan `output/pass2/review.html`. Usulan koreksi disimpan di
`output_check_claude/chXXX_koreksi_claude.csv` dan WAJIB divalidasi manusia sebelum diterapkan ke JSON.
