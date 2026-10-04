"""
run_all_chapters.py — jalankan magi_online.py berurutan dari ch006 sampai
ch015, dengan bank karakter ikut terbawa antar chapter (bukan reset tiap
chapter seperti kalau magi_online.py dipanggil manual satu-satu).

Caranya: setelah tiap chapter selesai, folder crop identitas baru
(char_XX) dari chapter itu otomatis dipindahkan ke characters/ dengan
nama sementara "unnamed_chNNN_XX" — supaya identitas yang ditemukan di
ch006 tetap dikenali saat memproses ch007, dst. Nama-nama itu TETAP
perlu lu rename manual jadi nama karakter asli; skrip ini cuma
mencegah bank ke-reset tiap chapter, bukan menggantikan review lu.

Contoh pakai (dari folder manhwa-pipeline):
  python run_all_chapters.py --start 6 --end 15
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=6)
    ap.add_argument("--end", type=int, default=15)
    ap.add_argument("--panels-root", default="panels")
    ap.add_argument("--chars", default="characters")
    ap.add_argument("--ocr-dir", default="output")
    ap.add_argument("--out-dir", default="output")
    ap.add_argument("--crops-dir", default="output/online_crops")
    ap.add_argument("--thresh", type=float, default=0.78)
    ap.add_argument("--match-thresh", type=float, default=0.5)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--min-crop-carry", type=int, default=2,
                    help="identitas baru dengan crop kurang dari ini tidak "
                         "dibawa ke chapter berikutnya (kemungkinan salah deteksi)")
    args = ap.parse_args()

    panels_root = Path(args.panels_root)
    chars_dir = Path(args.chars)
    ocr_dir = Path(args.ocr_dir)
    out_dir = Path(args.out_dir)
    crops_dir = Path(args.crops_dir)

    chapters = [f"ch{n:03d}" for n in range(args.start, args.end + 1)]

    print(f"Akan memproses {len(chapters)} chapter: {chapters[0]} .. {chapters[-1]}\n")

    for ch in chapters:
        pages = panels_root / ch
        ocr_json = ocr_dir / f"{ch}.json"
        out_json = out_dir / f"{ch}_online.json"

        if not pages.exists():
            print(f"[{ch}] SKIP — folder panel tidak ada: {pages}")
            continue
        if not ocr_json.exists():
            print(f"[{ch}] SKIP — belum ada hasil pipeline_ocr.py: {ocr_json}")
            continue

        print(f"\n{'='*60}\n{ch}\n{'='*60}")

        cmd = [
            sys.executable, "magi_online.py",
            "--pages", str(pages),
            "--chars", str(chars_dir),
            "--ocr-json", str(ocr_json),
            "--out", str(out_json),
            "--save-crops", str(crops_dir),
            "--thresh", str(args.thresh),
            "--match-thresh", str(args.match_thresh),
            "--device", args.device,
        ]
        result = subprocess.run(cmd)
        if result.returncode != 0:
            print(f"[{ch}] GAGAL (exit code {result.returncode}) — chapter berikutnya tetap dicoba")
            continue

        # ── Bawa identitas baru (char_XX) ke bank untuk chapter berikutnya ──
        moved = 0
        for person_dir in sorted(crops_dir.iterdir()) if crops_dir.exists() else []:
            if not person_dir.is_dir() or not person_dir.name.startswith("char_"):
                continue
            crops = list(person_dir.iterdir())
            if len(crops) < args.min_crop_carry:
                continue

            dest_name = f"unnamed_{ch}_{person_dir.name}"
            dest = chars_dir / dest_name
            dest.mkdir(parents=True, exist_ok=True)
            for f in crops[:5]:  # cukup beberapa contoh, tidak perlu semua
                shutil.copy(f, dest / f.name)
            moved += 1
            # kosongkan folder char_XX biar chapter berikutnya mulai penomoran
            # dari char_01 lagi tanpa bentrok nama
            shutil.rmtree(person_dir)

        if moved:
            print(f"[{ch}] {moved} identitas baru dibawa ke bank sebagai 'unnamed_{ch}_char_XX'")
            print(f"       -> tinjau di {chars_dir}, rename kalau sudah yakin karakternya siapa")

    print(f"\n{'='*60}")
    print("Selesai semua chapter.")
    print(f"{'='*60}")
    print(f"\nCek folder {chars_dir} — folder 'unnamed_*' berisi identitas yang")
    print("ditemukan otomatis tapi belum punya nama asli. Rename foldernya kalau")
    print("sudah yakin, atau hapus kalau ternyata salah deteksi/figuran.")
    print(f"\nHasil per chapter: {out_dir}/chNNN_online.json")


if __name__ == "__main__":
    main()
