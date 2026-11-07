#!/usr/bin/env bash
# Eksperimen nama di kotak tokoh, Qwen3-VL-8B lokal (RTX 5060 Ti 16 GB), dua model dengan pengaturan sama:
#   A = finetune_scene_v3  (kotak tokoh bernomor, data yang dipakai 32B v3)
#   B = finetune_scene_v3n (kotak tokoh bernomor + nama tebakan pengenal; prepare_scene.py --box-names)
# Latih A, latih B, lalu uji gold (A, B) dan seq (A, B). Latih ~14 jam per model.
# Aman dijalankan ulang: latih dilanjutkan dari checkpoint, uji dilanjutkan (--resume), tahap selesai dilewati.
# Jalankan dari root proyek:  bash run_scene_v3_8b.sh     (log: run_scene_v3_8b.log)
#   folder lain:  bash run_scene_v3_8b.sh finetune_scene_v3n2   (C: + --strip-tanpa-nama 0.5)
set -uo pipefail
export PYTHONIOENCODING=utf-8
PY=.venv-vlm/Scripts/python.exe
MAXPX=1000000

LOCK=curriculum.lock
if [ -e "$LOCK" ]; then echo "rangkaian lain masih berjalan ($LOCK)"; exit 1; fi
trap 'rm -f "$LOCK"' EXIT
echo $$ > "$LOCK"

latih() {   # $1 = folder data; dicoba ulang (driver GPU pernah crash) dari checkpoint terakhir
  local D=$1 AD=$1/lora_scene8b
  [ -f $AD/DONE ] && return 0
  for k in 1 2 3 4 5; do
    echo "latih $D percobaan $k $(date)"
    if $PY train_speaker_lora.py train --data $D --out $AD --epochs 1 --lr 1e-4 --accum 8 --max-px $MAXPX \
        --freeze-vision --resume --save-every 50 >> $D/train_run_8b.log 2>&1; then
      touch $AD/DONE; return 0
    fi
    sleep 120
  done
  echo "latih $D GAGAL 5x"; return 1
}

uji() {     # $1 = folder data, $2 = mode
  local D=$1 m=$2 OUT=$1/eval_8b_$2.jsonl
  [ -f $OUT.done ] && return 0
  for k in 1 2 3; do
    echo "uji $D $m percobaan $k $(date)"
    if $PY scene_eval.py --data $D --adapter $D/lora_scene8b --max-px $MAXPX --mode $m --out $OUT --resume \
        >> $D/eval_8b_$m.log 2>&1; then
      touch $OUT.done; return 0
    fi
    sleep 120
  done
  echo "uji $D $m GAGAL 3x"; return 1
}

DIRS=("$@"); [ ${#DIRS[@]} -eq 0 ] && DIRS=(finetune_scene_v3 finetune_scene_v3n)
for D in "${DIRS[@]}"; do latih $D || exit 1; done
for m in gold seq; do
  for D in "${DIRS[@]}"; do uji $D $m; done
done
echo "selesai $(date)"
