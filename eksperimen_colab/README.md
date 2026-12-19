# Eksperimen Lanjutan Pipeline Non-LLM (*Byeolisam* / `별이삼샵`)

Folder ini berisi 4 notebook Google Colab (100% Non-LLM pada pipeline peringkasan & inferensi) beserta ringkasan hasil eksperimen lanjutan terhadap baseline **`6C Policy-Only`**.

## Daftar Notebook

1. **`eksperimen_tuning_dan_ablasi_6c.ipynb`**
   - **Exp 1A:** Optimasi bobot NLI (`L2 LogReg`, `Dirichlet`, uniform vs manual `35/20/25/10/10`).
   - **Exp 1B:** Analisis sensitivitas `w_ag` (`0%–50%`) & `tau_nli_min`.
   - **Exp 1C:** Sweep kombinatorial exhaustif **198 kombinasi** untuk `k = 1..5` model NLI.
   - **Exp 2:** Ablasi perbaikan *fallback* **`Fix rescue_top1`** (`max s_nli_adj` vs `max s_comp`).
2. **`eksperimen_3a_kobart_atomik.ipynb`**
   - Fine-tuning **`KoBART-Atomik v1`** (`EbanLee/kobart-summary-v3`, `124M`) pada `input_v6` + target atomik.
3. **`eksperimen_3b_kobart_contrastive.ipynb`**
   - Fine-tuning **`KoBART-Atomik v2`** dengan **2-Slot *Contrastive Loss*** (`CON_WEIGHT=0.5, MARGIN=0.25`) + pembersihan bocoran tag `(속마음)` + evaluasi pada `VAL_CHS`, `REM15`, dan `CADANGAN8`.
4. **`eksperimen_4_ensemble_dan_efisiensi.ipynb`**
   - Uji **3-Generator Ensemble** (`T5-v6 + T5-v9L + KoBART v2`) pada wasit NLI independen (`Manhwa-RoBERTa`).
   - Benchmark efisiensi nyata di **Tesla T4 GPU** (detik/chapter & Peak VRAM) untuk *Pareto Front*.

---

## Ringkasan Hasil Utama

### 1. Ablasi Wasit NLI & Perbaikan *Fallback* (`0 Unlabelled` / 100% Terverifikasi)

| Konfigurasi | `REM15 Makro` | `REM15 TT%` | `CAD8 Makro` | Rata-rata Test |
|---|---:|---:|---:|---:|
| 1 Model (`v5M` saja) | 0.5483 | 12.77% | 0.6719 | 0.6101 |
| 1 Model (`v5B` saja) | 0.7650 | 2.22% | 0.7083 | 0.7367 |
| Baseline `6C Policy-Only` (`s_comp`) | 0.8028 | 2.27% | 0.7083 | 0.7556 |
| **`6C + Fix rescue_top1` (`max s_nli_adj`)** | 0.8028 | 2.27% | **0.8333** (`+0.1250`) | 0.8180 |
| **4 Model Juara (`buang v4M`) + Fix** | **0.8044** | **2.22%** | **0.8542** (`+0.1459`) | **0.8293** |

### 2. Perbandingan Generator di `VAL_CHS` & Efisiensi GPU (Tesla T4, 6-Beam)

| Model Generator | Params | `lolos_v6c%` | `sim_gold` | `VAL_CHS` Makro | Detik / Ch | Peak VRAM | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| `KoBART Zero-Shot` | 124M | 44.35% | 0.4933 | 0.0632 | — | — | — |
| `T5-v6-Base` | 275M | 69.06% | 0.6231 | 0.2715 | 7.93 s | 3.44 GB | 1.09× |
| `KoBART-Atomik v1` | 124M | 73.20% | 0.6397 | 0.2986 | — | — | — |
| `T5-v9-Colloq-Large` | 820M | 60.87% | 0.6685 | 0.3023 | 8.63 s | 6.79 GB | 1.00× |
| **`KoBART-Atomik v2 +CL`** | **124M** | **73.47%** | **0.6559** | **0.3025** | **4.79 s** | **2.55 GB** | **1.80×** |

### 3. 3-Generator Ensemble (Dinilai Wasit NLI Independen)
- **Lightweight 2-Gen (`T5-v6 + KoBART v2`, 399M)** melampaui Baseline 2-Gen (`T5-v6 + T5-v9L`, 1095M) di kedua data uji (`REM15: 0.3681 vs 0.3664`; `CAD8: 0.3498 vs 0.3484`).
- **Full 3-Gen (`1219M`)** mencapai skor tertinggi (`REM15: 0.3687`, `CAD8: 0.3499`), dengan **`KoBART v2` memenangkan ~32% kursi Top-5**.
