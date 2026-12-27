# Panduan Urutan Eksekusi Pipeline `v2` (`Stage 00` → `Stage 09`)

Panduan ringkas satu halaman untuk menjalankan seluruh pipeline **VFI Animasi 2D (`v2` — `R3 Adaptive Joint RIFE`)** secara deterministik dan bebas *data leakage*. Seluruh perintah diasumsikan dijalankan dari akar proyek `<PROJECT_ROOT>` menggunakan `python -B` (tanpa menulis `__pycache__`).

> **Aturan Penting (Test Beku, Skrip Hulu, dan Ruang Warna):**
> - **JANGAN PERNAH** memodifikasi manifest beku di `04_TRIPLETS/v2/`, khususnya `test_triplets_v2.csv` (`8.938` triplet, `657` klip, `4` waralaba; SHA-256 `adb481e377127d7fb824596a7efd4b04303f95010fbf07dc4a39b37290133108`), maupun menjalankan ulang skrip hulu `v1` destruktif (`02_preprocessing.py`, `03_split_dataset.py`, `04_make_patches.py` — lihat Bagian 3).
> - **Catatan Ruang Warna (`val_1080p` BT.709 vs Arsip Lama):** Set validasi lama `05_PATCHES_384/val_1080p/` (`600` triplet, dibiarkan utuh sebagai pembanding eksperimen awal) memakai dekode OpenCV awal (`cv2.VideoCapture`). Untuk training 50 epoch bersih dan evaluasi resmi, seluruh data—crop Train (`04c_pack_colab_v2_r3.py`), set validasi baru `05_PATCHES_576_V2/val_1080p/` (`1.200` triplet dari `04e_export_val1200_and_crop_audit.py`), dan evaluasi Test (`06_evaluate_v2_r3.py`, `8.938` triplet)—semuanya memakai dekode `zscale` BT.709 eksplisit.
> - `Stage 06` dan `Stage 07` pada Test Set **hanya dijalankan satu kali (*one-shot*)** setelah training penuh `50` epoch selesai (`--required-epochs 50`) dan checkpoint terbaik (`best_hm_lpips.pt` atau fallback `best_val_loss.pt`) tersimpan di `checkpoints_v2_r3_clean/` (Google Drive maupun salinan lokal `06_CHECKPOINTS/colab_v2_r3/checkpoints_v2_r3_clean/`). **Jangan gunakan Test Set untuk memilih hyperparameter atau checkpoint.**

---

## 1. Alur Pipeline Aktif `v2` (`Stage 00` → `Stage 09`)

| Tahap | Skrip / Notebook Aktif | Masukan Utama | Keluaran Utama | Status |
|---|---|---|---|---|
| **Stage 00** (Pemotongan & Seleksi Klip) | `00_interactive_cutter.py` (`run_cutter.bat`) → `00a_sync_curation_csv.py` → `00b_clip_organizer.py` | `00_SOURCE_VIDEO/`, `01_CLIPS_CANDIDATE/` | `02_CLIPS_APPROVED/clips/`, `kurasi_manual.csv` | Selesai |
| **Stage 01** (Preflight Video) | `01_preflight_video.py` | `02_CLIPS_APPROVED/clips/` | `preflight_metadata.csv` | Selesai |
| **Stage 02–03** (Kurasi SDR, Manifest `v2` & EDA) | `02a_eda_and_sample_audit.py` → `02b_hdr_census_and_threshold_calibration.py` → `02c_build_stage02_v2_manifests.py` → `02d_build_derived_strata_and_unseen_audit.py` *(input dasar `04_TRIPLETS/*.csv` sudah beku dari `02_preprocessing.py` & `03_split_dataset.py` — jangan jalankan ulang)* | `02_CLIPS_APPROVED/`, `preflight_metadata.csv`, manifest dasar beku `04_TRIPLETS/` | `04_TRIPLETS/v2/{train,val,test}_triplets_v2.csv` (**`45.103 / 8.935 / 8.938`** triplet; `44.590` crop di Stage 04 setelah `513` `MotionAsymmetry` disaring), `split_manifest_v2.json`, `derived_test_evaluation_strata_v2.csv`, `09_FIGURES/eda_v2_calib/corpus_color_hdr_census.csv` | Selesai (Beku) |
| **Stage 04** (Ekspor Val-1.200, Crop Train Bersih & Bundel Colab) | `04e_export_val1200_and_crop_audit.py` → `04c_pack_colab_v2_r3.py --workers 8` → `04d_pack_colab_v2_test_eval.py` *(tidak menyentuh `05_PATCHES_384/val_1080p/` lama — jangan jalankan ulang `04_make_patches.py`)* | `04_TRIPLETS/v2/`, `02_CLIPS_APPROVED/clips/`, `scripts/`, `model/`, `09_FIGURES/eda_v2*`, `ALL_METHODS_VIDEO_SHOWCASE/` | `05_PATCHES_576_V2/val_1080p/` (`1.200` triplet BT.709, `775/775` klip Val), `05_PATCHES_576_V2/train/` (crop `576×576` ketat tanpa fallback + cek *pan-aligned* `cv2.phaseCorrelate`), dan arsip `06_CHECKPOINTS/colab_v2_r3/{vfi_colab_v2_r3.tar,vfi_colab_v2_code_and_eda.tar,vfi_colab_v2_test_eval.tar}` beserta manifest SHA-256 (jumlah akhir Train/Val dibaca dinamis dari `colab_v2_r3_bundle_manifest.json`) | Siap / Diperbarui |
| **Stage 05** (Training Penuh 50 Epoch) | **`Pipeline_VFI Animasi 2D.ipynb`** *(notebook utama, `EPOCHS = 50`, output live `subprocess.Popen`)* atau pendamping `colab_train_runner_v2_r3.ipynb` → memanggil `05_train_rife_v2_r3.py --workers 4` | `vfi_colab_v2_r3.tar`, `06_CHECKPOINTS/pretrained/flownet.pkl` | `checkpoints_v2_r3_clean/{best_hm_lpips.pt,best_val_loss.pt,last_state.pt,training_history_v2_r3.csv,train_live.log}` | Siap Jalan di Colab |
| **Stage 06** (Evaluasi Kuantitatif Test `v2` *One-Shot*) | `06_evaluate_v2_r3.py` *(mendukung `--data-root`, `--required-epochs 50`, & `--resume` di Colab maupun PC)* | `04_TRIPLETS/v2/test_triplets_v2.csv`, `vfi_colab_v2_test_eval.tar`, `best_hm_lpips.pt` | `07_EVALUATION/v2_r3/{per_triplet_metrics_*.csv,eval_v2_r3_manifest.json,temporal_tof_per_clip.csv}` | Pasca-Colab (*One-Shot*) |
| **Stage 07** (Statistik RQ1/RQ2 & Evaluasi Kriteria) | `07_statistics_v2_r3.py` *(mendukung `--data-root` & `--eval-dir`)* | `07_EVALUATION/v2_r3/eval_v2_r3_manifest.json`, `derived_test_evaluation_strata_v2.csv` | `07_EVALUATION/v2_r3/{summary_metrics_all_methods_v2.csv,per_clip_metrics_v2.csv,per_franchise_descriptive_v2.csv,statistical_tests_rq1_v2.csv,motion_edge_rq2_v2.csv,rq2_interaction_tests_v2.json,locked_c3_gate_verdict_v2.json,STAGE_06_07_V2_REPORT.md}` | Pasca-Colab |
| **Stage 08** (Inferensi Video Penuh, Showcase & Ekspor 1 Frame) | `08_test_inference_v2_r3.py`, `08b_build_all_methods_video_showcase.py` (`--data-root`), & `08c_extract_best_comparison_frame_by_method.py` (`--data-root`) | `10_TEST_INPUT/videos/`, `best_hm_lpips.pt`, `BY_CLIP_SAME_SCENE/` | `11_TEST_OUTPUT/v2_r3/*.mp4`, `08_VISUAL_COMPARISON/ALL_METHODS_VIDEO_SHOWCASE/` (`18`→`19` metode + `Frame generate by methode/` + `Panel_Zoom_4_Adegan/` + `Detail metode,rumus dan refrensi.md`) | Siap (`--smoke` OK; `18` metode, `23` berkas frame & `4` panel zoom selesai; *append* `19` pasca-Colab) |
| **Stage 09** (Grafik 300 DPI & Tabel Bab IV) | `09_make_figures_v2_r3.py` *(mendukung `--data-root` & label epoch dinamis `20/50 Epoch`)* | `split_manifest_v2.json`, ringkasan Stage C1/C2, `training_history_v2_r3.csv`, `07_EVALUATION/v2_r3/*` | `09_FIGURES/v2_r3/fig01_v2..fig06_v2.png` (`300 DPI`) & `BAB4_V2_R3_TABLES_AND_SUMMARY.md` | `fig01–02` Selesai; `fig03–06` Pasca-Colab |

---

## 2. Perintah Eksekusi Cepat (Pasca-Colab hingga Bab IV)

### A. Verifikasi Pra-Eksekusi (Aman, Nol Mutasi Repo)
```powershell
python -B scripts/05_train_rife_v2_r3.py --smoke
python -B scripts/06_evaluate_v2_r3.py --smoke
python -B scripts/07_statistics_v2_r3.py --smoke
python -B scripts/08_test_inference_v2_r3.py --smoke
python -B scripts/09_make_figures_v2_r3.py --smoke
python -B -m unittest discover -s tests -p "test_*.py" -v
```

### B. Eksekusi Penuh di Google Colab (`Pipeline_VFI Animasi 2D.ipynb`, `EPOCHS = 50`)

Seluruh tahap **Bab 4 (EDA) → Bab 5 (Training 50 Epoch) → Bab 6 (Evaluasi Test Set & Statistik) → Bab 7 (Showcase Metode 19, Panel Zoom & Grafik Bab IV)** dijalankan dari satu notebook **`Pipeline_VFI Animasi 2D.ipynb`**. Seluruh berkas unggahan sudah dikumpulkan memakai *hardlink* di `12_UPLOAD_KE_GOOGLE_DRIVE/VFI_Animasi_2D/` untuk langsung diunggah ke `MyDrive/VFI_Animasi_2D/`:

| Tahap di Colab | Berkas di `MyDrive/VFI_Animasi_2D/` | Keterangan |
|---|---|---|
| **Bab 4 (EDA & Kode)** | `vfi_colab_v2_code_and_eda.tar` + `colab_v2_code_and_eda_manifest.json` | ~112 MiB (skrip, model, `flownet.pkl`, metadata EDA) |
| **Bab 5 (Training 50 Epoch)** | `vfi_colab_v2_r3.tar` + `colab_v2_r3_bundle_manifest.json` | Crop Train `576×576` bersih + `1.200` Val `1080p` BT.709 (cek ukuran & jumlah aktual di manifest JSON) |
| **Bab 6–7 (Evaluasi Test & Showcase)** | `vfi_colab_v2_test_eval.tar` + `colab_v2_test_eval_bundle_manifest.json` | `29,20 GiB` (`657` MP4 Test + `4` MP4 showcase + katalog video) |

1. **Bimbingan Dosen (CPU):** Buka `Pipeline_VFI Animasi 2D.ipynb` — output Bab 1–4 sudah terisi sehingga aman dibuka tanpa GPU.
2. **Training 50 Epoch (`Stage 05`):** Set `EPOCHS = 50`, `RUN_TRAINING = True` (atau gunakan pendamping `colab_train_runner_v2_r3.ipynb`). Skrip `scripts/05_train_rife_v2_r3.py` memakai `--workers 4`, validasi *batched* pada `1.200` triplet BT.709, menyimpan checkpoint ke `checkpoints_v2_r3_clean/`, menayangkan log *real-time* lewat `subprocess.Popen`, dan *resumable* otomatis via `last_state.pt` (`--epochs 50 --lr-flow 3e-5 --lr-head 3e-4 --tau-route 130.512 --save-every 250 --resume`).
3. **Evaluasi & Grafik di Colab (`Stage 06 → Stage 09`):** Setelah training 50 epoch selesai, aktifkan `RUN_TEST_EVAL_AND_STATS = True` lalu `RUN_VIDEO_SHOWCASE_AND_FIGURES = True` (semua skrip `06`, `07`, `08b`, `08c`, `09` mendukung `--data-root` di Linux Colab dan menyimpan log live). Bila memilih menjalankan evaluasi di PC lokal, salin `checkpoints_v2_r3_clean/{best_hm_lpips.pt,best_val_loss.pt,training_history_v2_r3.csv}` ke `06_CHECKPOINTS/colab_v2_r3/checkpoints_v2_r3_clean/` lalu ikuti bagian C–D.

### C. Evaluasi Konfirmasi Test Set & Statistik (`Stage 06 → Stage 07`)
```powershell
# Stage 06: Evaluasi one-shot pada 8.938 triplet Test v2 (resumable bila terputus dengan --resume)
python -B scripts/06_evaluate_v2_r3.py --r3-ckpt 06_CHECKPOINTS/colab_v2_r3/checkpoints_v2_r3_clean/best_hm_lpips.pt --required-epochs 50 --compute-tof --resume

# Stage 07: Statistik RQ1 (Wilcoxon + Holm + Bootstrap 5.000x), RQ2 3x3, & ringkasan per-waralaba
python -B scripts/07_statistics_v2_r3.py --eval-dir 07_EVALUATION/v2_r3
```

### D. Inferensi Video Penuh, Update Showcase & Grafik Bab IV (`Stage 08 → Stage 09`)
```powershell
# Stage 08a: Inferensi penuh klip uji (2x native FPS & infill frame duplikat anime on-2s/on-3s)
python -B scripts/08_test_inference_v2_r3.py --method r3_colab_20ep --r3-ckpt 06_CHECKPOINTS/colab_v2_r3/checkpoints_v2_r3_clean/best_hm_lpips.pt --mode native_interp --multiplier 2
python -B scripts/08_test_inference_v2_r3.py --method r3_colab_20ep --r3-ckpt 06_CHECKPOINTS/colab_v2_r3/checkpoints_v2_r3_clean/best_hm_lpips.pt --mode held_frame_infill

# Stage 08b: Tambahkan metode ke-19 (R3 Colab Full Train) ke katalog video ALL_METHODS_VIDEO_SHOWCASE
python -B scripts/08b_build_all_methods_video_showcase.py --append-colab-r3-ckpt 06_CHECKPOINTS/colab_v2_r3/checkpoints_v2_r3_clean/best_hm_lpips.pt

# Stage 08c: Perbarui perbandingan 1 frame 1080p & 4 panel zoom ROI agar otomatis menyertakan metode 19 (CPU-only)
python -B scripts/08c_extract_best_comparison_frame_by_method.py

# Stage 09: Render seluruh 6 grafik 300 DPI + BAB4_V2_R3_TABLES_AND_SUMMARY.md
# (Sebelum Colab selesai, gunakan --pretrain-only untuk merender fig01_v2 & fig02_v2 saja)
python -B scripts/09_make_figures_v2_r3.py
```

---

## 3. Skrip Warisan `v1` & Hulu Destruktif (*HISTORIS BEKU — DILARANG DIJALANKAN ULANG*)

Berkas berikut dipertahankan **hanya sebagai jejak audit historis dan kompatibilitas unit test lama**. **JANGAN dijalankan ulang** untuk *run* `v2` (dan dilarang dipanggil oleh flag recompute di notebook gabungan mana pun):

| Berkas Hulu Beku / Warisan `v1` | Status / Pengganti di `v2` | Peringatan Risiko |
|---|---|---|
| `scripts/02_preprocessing.py` & `scripts/03_split_dataset.py` | **HISTORIS BEKU — DILARANG DIJALANKAN ULANG** (output hulunya masih dipakai `02a..02d`) | Menimpa manifest dasar `04_TRIPLETS/{clean,train,val,test}_triplets.csv` yang SHA-256-nya dikunci audit `v2`. |
| `scripts/04_make_patches.py` | **HISTORIS BEKU — DILARANG DIJALANKAN ULANG** (set `val_1080p` lama `600` triplet dipakai uji awal; training penuh `v2` memakai `04e_export_val1200_and_crop_audit.py` + `04c_pack_colab_v2_r3.py`) | **DESTRUKTIF:** menghapus isi folder patch (`rmtree`/`unlink`), menulis ulang `val_manifest`, memilih ulang `val_1080p` (`600` triplet), dan menimpa `test_triplets.csv` (`7db0d234...`). |
| `scripts/_legacy_v1/04b_pack_colab_tar.py` | Digantikan `scripts/04c_pack_colab_v2_r3.py` | Bundel lama `44,5 GB` (`vfi_colab_bundle.tar`) sudah diarsipkan ke `<ARCHIVE_DIR>/`. |
| `scripts/_legacy_v1/05_train_rife.py` & `00_RAW_REFERENCES/_arsip_catatan_lama/colab_train_runner.ipynb` | `scripts/05_train_rife_v2_r3.py` & `colab_train_runner_v2_r3.ipynb` | Pelatih Gen 1 (`C4` 384px, masih mengandung 123 klip HDR). |
| `scripts/_legacy_v1/06_evaluate.py` | `scripts/06_evaluate_v2_r3.py` | Evaluator v1 tanpa routing `tau_route=130.512 px` & tanpa kunci SHA-256 `test_triplets_v2.csv`. |
| `scripts/_legacy_v1/07_statistics.py` | `scripts/07_statistics_v2_r3.py` | Statistik v1 tanpa strata turunan `v2` & acuan gerbang terkunci `C3`. |
| `scripts/_legacy_v1/08_test_inference.py` | `scripts/08_test_inference_v2_r3.py` | Inferensi v1 tanpa `R3 Adaptive Joint RIFE`, tanpa `held_frame_infill`, dan tanpa decode BT.709 eksplisit. |
| `scripts/_legacy_v1/09_make_figures.py` | `scripts/09_make_figures_v2_r3.py` | Grafik Bab IV format v1 (keluaran lamanya diarsipkan di `09_FIGURES/_arsip_v1/`). |
