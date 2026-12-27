# Video Frame Interpolation pada Animasi 2D

Implementasi pipeline riset, fine-tuning, evaluasi, dan pengujian unit untuk **Video Frame Interpolation (VFI)** pada adegan aksi cepat animasi 2D berbasis arsitektur **RIFE (`IFNet_HDv3`, `IFNet_AnimeV2`, `IFNet_AnimeV3`)**.

## Struktur Direktori

| Folder / Berkas | Deskripsi |
|---|---|
| `model/` | Arsitektur model RIFE (`IFNet_HDv3.py`, `IFNet_AnimeV2.py`, `IFNet_AnimeV3.py`, `RIFE_HDv3.py`, `refine.py`, `warplayer.py`, `loss.py`). |
| `scripts/` | Skrip pipeline end-to-end (kurasi & preflight klip, EDA & kalibrasi HDR, pembentukan triplet/patch, training v2/v3, evaluasi 1080p, statistik, inferensi, visualisasi). Lihat [scripts/README_URUTAN_RUN_V2.md](scripts/README_URUTAN_RUN_V2.md). |
| `scripts/vfi_v2/` | Modul inti pipeline v2 (loss & EMA, metrik & statistik 1080p, ROI karakter/latar, model refine, evaluasi blind A/B). |
| `scripts/anime_v3/` | Modul inti eksperimen v3 (split/teacher, clean mask, loss v3, full-frame training, evaluasi flow & RIFE). |
| `scripts/stage_b_mhss/` | Modul seleksi dan orkestrasi Stage B MHSS. |
| `scripts/precheck_v3/`, `scripts/precheck_v4/` | Skrip precheck flow correlation & multi-scale oracle. |
| `tests/` | Suite unit test otomatis (`unittest`). |
| `Pipeline_VFI Animasi 2D.ipynb` | Notebook utama end-to-end (CPU/Colab GPU). |
| `colab_train_runner_v2_r3.ipynb`, `colab_train_runner_v3.ipynb` | Notebook runner training GPU di Google Colab. |
| `kurasi_manual.csv`, `preflight_metadata.csv`, `kappa_sample.csv`, `02_CLIPS_APPROVED/metadata.csv` | Metadata kurasi klip dan hasil preflight (tanpa berkas video mentah). |
| `run_cutter.bat` | Peluncur alat bantu pemotong klip interaktif (`scripts/00_interactive_cutter.py`). |

## Catatan Dataset & Checkpoint

Berkas video mentah, patch gambar, checkpoint model (`.pt`/`.pkl`), dan artefak hasil eksperimen berukuran besar tidak disertakan dalam repositori ini. Siapkan direktori data lokal sesuai konfigurasi di `scripts/config.py`.

## Menjalankan Unit Test

```bash
python -B -m unittest discover -s tests -p "test_*.py" -v
```
