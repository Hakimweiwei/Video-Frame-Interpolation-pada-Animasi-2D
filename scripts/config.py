import os
import random
import shutil
from pathlib import Path
from typing import Dict, Iterable, Optional, Set, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

# ==============================================================================
# SEED CONFIGURATION
# ==============================================================================
SEED = 42


def set_seed(seed: int = SEED, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


# ==============================================================================
# PATH CONFIGURATION
# ==============================================================================
ROOT_DIR = Path(__file__).resolve().parent.parent

CANDIDATE_DIR = ROOT_DIR / "01_CLIPS_CANDIDATE"
APPROVED_DIR = ROOT_DIR / "02_CLIPS_APPROVED"
CLIPS_DIR = APPROVED_DIR / "clips"
FRAMES_DIR = ROOT_DIR / "03_FRAMES"  # Legacy placeholder (arsitektur baru streaming MP4 langsung)
TRIPLETS_DIR = ROOT_DIR / "04_TRIPLETS"
PATCHES_DIR = ROOT_DIR / "05_PATCHES_384"
PATCHES_TRAIN_DIR = PATCHES_DIR / "train"
VAL_1080P_DIR = PATCHES_DIR / "val_1080p"
CHECKPOINTS_DIR = ROOT_DIR / "06_CHECKPOINTS"
PRETRAINED_DIR = CHECKPOINTS_DIR / "pretrained"
BEST_CKPT_DIR = CHECKPOINTS_DIR / "_arsip_v1" / "best"
EVALUATION_DIR = ROOT_DIR / "07_EVALUATION"
VISUAL_COMP_DIR = ROOT_DIR / "08_VISUAL_COMPARISON"
FIGURES_DIR = ROOT_DIR / "09_FIGURES"
TEST_INPUT_DIR = ROOT_DIR / "10_TEST_INPUT"
TEST_OUTPUT_DIR = ROOT_DIR / "11_TEST_OUTPUT"

CSV_KURASI_MANUAL = ROOT_DIR / "kurasi_manual.csv"
CSV_KAPPA_SAMPLE = ROOT_DIR / "kappa_sample.csv"
CSV_METADATA = APPROVED_DIR / "metadata.csv"
CSV_PREFLIGHT = ROOT_DIR / "preflight_metadata.csv"

CSV_CLEAN_TRIPLETS = TRIPLETS_DIR / "clean_triplets.csv"
CSV_SMEAR_TRIPLETS = TRIPLETS_DIR / "smear_context_triplets.csv"
CSV_REJECTED_TRIPLETS = TRIPLETS_DIR / "rejected_triplets.csv"
CSV_TRAIN_TRIPLETS = TRIPLETS_DIR / "train_triplets.csv"
CSV_VAL_TRIPLETS = TRIPLETS_DIR / "val_triplets.csv"
CSV_TEST_TRIPLETS = TRIPLETS_DIR / "test_triplets.csv"
CSV_VAL_MANIFEST = VAL_1080P_DIR / "val_manifest.csv"
JSON_SPLIT_THRESHOLDS = TRIPLETS_DIR / "split_thresholds.json"
JSON_SPLIT_MANIFEST = TRIPLETS_DIR / "split_manifest.json"
COLAB_TAR_PATH = ROOT_DIR / "vfi_colab_bundle.tar"

# ==============================================================================
# FRANCHISE GROUPING (23 FOLDER KANDIDAT -> 17 SERIES_GROUP_ID BEBAS LEAKAGE)
# ==============================================================================
SERIES_GROUP_MAP: Dict[str, str] = {
    "Akudama_Drive": "AKUDAMA_DRIVE",
    "Black_Clover": "BLACK_CLOVER",
    "Boruto_Naruto_Next_Generations": "NARUTO_GROUP",
    "Naruto_Shippuden": "NARUTO_GROUP",
    "Chainsaw_Man": "CHAINSAW_MAN",
    "Classroom_of_the_Elite": "CLASSROOM_OF_THE_ELITE",
    "Demon_Slayer": "DEMON_SLAYER",
    "Fate_Apocrypha": "FATE_GROUP",
    "Fate_Grand_Order_Camelot_2_Paladin_Agateram": "FATE_GROUP",
    "Fate_Stay_Night_Heavens_Feel_I": "FATE_GROUP",
    "Fate_Stay_Night_Heavens_Feel_II": "FATE_GROUP",
    "Fate_Stay_Night_Heavens_Feel_III": "FATE_GROUP",
    "Fate_Zero": "FATE_GROUP",
    "Fire_Force": "FIRE_FORCE",
    "Jujutsu_Kaisen": "JUJUTSU_KAISEN",
    "Katsugeki_Touken_Ranbu": "KATSUGEKI_TOUKEN_RANBU",
    "Mushoku_Tensei": "MUSHOKU_TENSEI",
    "Solo_Leveling": "SOLO_LEVELING",
    "The_God_of_High_School": "GOD_OF_HIGH_SCHOOL",
    "Tokyo_Ghoul": "TOKYO_GHOUL",
    "Undead_Unluck": "UNDEAD_UNLUCK",
    "Vivy_Fluorite_Eyes_Song": "VIVY",
    "Wind_Breaker": "WIND_BREAKER",
}

EXPECTED_NUM_SERIES_GROUPS = 17
TARGET_SPLIT_GROUP_COUNTS = (11, 3, 3)  # (train_groups, val_groups, test_groups)
TARGET_SPLIT_RATIOS = (0.70, 0.15, 0.15)
KAPPA_SAMPLES_PER_GROUP = 2  # 17 * 2 = 34 klip sampel terstratifikasi

# ==============================================================================
# PREFLIGHT & PREPROCESSING THRESHOLDS
# ==============================================================================
MIN_WIDTH = 1920
MIN_HEIGHT = 1080
MIN_DURATION_SEC = 0.75
MAX_DURATION_SEC = 15.0
MIN_FRAMES = 18
MAX_FRAMES = 360

# Frame Deduplication (on-twos / on-threes) & Minimum Unique Frames PASCA-dedup
MSE_THRESHOLD = 2.0
MIN_UNIQUE_FRAMES = 10
TRIPLET_STRIDE = 2

# Scene Cut (Per-channel RGB Bhattacharyya distance in [0, 1])
THRESHOLD_SC = 0.50

# Temporal & Pixel-Motion Symmetry (menolak held-frame on-2s & hard-cut lolos histogram)
MAX_GAP_DIFF = 2
MAX_GAP_RATIO = 1.5
MAX_MOTION_ASYM_RATIO = 2.5       # max(mae_AB, mae_BC) / max(min(mae_AB, mae_BC), 0.5)
MAX_P95_MOTION_ASYM_RATIO = 3.0   # p95(|A-B|) vs p95(|B-C|) tangkap karakter on-2s di kamera 24fps
MIN_STEP_MAE_HIGH_JUMP = 1.5      # jika satu sisi < 1.5 sementara sisi lain >= 8.0 -> held frame
HIGH_JUMP_MAE_THRESHOLD = 8.0

# Impact Frame (((mean_v > 0.80) | (mean_s > 0.80)) & (contrast > 0.20) + lonjakan relatif)
IMPACT_BRIGHTNESS_THRESHOLD = 0.80
IMPACT_SATURATION_THRESHOLD = 0.80
IMPACT_CONTRAST_THRESHOLD = 0.20
IMPACT_REL_JUMP_DELTA = 0.12

# Smear Frame (Rasio densitas tepi simetris A/B/C terhadap referensi tetangga)
THRESHOLD_SF_LOW = 0.50
THRESHOLD_SF_HIGH = 2.00
SMEAR_MIN_MOTION = 4.0

# ==============================================================================
# MOTION-EDGE AWARE CROPPING, PACKING, TRAINING & EVALUATION
# ==============================================================================
PATCH_SIZE = 384
WIDE_CROP_SIZE = 768
N_CROPS_NORMAL = 2
N_CROPS_WIDE = 1
STRIDE = 64
PATCH_FORMAT = "webp"  # Lossless WebP bit-exact (PIL lossless=True, method=0, MAE=0.0)
PATCH_IO_WORKERS = 10  # Optimal untuk CPU 12-thread + libwebp GIL-free

THRESHOLD_MA = 2.0
THRESHOLD_EDGE_MIN = 0.02
THRESHOLD_COMBINED_MIN = 0.05
MAX_PATCH_MOTION_ASYM_RATIO = 2.5  # Guard simetri lokal di dalam kotak patch train
MIN_PATCH_STEP_MAE = 1.5           # Kedua langkah A->B & B->C dalam patch wajib bergerak nyata

VAL_MAX_TRIPLETS_EXPORT = 600
PAD_FACTOR = 128  # 1920x1080 -> 1920x1152 (aman untuk 5 skala IFNet_HDv3 [16,8,4,2,1])
RIFE_SCALE_LIST = [16.0, 8.0, 4.0, 2.0, 1.0]
FLOWNET_LR_MULTIPLIER = 0.1
LAMBDA_SMOOTH_DEFAULT = 0.01

TOP_K_FAILURES = 50
FAILURE_SSIM_CEILING = 0.92

# Ambang Ukuran Efek Praktis (Tabel 3.8)
PRACTICAL_DELTA_PSNR = 0.30
PRACTICAL_DELTA_SSIM = 0.01
PRACTICAL_DELTA_LPIPS = 0.01


# ==============================================================================
# SHARED HELPER UTILITIES
# ==============================================================================
def resolve_path(path_str: str | Path) -> Path:
    p = Path(path_str)
    if p.is_absolute() and p.exists():
        return p
    cand = ROOT_DIR / p
    if cand.exists():
        return cand
    return p


def parse_candidate_hierarchy(rel_posix_path: str) -> Tuple[str, str, str, str]:
    """
    Mengurai path relatif di dalam 01_CLIPS_CANDIDATE menjadi:
    (source_folder, Series_Group_ID, Series_ID, Episode_ID).
    """
    clean_rel = str(rel_posix_path).replace("\\", "/").lstrip("/")
    parts = [pt for pt in clean_rel.split("/") if pt]
    source_folder = parts[0] if parts else "UNKNOWN"
    group_id = SERIES_GROUP_MAP.get(source_folder, source_folder.upper())

    if len(parts) >= 4:
        series_id = parts[1]
        episode_id = parts[2]
    elif len(parts) == 3:
        second = parts[1]
        if second.upper().startswith("EP") or second.lower().startswith("ep"):
            series_id = source_folder
            episode_id = second
        else:
            series_id = second
            episode_id = "SINGLE"
    else:
        series_id = source_folder
        episode_id = "SINGLE"

    return source_folder, group_id, series_id, episode_id


def compute_dynamic_timestep(idx_a: float, idx_b: float, idx_c: float) -> float:
    """Timestep dinamis t = (idx_B - idx_A) / (idx_C - idx_A) dalam rentang [0.01, 0.99]."""
    try:
        denom = float(idx_c) - float(idx_a)
        t = (float(idx_b) - float(idx_a)) / denom if denom > 0 else 0.5
    except (TypeError, ValueError):
        t = 0.5
    return max(0.01, min(0.99, t))


def save_lossless_webp_rgb(path: str | Path, rgb_uint8: np.ndarray) -> None:
    """Simpan array RGB uint8 sebagai berkas WebP lossless cepat (method=0, bit-exact MAE=0.0)."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb_uint8).save(str(out_p), format="WEBP", lossless=True, quality=0, method=0)


def load_rgb_uint8(path: str | Path) -> np.ndarray:
    """Muat berkas citra (.webp/.png/.jpg) ke RGB uint8."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Gagal membaca citra: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def read_video_frames_rgb_dict(
    video_path: str | Path, target_indices: Iterable[int]
) -> Dict[int, np.ndarray]:
    """
    Membaca sekumpulan indeks frame (0-based) dari satu berkas video MP4 lossless
    dalam satu kali lintasan sekuensial (streaming di RAM, tanpa menulis ke 03_FRAMES).
    """
    wanted: Set[int] = {int(i) for i in target_indices if int(i) >= 0}
    if not wanted:
        return {}
    max_idx = max(wanted)
    frames_out: Dict[int, np.ndarray] = {}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Tidak dapat membuka video: {video_path}")

    cur = 0
    try:
        while cur <= max_idx:
            if cur in wanted:
                ret, bgr = cap.read()
                if not ret or bgr is None:
                    break
                frames_out[cur] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            else:
                if not cap.grab():
                    break
            cur += 1
    finally:
        cap.release()

    return frames_out


def find_executable(name: str) -> str:
    """Cari binary executable (ffmpeg/ffprobe) di PATH atau folder WinGet Links."""
    found = shutil.which(name)
    if found:
        return found
    winget_exe = Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Links" / f"{name}.exe"
    if winget_exe.exists():
        return str(winget_exe)
    return name


def pad_tensor_to_factor(
    img_tensor: torch.Tensor, factor: int = PAD_FACTOR
) -> Tuple[torch.Tensor, int, int]:
    """
    Pad tensor (B, C, H, W) ke kelipatan `factor` (default 128 -> 1920x1152)
    menggunakan replicate padding. Mengembalikan (padded_tensor, orig_h, orig_w).
    """
    h, w = img_tensor.shape[-2:]
    pad_h = (factor - h % factor) % factor
    pad_w = (factor - w % factor) % factor
    if pad_h == 0 and pad_w == 0:
        return img_tensor, h, w
    return torch.nn.functional.pad(img_tensor, (0, pad_w, 0, pad_h), mode="replicate"), h, w


def compute_otsu_threshold(values: np.ndarray) -> float:
    """Hitung ambang Otsu 1D secara deterministik pada distribusi skor."""
    arr = np.asarray(values, dtype=np.float64)
    clean = arr[np.isfinite(arr)]
    if clean.size == 0:
        return 0.0
    vmin, vmax = float(clean.min()), float(clean.max())
    if vmax - vmin < 1e-12:
        return vmin
    hist, bin_edges = np.histogram(clean, bins=256, range=(vmin, vmax))
    prob = hist.astype(np.float64) / (hist.sum() + 1e-12)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    w1 = np.cumsum(prob)[:-1]
    w2 = 1.0 - w1
    mu1 = np.cumsum(prob * centers)[:-1]
    tot_mean = float(np.sum(prob * centers))
    mu2 = tot_mean - mu1
    valid = (w1 > 1e-12) & (w2 > 1e-12)
    m1 = np.divide(mu1, w1, out=np.zeros_like(mu1), where=valid)
    m2 = np.divide(mu2, w2, out=np.zeros_like(mu2), where=valid)
    inter_var = np.where(valid, w1 * w2 * (m1 - m2) ** 2, 0.0)
    return float(centers[int(np.argmax(inter_var))])
