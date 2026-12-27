"""
Stage 08 v2 — segmentasi karakter vs latar, rekomposisi dua tahap, dan metrik ROI.

Isi modul (CPU, numpy/cv2; onnxruntime & huggingface_hub hanya di-import saat dibutuhkan):
  * AnimeCharacterSegmenter        : alpha karakter anime (skytnt/anime-seg, isnetis.onnx).
  * composite_on_canvas            : tempel RGB ber-alpha di atas kanvas warna polos.
  * extract_triangulated_matte     : matte triangulasi Smith–Blinn dari prediksi di kanvas
                                     hitam dan putih -> (foreground RGB, alpha).
  * recomposite_two_stage          : karakter (foreground ber-alpha) di atas latar tengah,
                                     dengan lubang bekas karakter A/C dibiarkan
                                     ("naive_hold_bg") atau di-inpaint Telea ("inpaint_bg").
  * compute_whole_and_roi_metrics  : PSNR/MAE seluruh frame, ROI karakter, ROI gerak, dan ROI latar.
  * compute_mask_temporal_flicker  : kestabilan temporal mask biner antar-frame berurutan.

Konvensi: semua gambar uint8 RGB [H,W,3]; alpha float32 [H,W] dalam [0,1].
Modul ini tidak pernah mengunduh apa pun saat di-import.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import importlib.util
import os

import cv2
import numpy as np

SEG_SIZE = 1024
ROI_ALPHA_THRESH = 0.5


# ----------------------------------------------------------------------------- DLL CUDA (Windows)

# Handle os.add_dll_directory disimpan di level modul: bila handle di-GC, Windows
# mencabut direktori itu dari jalur pencarian DLL.
_CUDA_DLL_HANDLES: List[object] = []
_CUDA_DLL_DIRS: List[str] = []


def torch_lib_dir(find_spec: Optional[Callable] = None) -> Optional[str]:
    """Lokasi `torch/lib` (berisi cublas/cudnn) tanpa `import torch`; None bila tidak ada."""
    find_spec = find_spec or importlib.util.find_spec
    try:
        spec = find_spec("torch")
    except (ImportError, ValueError):
        return None
    if spec is None:
        return None
    locations = list(spec.submodule_search_locations or [])
    if not locations and spec.origin:
        locations = [os.path.dirname(spec.origin)]
    for loc in locations:
        lib = os.path.join(loc, "lib")
        if os.path.isdir(lib):
            return os.path.abspath(lib)
    return None


def ensure_cuda_dll_dirs(find_spec: Optional[Callable] = None,
                         add_dll_directory: Optional[Callable] = None,
                         environ: Optional[dict] = None) -> List[str]:
    """
    Daftarkan `torch/lib` sebagai direktori DLL agar CUDAExecutionProvider
    onnxruntime-gpu menemukan cublasLt64_12.dll/cudnn64_9.dll. Idempoten; aman
    bila torch tidak terpasang (mengembalikan list kosong). -> direktori terdaftar.
    """
    environ = os.environ if environ is None else environ
    if add_dll_directory is None:
        add_dll_directory = getattr(os, "add_dll_directory", None)
    lib = torch_lib_dir(find_spec)
    if lib is None:
        return list(_CUDA_DLL_DIRS)
    key = os.path.normcase(lib)
    if key not in {os.path.normcase(d) for d in _CUDA_DLL_DIRS}:
        if add_dll_directory is not None:
            try:
                _CUDA_DLL_HANDLES.append(add_dll_directory(lib))
            except OSError:
                pass
        _CUDA_DLL_DIRS.append(lib)
    parts = [p for p in environ.get("PATH", "").split(os.pathsep) if p]
    if key not in {os.path.normcase(os.path.abspath(p)) for p in parts}:
        environ["PATH"] = os.pathsep.join([lib] + parts)
    return list(_CUDA_DLL_DIRS)


# ----------------------------------------------------------------------------- validasi

def _check_rgb_u8(name: str, x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.dtype != np.uint8 or x.ndim != 3 or x.shape[-1] != 3 or x.shape[0] == 0 or x.shape[1] == 0:
        raise ValueError(f"{name}: harus uint8 [H,W,3], didapat {x.dtype} {x.shape}")
    return x


def _check_alpha(name: str, a: np.ndarray, hw: Tuple[int, int]) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 3 and a.shape[-1] == 1:
        a = a[..., 0]
    if a.shape != tuple(hw):
        raise ValueError(f"{name}: bentuk {a.shape} != {tuple(hw)}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name}: berisi NaN/inf")
    return np.clip(a, 0.0, 1.0)


def _to_u8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------- segmenter

class AnimeCharacterSegmenter:
    """
    Alpha karakter anime per frame.

    Jalur ONNX (skytnt/anime-seg): letterbox sisi panjang ke 1024, input "img"
    float32 [1,3,1024,1024] RGB /255.0, output "mask" [1,1,1024,1024]; area padding
    dibuang lalu di-resize balik ke H×W. Model diunduh (hf_hub_download) dan sesi
    onnxruntime dibuat secara lazy pada pemanggilan pertama.

    Provider: CUDAExecutionProvider lalu CPUExecutionProvider bila prefer_cuda dan
    CUDA tersedia di onnxruntime; selain itu CPU saja. Saat prefer_cuda/require_cuda,
    `torch/lib` didaftarkan dulu sebagai direktori DLL (ensure_cuda_dll_dirs).
    require_cuda=True melempar RuntimeError bila sesi tidak aktif di CUDA (tidak
    pernah diam-diam jatuh ke CPU). SessionOptions memakai
    ORT_ENABLE_ALL dan intra_op_num_threads = intra_op_threads, atau
    max(1, cpu_count // 2) bila intra_op_threads <= 0.

    `predict_fn(rgb_u8) -> alpha[H,W]` bila diberikan menggantikan jalur ONNX
    (dipakai uji offline atau model lain).
    """

    def __init__(
        self,
        onnx_path: Optional[str] = None,
        repo_id: str = "skytnt/anime-seg",
        filename: str = "isnetis.onnx",
        cache_dir: Optional[str] = None,
        predict_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        prefer_cuda: bool = True,
        intra_op_threads: int = 0,
        require_cuda: bool = False,
    ) -> None:
        self.onnx_path = onnx_path
        self.require_cuda = bool(require_cuda)
        self.prefer_cuda = bool(prefer_cuda) or self.require_cuda
        self.intra_op_threads = int(intra_op_threads)
        self.repo_id = repo_id
        self.filename = filename
        self.cache_dir = cache_dir
        self.predict_fn = predict_fn
        self._sess = None

    def _session(self):
        if self._sess is None:
            path = self.onnx_path
            if path is None:
                from huggingface_hub import hf_hub_download
                path = hf_hub_download(self.repo_id, self.filename, cache_dir=self.cache_dir)
            if self.prefer_cuda:
                ensure_cuda_dll_dirs()
            import onnxruntime as ort
            available = ort.get_available_providers()
            if self.require_cuda and "CUDAExecutionProvider" not in set(available):
                raise RuntimeError("AnimeCharacterSegmenter: require_cuda=True tetapi CUDAExecutionProvider "
                                   f"tidak tersedia di onnxruntime (available={list(available)}).")
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.intra_op_num_threads = self._resolve_intra_op_threads(self.intra_op_threads)
            providers = self._select_providers(available, self.prefer_cuda)
            sess = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
            active = list(sess.get_providers())
            print(f"AnimeCharacterSegmenter active_providers={active}", flush=True)
            if self.require_cuda and "CUDAExecutionProvider" not in active:
                raise RuntimeError("AnimeCharacterSegmenter: sesi jatuh ke CPU walau require_cuda=True "
                                   f"(active_providers={active}); periksa DLL CUDA/cuDNN di torch/lib.")
            self._sess = sess
        return self._sess

    @staticmethod
    def _resolve_intra_op_threads(intra_op_threads: int) -> int:
        if int(intra_op_threads) > 0:
            return int(intra_op_threads)
        return max(1, (os.cpu_count() or 4) // 2)

    @staticmethod
    def _select_providers(available: Sequence[str], prefer_cuda: bool) -> list:
        if prefer_cuda and "CUDAExecutionProvider" in set(available):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    @staticmethod
    def letterbox(rgb_u8: np.ndarray, size: int = SEG_SIZE) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """-> (input float32 [1,3,size,size], (top, left, h_in, w_in))."""
        h0, w0 = rgb_u8.shape[:2]
        if h0 > w0:
            h, w = size, max(1, int(size * w0 / h0))
        else:
            h, w = max(1, int(size * h0 / w0)), size
        top, left = (size - h) // 2, (size - w) // 2
        canvas = np.zeros((size, size, 3), dtype=np.float32)
        canvas[top:top + h, left:left + w] = cv2.resize(rgb_u8.astype(np.float32) / 255.0, (w, h),
                                                        interpolation=cv2.INTER_LINEAR)
        return canvas.transpose(2, 0, 1)[None].copy(), (top, left, h, w)

    def predict_alpha(self, rgb_u8: np.ndarray) -> np.ndarray:
        rgb_u8 = _check_rgb_u8("rgb_u8", rgb_u8)
        h0, w0 = rgb_u8.shape[:2]
        if self.predict_fn is not None:
            return _check_alpha("predict_fn", self.predict_fn(rgb_u8), (h0, w0))
        x, (top, left, h, w) = self.letterbox(rgb_u8)
        out = self._session().run(["mask"], {"img": x})[0]
        m = np.asarray(out, dtype=np.float32).reshape(out.shape[-2], out.shape[-1])
        m = m[top:top + h, left:left + w]
        m = cv2.resize(m, (w0, h0), interpolation=cv2.INTER_LINEAR)
        return _check_alpha("onnx mask", m, (h0, w0))


# ----------------------------------------------------------------------------- komposit & matte

def composite_on_canvas(rgb_u8: np.ndarray, alpha: np.ndarray,
                        canvas_rgb: Tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
    """out = alpha·rgb + (1−alpha)·canvas, dibulatkan ke uint8."""
    rgb_u8 = _check_rgb_u8("rgb_u8", rgb_u8)
    a = _check_alpha("alpha", alpha, rgb_u8.shape[:2])[..., None]
    canvas = np.asarray(canvas_rgb, dtype=np.float32).reshape(1, 1, 3)
    if canvas.size != 3 or np.any(canvas < 0) or np.any(canvas > 255):
        raise ValueError("canvas_rgb harus 3 nilai 0..255")
    return _to_u8(a * rgb_u8.astype(np.float32) + (1.0 - a) * canvas)


def extract_triangulated_matte(pred_on_black_u8: np.ndarray,
                               pred_on_white_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Triangulasi Smith–Blinn dengan latar B=0 dan W=255:
        C_k = αF,  C_w = αF + (1−α)·255  =>  α = 1 − mean_c(C_w − C_k)/255,  F = C_k/α.
    Mengembalikan (F uint8 tak-premultiplied, α float32). Di α≈0, F = 0.
    """
    cb = _check_rgb_u8("pred_on_black_u8", pred_on_black_u8).astype(np.float32)
    cw = _check_rgb_u8("pred_on_white_u8", pred_on_white_u8).astype(np.float32)
    if cb.shape != cw.shape:
        raise ValueError(f"bentuk berbeda {cb.shape} vs {cw.shape}")
    alpha = np.clip(1.0 - (cw - cb).mean(axis=-1) / 255.0, 0.0, 1.0).astype(np.float32)
    safe = alpha > 1e-3
    fg = np.zeros_like(cb)
    fg[safe] = cb[safe] / alpha[safe][:, None]
    return _to_u8(fg), alpha


RECOMPOSITE_MODES = ("naive_hold_bg", "inpaint_bg")


def recomposite_two_stage(
    fg_rgb_u8: np.ndarray,
    alpha_b: np.ndarray,
    frame_a_u8: np.ndarray,
    frame_c_u8: np.ndarray,
    alpha_a: np.ndarray,
    alpha_c: np.ndarray,
    bg_interp_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    mode: str = "inpaint_bg",
    hole_thresh: float = 0.25,
    inpaint_radius: int = 5,
) -> Dict[str, np.ndarray]:
    """
    Tahap 1 — latar tengah: bg_interp_fn(A, C) bila ada, selain itu tahan latar A.
    Lubang = piksel tempat karakter berada di A atau C (max(alpha_a, alpha_c) > hole_thresh);
    di sana latar tengah tercemar karakter dan tidak dapat dipercaya.
      * "naive_hold_bg": lubang dibiarkan (baseline; sisa karakter A/C terlihat).
      * "inpaint_bg"   : lubang didilasi 5×5 lalu diisi cv2.inpaint Telea (radius inpaint_radius).
    Tahap 2 — composited = alpha_b·fg + (1−alpha_b)·bg_mid.
    Kembalian: {"composited_u8", "hole_mask_u8" (0/255, mask yang dipakai), "bg_mid_u8"}.
    """
    if mode not in RECOMPOSITE_MODES:
        raise ValueError(f"mode harus salah satu {RECOMPOSITE_MODES}")
    if not (0.0 <= float(hole_thresh) < 1.0):
        raise ValueError("hole_thresh harus 0..1")
    if int(inpaint_radius) < 1:
        raise ValueError("inpaint_radius harus >= 1")
    fg = _check_rgb_u8("fg_rgb_u8", fg_rgb_u8)
    a_img = _check_rgb_u8("frame_a_u8", frame_a_u8)
    c_img = _check_rgb_u8("frame_c_u8", frame_c_u8)
    hw = fg.shape[:2]
    if a_img.shape != fg.shape or c_img.shape != fg.shape:
        raise ValueError("fg, frame_a, frame_c harus berbentuk sama")
    ab = _check_alpha("alpha_b", alpha_b, hw)
    aa = _check_alpha("alpha_a", alpha_a, hw)
    ac = _check_alpha("alpha_c", alpha_c, hw)

    if bg_interp_fn is not None:
        bg_mid = _check_rgb_u8("bg_interp_fn", np.asarray(bg_interp_fn(a_img, c_img)))
        if bg_mid.shape != fg.shape:
            raise ValueError(f"bg_interp_fn: bentuk {bg_mid.shape} != {fg.shape}")
        bg_mid = bg_mid.copy()
    else:
        bg_mid = a_img.copy()

    hole = (np.maximum(aa, ac) > float(hole_thresh)).astype(np.uint8) * 255
    if mode == "inpaint_bg":
        hole = cv2.dilate(hole, np.ones((5, 5), np.uint8), iterations=1)
        if hole.any():
            bg_mid = cv2.inpaint(np.ascontiguousarray(bg_mid), hole, float(inpaint_radius), cv2.INPAINT_TELEA)

    a3 = ab[..., None]
    comp = _to_u8(a3 * fg.astype(np.float32) + (1.0 - a3) * bg_mid.astype(np.float32))
    return {"composited_u8": comp, "hole_mask_u8": hole, "bg_mid_u8": bg_mid}


# ----------------------------------------------------------------------------- metrik

def _psnr_mae(pred: np.ndarray, gt: np.ndarray, mask: Optional[np.ndarray]) -> Tuple[float, float]:
    d = pred.astype(np.float64) - gt.astype(np.float64)
    if mask is not None:
        d = d[mask]
    mse = float(np.mean(d ** 2))
    mae = float(np.mean(np.abs(d)))
    psnr = float("inf") if mse == 0.0 else 10.0 * np.log10(255.0 ** 2 / mse)
    return psnr, mae


def compute_whole_and_roi_metrics(
    pred_u8: np.ndarray,
    gt_u8: np.ndarray,
    frame_a_u8: np.ndarray,
    frame_c_u8: np.ndarray,
    char_alpha_gt: Optional[np.ndarray] = None,
    motion_diff_thresh: float = 12.0,
    min_roi_px: int = 64,
    bg_alpha_thresh: float = 0.1,
) -> Dict[str, float]:
    """
    PSNR (puncak 255) dan MAE (skala 0..255) pada:
      * whole  : seluruh frame.
      * char   : char_alpha_gt > 0.5 (NaN semua bila char_alpha_gt None).
      * motion : piksel dengan max_c max(|A−GT|, |C−GT|) > motion_diff_thresh, yaitu
                 piksel yang berubah terhadap frame input. Ini ADAPTASI berbasis ambang
                 selisih piksel atas konsep pemisahan skor Whole vs Motion-RoI pada
                 AnimeInterp (Siyao dkk., CVPR 2021 §4.2), BUKAN reproduksinya: benchmark
                 asli (ATD-12K) memakai anotasi RoI dari dataset, sedangkan di sini RoI
                 diturunkan otomatis tanpa dilasi. Angka motion_roi_* tidak dapat
                 dibandingkan langsung dengan tabel RoI di paper tersebut.
      * bg     : char_alpha_gt < bg_alpha_thresh (latar yang jelas bukan karakter;
                 tepi semi-transparan dikecualikan). NaN semua bila char_alpha_gt None.
    Urutan key: 8 key lama (whole, char_roi, motion_roi) lalu bg_roi_psnr/mae/frac.
    ROI dengan piksel < min_roi_px: psnr/mae = NaN, frac tetap dilaporkan.
    PSNR = inf bila MSE = 0.
    """
    pred = _check_rgb_u8("pred_u8", pred_u8)
    gt = _check_rgb_u8("gt_u8", gt_u8)
    a = _check_rgb_u8("frame_a_u8", frame_a_u8)
    c = _check_rgb_u8("frame_c_u8", frame_c_u8)
    if not (pred.shape == gt.shape == a.shape == c.shape):
        raise ValueError("pred, gt, frame_a, frame_c harus berbentuk sama")
    hw = gt.shape[:2]
    n = float(hw[0] * hw[1])
    nan = float("nan")

    out: Dict[str, float] = {}
    out["whole_psnr"], out["whole_mae"] = _psnr_mae(pred, gt, None)

    def roi(prefix: str, m: Optional[np.ndarray]) -> None:
        if m is None:
            out.update({f"{prefix}_psnr": nan, f"{prefix}_mae": nan, f"{prefix}_frac": nan})
            return
        k = int(m.sum())
        out[f"{prefix}_frac"] = k / n
        if k < int(min_roi_px):
            out[f"{prefix}_psnr"], out[f"{prefix}_mae"] = nan, nan
        else:
            out[f"{prefix}_psnr"], out[f"{prefix}_mae"] = _psnr_mae(pred, gt, m)

    alpha_gt = None if char_alpha_gt is None else _check_alpha("char_alpha_gt", char_alpha_gt, hw)
    roi("char_roi", None if alpha_gt is None else alpha_gt > ROI_ALPHA_THRESH)
    roi("bg_roi", None if alpha_gt is None else alpha_gt < float(bg_alpha_thresh))
    g = gt.astype(np.int16)
    diff = np.maximum(np.abs(a.astype(np.int16) - g), np.abs(c.astype(np.int16) - g)).max(axis=-1)
    roi("motion_roi", diff > float(motion_diff_thresh))
    order = ["whole_psnr", "whole_mae", "char_roi_psnr", "char_roi_mae", "char_roi_frac",
             "motion_roi_psnr", "motion_roi_mae", "motion_roi_frac",
             "bg_roi_psnr", "bg_roi_mae", "bg_roi_frac"]
    return {k: float(out[k]) for k in order}


def compute_mask_temporal_flicker(alphas: Sequence[np.ndarray], thresh: float = 0.5) -> Dict[str, float | int]:
    """
    Mask biner M_t = alpha_t > thresh, untuk T >= 2 frame berurutan berbentuk sama.
      * adj_iou_median / adj_iou_min : IoU(M_t, M_{t+1}); kedua mask kosong -> 1.0.
      * area_jump_p95_pct            : p95 dari |area_{t+1} − area_t| / (H·W) × 100, yaitu
                                       lompatan luas dalam persen luas layar (tetap terbatas
                                       0..100 walau mask kosong).
      * empty_mask_frames            : jumlah frame dengan mask kosong (0 piksel).
      * boundary_xor_mean            : rata-rata fraksi piksel yang berganti label
                                       (|M_t XOR M_{t+1}| / (H·W)); perubahan mask terjadi di batas.
    """
    if len(alphas) < 2:
        raise ValueError("butuh minimal 2 alpha")
    first = np.asarray(alphas[0])
    if first.ndim == 3 and first.shape[-1] == 1:
        first = first[..., 0]
    hw = first.shape
    if len(hw) != 2:
        raise ValueError("alpha harus [H,W]")
    masks = [_check_alpha(f"alphas[{i}]", a, hw) > float(thresh) for i, a in enumerate(alphas)]
    n = float(hw[0] * hw[1])
    ious, jumps, xors = [], [], []
    for m0, m1 in zip(masks[:-1], masks[1:]):
        inter = int(np.logical_and(m0, m1).sum())
        union = int(np.logical_or(m0, m1).sum())
        ious.append(1.0 if union == 0 else inter / union)
        a0, a1 = int(m0.sum()), int(m1.sum())
        jumps.append(abs(a1 - a0) / n * 100.0)
        xors.append(int(np.logical_xor(m0, m1).sum()) / n)
    return {"adj_iou_median": float(np.median(ious)), "adj_iou_min": float(np.min(ious)),
            "area_jump_p95_pct": float(np.percentile(jumps, 95)), "boundary_xor_mean": float(np.mean(xors)),
            "empty_mask_frames": int(sum(1 for m in masks if not m.any()))}
