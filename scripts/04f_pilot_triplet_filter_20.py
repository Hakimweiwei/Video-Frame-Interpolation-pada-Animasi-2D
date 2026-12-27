"""Pilot filter triplet A/B/C: crop 1:1 576x576 berbasis karakter (deteksi ONNX CPU/CUDA, segmentasi opsional)."""
import argparse
import csv
import importlib.util
import random
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
CROP = 576
MODEL_REPO = "deepghs/anime_person_detection"
MODEL_FILE = "person_detect_v1.3_s/model.onnx"
MODEL_REVISION = "e39c744c22432ad01f91dd254fe2b02c8d878b8c"
GOOD = """1154_T0001 0747_T0001 2342_T0005 5303_T0005 0055_T0003
          2737_T0012 0786_T0030 0829_T0001 0001_T0020 0811_T0006""".split()
BAD = """0018_T0017 0686_T0010 0846_T0042 4138_T0037 0976_T0015
         3800_T0003 4366_T0020 4011_T0007 4170_T0003 0750_T0003""".split()

# Detection / framing thresholds.
CAND_CONF = 0.18          # candidates kept by the decoder (dark/fast scenes)
STRONG_CONF = 0.30        # a frame "has" the character at this score
BRIDGE_CONF = 0.42        # A and C must both reach this to interpolate a missing B box
DARK_MEAN = 75            # mean luma below which a gamma-lifted second pass is tried
DARK_GAMMA = 0.60
# Motion thresholds (gray levels after a 5x5 median blur).
DIFF_LEVEL = 15
MIN_MAE, MIN_BLOB = 3.5, 0.04
MAX_RIGID_INLIER = 0.70
MAX_ASYM_MAE, MAX_ASYM_BLOB = 2.8, 3.2
OPEN_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
# Dense-flow gate on the actor core (crop downscaled to 288x288, flow rescaled to crop pixels).
FLOW_SIZE = 288
MIN_FLOW_NONRIGID_P75 = 12.5   # px; spread of flow around the core median (pose change)
MIN_CORE_FLOW_P50 = 11.0       # px; typical core displacement (v5: 5.0 -> 11.0, kills on-2s holds / haze)
MIN_CORE_SOLID = 0.08          # fraction of core covered by solid (11x11-opened) change blobs
SOLID_LEVEL = 18
SOLID_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
CORE_ERODE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
MIN_CONTAINMENT = 0.25
MIN_BOX_COVERAGE, MIN_BOX_SIDE = 0.25, 140
MAX_FLOW_ASYM = 2.5            # AB vs BC imbalance of core flow / solid change (on-2s sparks, half holds)
BG_BOX_FRAC, BG_BOX_MAX_DEFORM, BG_BOX_RATIO = 0.20, 25.0, 1.8
MAX_TRACKS = 6
# Letterbox: a uniform dark band at a crop edge followed by clearly brighter content.
BAR_MIN_PX, BAR_PROBE_PX = 8, 24
BAR_DARK_MEAN, BAR_DARK_STD, BAR_NEXT_MEAN = 6.0, 2.0, 15.0


def nms(boxes, iou=0.45):
    if not boxes:
        return []
    xywh = [[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in boxes]
    keep = cv2.dnn.NMSBoxes(xywh, [float(b[4]) for b in boxes], CAND_CONF, iou)
    return [boxes[i] for i in np.asarray(keep).reshape(-1)]


def decode_boxes(predictions, scale, pad_x, pad_y, width, height, conf=CAND_CONF):
    if predictions.ndim != 2 or predictions.shape[0] != 5:
        raise ValueError(f"Unexpected detector output shape: {predictions.shape}")
    candidates = predictions[:, predictions[4] >= conf].T
    if not len(candidates):
        return []
    xywh = candidates[:, :4].copy()
    xywh[:, :2] -= xywh[:, 2:] / 2
    scores = candidates[:, 4].tolist()
    keep = cv2.dnn.NMSBoxes(xywh.tolist(), scores, conf, 0.45)
    boxes = []
    for index in np.asarray(keep).reshape(-1):
        x, y, w, h = xywh[index]
        x0, x1 = np.clip(np.rint((np.array([x, x + w]) - pad_x) / scale), 0, width)
        y0, y1 = np.clip(np.rint((np.array([y, y + h]) - pad_y) / scale), 0, height)
        if x1 > x0 and y1 > y0:
            boxes.append((int(x0), int(y0), int(x1), int(y1), scores[index]))
    return boxes


DEVICES = ("auto", "cuda", "cpu")


def select_providers(available, device="auto"):
    if device not in DEVICES:
        raise ValueError(f"device must be one of {DEVICES}, got {device!r}")
    has_cuda = "CUDAExecutionProvider" in available
    if device == "cuda" and not has_cuda:
        raise RuntimeError("--device cuda diminta, tetapi CUDAExecutionProvider tidak tersedia "
                           "(onnxruntime-gpu belum terpasang). Gunakan --device auto atau --device cpu.")
    if device in ("auto", "cuda") and has_cuda:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def gamma_lift(rgb, gamma=DARK_GAMMA):
    lut = (np.power(np.arange(256) / 255.0, gamma) * 255.0 + 0.5).astype(np.uint8)
    return cv2.LUT(rgb, lut)


_ROI_MODULE = None


def roi_module():
    """scripts/vfi_v2/character_bg_roi.py, dimuat sekali (sumber ensure_cuda_dll_dirs & segmenter)."""
    global _ROI_MODULE
    if _ROI_MODULE is None:
        spec = importlib.util.spec_from_file_location("pilot_character_bg_roi",
                                                      ROOT / "scripts/vfi_v2/character_bg_roi.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _ROI_MODULE = module
    return _ROI_MODULE


def ensure_cuda_dll_dirs():
    return roi_module().ensure_cuda_dll_dirs()


class PersonDetector:
    def __init__(self, model_path, device="auto"):
        if device != "cpu":
            ensure_cuda_dll_dirs()  # torch/lib -> cublasLt/cudnn sebelum sesi ONNX dibuat
        import onnxruntime as ort

        providers = select_providers(ort.get_available_providers(), device)
        if model_path is None:
            from huggingface_hub import hf_hub_download

            model_path = hf_hub_download(MODEL_REPO, MODEL_FILE, revision=MODEL_REVISION)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(model_path), options, providers=providers)
        self.active_providers = list(self.session.get_providers())
        print(f"PersonDetector device={device} active_providers={self.active_providers}", flush=True)
        if device == "cuda" and "CUDAExecutionProvider" not in self.active_providers:
            raise RuntimeError("--device cuda diminta, tetapi sesi detektor jatuh ke "
                               f"{self.active_providers} (DLL CUDA/cuDNN gagal dimuat; periksa torch/lib).")
        self.input = self.session.get_inputs()[0]

    def _detect(self, rgb):
        h, w = rgb.shape[:2]
        input_h, input_w = self.input.shape[-2:]
        if not isinstance(input_h, int) or not isinstance(input_w, int):
            input_h = input_w = 640
        scale = min(input_w / w, input_h / h)
        scaled_w, scaled_h = round(w * scale), round(h * scale)
        pad_x, pad_y = (input_w - scaled_w) // 2, (input_h - scaled_h) // 2
        canvas = np.full((input_h, input_w, 3), 114, dtype=np.uint8)
        canvas[pad_y:pad_y + scaled_h, pad_x:pad_x + scaled_w] = cv2.resize(
            rgb, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA
        )
        tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        output = self.session.run(None, {self.input.name: tensor})[0]
        return decode_boxes(output[0], scale, pad_x, pad_y, w, h)

    def __call__(self, rgb):
        boxes = self._detect(rgb)
        if rgb.mean() < DARK_MEAN and not any(b[4] >= STRONG_CONF for b in boxes):
            boxes = nms(boxes + self._detect(gamma_lift(rgb)))
        return boxes


def center(box):
    x0, y0, x1, y1 = box[:4]
    return np.array(((x0 + x1) / 2, (y0 + y1) / 2))


def area(box):
    return max(box[2] - box[0], 0) * max(box[3] - box[1], 0)


def matching_box(anchor, candidates):
    def cost(box):
        distance = np.linalg.norm(center(anchor) - center(box))
        size_change = abs(np.log(max(area(box), 1) / max(area(anchor), 1)))
        return distance / np.sqrt(max(area(anchor), 1)) + 0.5 * size_change - 0.2 * box[4]

    return min(candidates, key=cost)


def spatially_close(a, b):
    ratio = max(area(a), 1) / max(area(b), 1)
    return max(ratio, 1 / ratio) < 2.5 and np.linalg.norm(center(a) - center(b)) < 0.55 * CROP


def _interp_box(a, c):
    return tuple(int(round((p + q) / 2)) for p, q in zip(a[:4], c[:4])) + (min(a[4], c[4]),)


def _complete_track(seed_i, seed, detections, strong):
    """Extend one seed box to a 3-frame actor track. Returns (boxes, bridge) or None."""
    boxes, bridge = [None] * 3, "strong"
    boxes[seed_i] = seed
    for i in range(3):
        if i == seed_i:
            continue
        close = [b for b in strong[i] if spatially_close(seed, b)]
        if close:
            boxes[i] = matching_box(seed, close)
            continue
        weak = [b for b in detections[i] if CAND_CONF <= b[4] < STRONG_CONF and spatially_close(seed, b)]
        if weak:
            boxes[i] = matching_box(seed, weak)
            bridge = f"weak_{'ABC'[i]}"
    if boxes[1] is None and boxes[0] is not None and boxes[2] is not None:
        a, c = boxes[0], boxes[2]
        if min(a[4], c[4]) >= BRIDGE_CONF and spatially_close(a, c):
            boxes[1], bridge = _interp_box(a, c), "interp_B"
    if any(box is None for box in boxes):
        return None
    if sum(box[4] >= STRONG_CONF for box in boxes) < 2:  # two of three frames need a strong detection
        return None
    return tuple(boxes), bridge


def candidate_tracks(detections):
    """All distinct 3-frame actor tracks, seeded from strong B boxes and from strong A boxes not used yet."""
    strong = [sorted((b for b in det if b[4] >= STRONG_CONF), key=lambda b: -b[4]) for det in detections]
    tracks, seen = [], set()
    for seed_i in (1, 0):
        for seed in strong[seed_i]:
            if seed_i == 0 and any(t[0][0] == seed for t in tracks):
                continue
            track = _complete_track(seed_i, seed, detections, strong)
            if track and track[0] not in seen:
                seen.add(track[0])
                tracks.append(track)
    return tracks


def bridge_boxes(detections):
    """Compatibility wrapper: the first candidate track (highest-score B seed), or (None, "")."""
    tracks = candidate_tracks(detections)
    if not tracks:
        return None, ""
    boxes, bridge = tracks[0]
    return list(boxes), bridge


def track_activity(med, boxes):
    """Cheap motion score: weaker of the AB / BC mean abs differences inside each pair's union box."""
    h, w = med[0].shape
    scores = []
    for i in (0, 1):
        x0, y0, x1, y1 = union_rect(boxes[i], boxes[i + 1], w, h)
        if x1 <= x0 or y1 <= y0:
            return 0.0
        scores.append(float(cv2.absdiff(med[i][y0:y1, x0:x1], med[i + 1][y0:y1, x0:x1]).mean()))
    return min(scores)


def frame_histogram(rgb):
    """L1-normalised 12x8x8 HSV histogram of a 320x180 thumbnail (cacheable per frame)."""
    small = cv2.resize(rgb, (320, 180), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 8, 8], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(hist, hist, norm_type=cv2.NORM_L1)


def hist_distances(histograms):
    a, b, c = histograms
    return [cv2.compareHist(x, y, cv2.HISTCMP_BHATTACHARYYA) for x, y in ((a, b), (b, c), (a, c))]


def histogram_distances(frames):
    return hist_distances([frame_histogram(rgb) for rgb in frames])


def phase_correlate(a, b, window=None):
    # OpenCV may write into its inputs when a window is given; always hand it private copies.
    a = np.ascontiguousarray(a, dtype=np.float32).copy()
    b = np.ascontiguousarray(b, dtype=np.float32).copy()
    if window is None:
        return cv2.phaseCorrelate(a, b)
    return cv2.phaseCorrelate(a, b, window.copy())


def background_mask(shape, boxes, pad=12):
    h, w = shape
    mask = np.full((h, w), 255, dtype=np.uint8)
    for x0, y0, x1, y1, *_ in boxes:
        mask[max(y0 - pad, 0):y1 + pad, max(x0 - pad, 0):x1 + pad] = 0
    return mask


def camera_transform(a, b, current_boxes, next_boxes):
    # The transform maps A to B. Fit it to background features outside all detections.
    h, w = a.shape
    mask = background_mask((h, w), (*current_boxes, *next_boxes))
    points = cv2.goodFeaturesToTrack(a, 300, 0.015, 16, mask=mask)
    if points is not None and len(points) >= 12:
        predicted, status, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None, winSize=(31, 31))
        valid = status.ravel().astype(bool)
        if valid.sum() >= 12:
            arp = points[valid, 0]
            brp = predicted[valid, 0]
            transform, inliers = cv2.estimateAffinePartial2D(arp, brp, ransacReprojThreshold=2.0)
            if transform is not None and inliers.sum() >= 10 and inliers.mean() >= 0.45:
                return transform, "background_affine"

    # Background texture can be sparse. Window the masked phase correlation.
    if np.count_nonzero(mask) < mask.size * 0.20:
        return np.eye(2, 3), "low_confidence"
    background = mask.astype(np.float32) / 255
    window = cv2.createHanningWindow((w, h), cv2.CV_32F)
    shift, response = phase_correlate(a.astype(np.float32) * background, b.astype(np.float32) * background, window)
    if response >= 0.12 and np.linalg.norm(shift) < min(h, w) * 0.3:
        return np.array(((1, 0, shift[0]), (0, 1, shift[1]))), "background_phase"
    return np.eye(2, 3), "low_confidence"


def box_mask(shape, box, inset_x=0.0, inset_y=0.0):
    h, w = shape
    x0, y0, x1, y1 = box[:4]
    ix, iy = int((x1 - x0) * inset_x), int((y1 - y0) * inset_y)
    mask = np.zeros((h, w), dtype=bool)
    mask[max(y0 + iy, 0):max(y1 - iy, 0), max(x0 + ix, 0):max(x1 - ix, 0)] = True
    return mask


def union_rect(box_a, box_b, w, h):
    return (max(min(box_a[0], box_b[0]), 0), max(min(box_a[1], box_b[1]), 0),
            min(max(box_a[2], box_b[2]), w), min(max(box_a[3], box_b[3]), h))


def diff_stats(a_med, b_med, transform, roi, support):
    """Mean abs diff and opened-blob fraction of A (warped by transform) vs B inside support."""
    if transform is None:
        aligned = a_med[roi]
    else:
        # Warp straight into the crop window: shift the output origin by (-x0, -y0). The source is still the
        # full frame, so BORDER_REPLICATE sees the same borders as a full-frame warp.
        h, w = b_med.shape
        ys, xs = roi
        y0, y1, _ = ys.indices(h)
        x0, x1, _ = xs.indices(w)
        local = np.array(transform, dtype=np.float64).copy()
        local[0, 2] -= x0
        local[1, 2] -= y0
        aligned = cv2.warpAffine(a_med, local, (x1 - x0, y1 - y0), borderMode=cv2.BORDER_REPLICATE)
    diff = cv2.absdiff(aligned, b_med[roi])
    blob = cv2.morphologyEx((diff >= DIFF_LEVEL).astype(np.uint8), cv2.MORPH_OPEN, OPEN_KERNEL)
    if not support.any():
        return 0.0, 0.0
    return float(diff[support].mean()), float(blob[support].mean())


def character_phase(a, b, box_a, box_b):
    h, w = a.shape
    x0, y0, x1, y1 = union_rect(box_a, box_b, w, h)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None, 0.0
    window = cv2.createHanningWindow((x1 - x0, y1 - y0), cv2.CV_32F)
    shift, _ = phase_correlate(a[y0:y1, x0:x1], b[y0:y1, x0:x1], window)
    norm = float(np.hypot(*shift))
    if norm >= 0.5 * min(x1 - x0, y1 - y0):
        return None, norm
    return np.array(((1, 0, shift[0]), (0, 1, shift[1])), dtype=np.float64), norm


def character_affine(a, b, box_a, box_b, crop):
    """Partial affine fit on features inside the actor boxes. Returns (transform or None, inlier ratio)."""
    h, w = a.shape
    x0, y0, x1, y1 = union_rect(box_a, box_b, w, h)
    region = np.zeros((h, w), dtype=np.uint8)
    region[y0:y1, x0:x1] = 255
    points = cv2.goodFeaturesToTrack(a, 300, 0.01, 7, mask=region)
    if points is None or len(points) < 12:
        cx, cy = crop
        region[:] = 0
        region[cy:cy + CROP, cx:cx + CROP] = 255
        points = cv2.goodFeaturesToTrack(a, 300, 0.01, 7, mask=region)
    if points is None or len(points) < 12:
        return None, 0.0
    predicted, status, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None, winSize=(21, 21), maxLevel=3)
    valid = status.ravel().astype(bool)
    if valid.sum() < 12:
        return None, 0.0
    transform, inliers = cv2.estimateAffinePartial2D(points[valid, 0], predicted[valid, 0],
                                                     ransacReprojThreshold=2.5)
    if transform is None or inliers is None or inliers.sum() < 10:
        return None, 0.0
    scale = float(np.hypot(transform[0, 0], transform[1, 0]))
    if not 0.80 <= scale <= 1.25:
        return None, 0.0
    return transform, float(inliers.mean())


def character_motion(gray_a, gray_b, med_a, med_b, box_a, box_b, all_a, all_b, crop):
    """Raw / character-phase / character-affine residuals inside the eroded actor boxes."""
    h, w = gray_b.shape
    x, y = crop
    roi = np.s_[y:y + CROP, x:x + CROP]
    support = (box_mask((h, w), box_a, 0.15, 0.10) | box_mask((h, w), box_b, 0.15, 0.10))[roi]

    phase_t, shift_norm = character_phase(med_a, med_b, box_a, box_b)
    affine_t, rigid_inlier = character_affine(gray_a, gray_b, box_a, box_b, crop)
    transforms = {"raw": None, "char_phase": phase_t, "char_affine": affine_t}
    stats = {name: (diff_stats(med_a, med_b, t, roi, support) if (name == "raw" or t is not None) else None)
             for name, t in transforms.items()}
    raw_mae, raw_blob = stats["raw"]
    measured = [s for s in stats.values() if s is not None]
    deform_mae = min(s[0] for s in measured)
    deform_blob = min(s[1] for s in measured)

    # v5: the full-frame camera_transform fit fed no gate and dominated runtime; it is no longer computed.
    method = "skipped"
    bg = background_mask((h, w), (*all_a, *all_b)) > 0
    bg_frac = float(bg.mean())
    bg_raw_mae = float(cv2.absdiff(med_a, med_b)[bg].mean()) if bg.any() else 0.0
    bg_shift = float("inf")
    return {
        "raw_mae": raw_mae, "raw_blob": raw_blob,
        "phase_mae": stats["char_phase"][0] if stats["char_phase"] else np.nan,
        "aff_mae": stats["char_affine"][0] if stats["char_affine"] else np.nan,
        "deform_mae": deform_mae, "deform_blob": deform_blob,
        "char_shift_norm": shift_norm, "char_rigid_inlier": rigid_inlier,
        "bg_raw_mae": bg_raw_mae, "bg_shift_norm": bg_shift, "bg_mask_frac": bg_frac,
        "camera": method,
        "_transforms": transforms,
    }


def flow_gate(gray_a, gray_b, med_a, med_b, box_a, box_b, crop):
    """Dense DIS flow on the actor core: rejects rigid slides, near-static cores and edge-only motion."""
    h, w = gray_a.shape
    x, y = crop
    roi = np.s_[y:y + CROP, x:x + CROP]
    core = (box_mask((h, w), box_a, 0.18, 0.12) | box_mask((h, w), box_b, 0.18, 0.12))[roi]
    if core.sum() < 400:
        core = (box_mask((h, w), box_a, 0.08, 0.08) | box_mask((h, w), box_b, 0.08, 0.08))[roi]
    size = (FLOW_SIZE, FLOW_SIZE)
    ga = cv2.resize(gray_a[roi], size, interpolation=cv2.INTER_AREA)
    gb = cv2.resize(gray_b[roi], size, interpolation=cv2.INTER_AREA)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = dis.calc(ga, gb, None) * (CROP / FLOW_SIZE)
    core_small = core[::CROP // FLOW_SIZE, ::CROP // FLOW_SIZE]
    solid = cv2.morphologyEx((cv2.absdiff(med_a[roi], med_b[roi]) >= SOLID_LEVEL).astype(np.uint8),
                             cv2.MORPH_OPEN, SOLID_KERNEL)
    if not core_small.any():
        return {"core_flow_p50": 0.0, "flow_nr_p75": 0.0, "core_solid": 0.0}
    fx, fy = flow[..., 0][core_small], flow[..., 1][core_small]
    residual = np.hypot(fx - np.median(fx), fy - np.median(fy))
    return {"core_flow_p50": float(np.median(np.hypot(fx, fy))),
            "flow_nr_p75": float(np.percentile(residual, 75)),
            "core_solid": float(solid[core].mean())}


def letterbox_bar(gray_crop):
    """Return the side name if the crop has a uniform black bar at an edge followed by brighter content."""
    views = {"top": gray_crop, "bottom": gray_crop[::-1], "left": gray_crop.T, "right": gray_crop.T[::-1]}
    for side, view in views.items():
        lines = view.astype(np.float32)
        means, stds = lines.mean(axis=1), lines.std(axis=1)
        dark = (means < BAR_DARK_MEAN) & (stds < BAR_DARK_STD)
        band = int(np.argmin(dark)) if not dark.all() else len(dark)
        if BAR_MIN_PX <= band <= len(dark) - BAR_PROBE_PX:
            if lines[band:band + BAR_PROBE_PX].mean() >= BAR_NEXT_MEAN:
                return side
    return None


def ratio(p, q, floor=0.5):
    return max(p, q) / max(min(p, q), floor)


def segmentation_gate(frames, med, boxes, crop, motions, segmenter):
    """Separate foreground from background motion with an anime matting model on the crop."""
    x, y = crop
    roi = np.s_[y:y + CROP, x:x + CROP]
    h, w = med[0].shape
    alphas = [np.asarray(segmenter.predict_alpha(np.ascontiguousarray(f[roi])), dtype=np.float32) for f in frames]
    fg_all = [alpha >= 0.5 for alpha in alphas]
    in_box = [box_mask((h, w), box)[roi] for box in boxes]
    fg = [f & m for f, m in zip(fg_all, in_box)]
    fg_frac_in_box = [float(f.sum()) / max(int(m.sum()), 1) for f, m in zip(fg, in_box)]
    fg_crop_frac = [float(f.mean()) for f in fg_all]
    out = {"fg_frac_in_box_min": min(fg_frac_in_box), "fg_frac_in_box_max": max(fg_frac_in_box),
           "fg_crop_frac_min": min(fg_crop_frac)}
    valid = (all(0.10 <= f <= 0.92 for f in fg_frac_in_box)
             and min(fg_frac_in_box) / max(max(fg_frac_in_box), 1e-6) >= 0.45)
    if not valid:
        return {**out, "seg_status": "fallback_box"}, None
    out["seg_status"] = "isnet_valid"
    # Erode the matte so a halo of moving background around a still actor does not count as actor motion.
    fg_core = []
    for f in fg:
        eroded = cv2.erode(f.astype(np.uint8), CORE_ERODE_KERNEL).astype(bool)
        fg_core.append(eroded if eroded.sum() >= 200 else f)
    if min(fg_crop_frac) < 0.08:
        return out, "small_fg_character"
    eff = {}
    for i, pair in enumerate(("ab", "bc")):
        union = fg[i] | fg[i + 1]
        core = fg_core[i] | fg_core[i + 1]
        stats = [diff_stats(med[i], med[i + 1], t, roi, core)
                 for name, t in motions[pair]["_transforms"].items() if name == "raw" or t is not None]
        fg_raw_mae, fg_raw_blob = stats[0]
        fg_deform_mae, fg_deform_blob = min(s[0] for s in stats), min(s[1] for s in stats)
        background = ~union
        bg_raw = float(cv2.absdiff(med[i][roi], med[i + 1][roi])[background].mean()) if background.any() else 0.0
        out.update({f"fg_raw_mae_{pair}": fg_raw_mae, f"fg_raw_blob_{pair}": fg_raw_blob,
                    f"fg_deform_mae_{pair}": fg_deform_mae, f"fg_deform_blob_{pair}": fg_deform_blob,
                    f"seg_bg_raw_mae_{pair}": bg_raw})
        if (fg_raw_mae < MIN_MAE or fg_raw_blob < MIN_BLOB
                or fg_deform_mae < MIN_MAE or fg_deform_blob < MIN_BLOB):
            return out, f"fg_hold_{pair}"
        if background.mean() >= 0.15 and fg_deform_mae < 6.0 and bg_raw > 2.0 * max(fg_deform_mae, 0.5):
            return out, f"bg_dominated_{pair}"
        eff[pair] = fg_deform_mae
    out["fg_asym_mae"] = ratio(eff["ab"], eff["bc"])
    if out["fg_asym_mae"] > MAX_ASYM_MAE:
        return out, "fg_motion_asymmetry"
    return out, None


def _resolve(value):
    return value() if callable(value) else value


def assess(frames, detections, segmenter=None, precomputed=None):
    """v4 gates on one triplet.

    ``precomputed`` (optional, from a per-clip cache) may hold ``hsv`` = (d_ab, d_bc, d_ac) and ``gray`` /
    ``med`` = list of 3 arrays or a zero-arg callable returning it; they must equal what this function would
    compute itself. ``gray`` / ``med`` are only resolved once a character track exists.
    """
    precomputed = precomputed or {}
    h, w = frames[0].shape[:2]
    if w < CROP or h < CROP:
        return {"reason": "frame_too_small"}
    if precomputed.get("hsv") is not None:
        d_ab, d_bc, d_ac = (float(d) for d in precomputed["hsv"])
    else:
        d_ab, d_bc, d_ac = histogram_distances(frames)
    result = {"hsv_ab": d_ab, "hsv_bc": d_bc, "hsv_ac": d_ac}
    if (min(d_ab, d_bc) > 0.25 and d_ac < 0.55 * min(d_ab, d_bc)) or max(d_ab, d_bc) > 0.65:
        return {**result, "reason": "scene_jump"}

    tracks = candidate_tracks(detections)
    if not tracks:
        return {**result, "reason": "no_character", "tracks_considered": 0}
    gray = _resolve(precomputed.get("gray"))
    if gray is None:
        gray = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in frames]
    med = _resolve(precomputed.get("med"))
    if med is None:
        med = [cv2.medianBlur(g, 5) for g in gray]
    # Rank actors by how much they actually move, not by detector confidence (static poses score higher).
    ranked = sorted(tracks, key=lambda t: -track_activity(med, t[0]))[:MAX_TRACKS]
    best, best_score, first = None, -1.0, None
    for boxes, bridge in ranked:
        r = assess_track(frames, gray, med, detections, list(boxes), bridge, segmenter, dict(result))
        r["track_activity"] = track_activity(med, boxes)
        first = first or r
        if r["reason"] == "accepted":
            score = min(r["deform_mae_ab"], r["deform_mae_bc"])
            if score > best_score:
                best, best_score = r, score
    chosen = best or first
    chosen["tracks_considered"] = len(ranked)
    return chosen


def assess_track(frames, gray, med, detections, boxes, bridge, segmenter, result):
    h, w = frames[0].shape[:2]
    result["box_bridge"] = bridge
    # Framing: centre small actors; anchor tall actors at the head / upper body.
    ux0, uy0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    ux1, uy1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    mid_x, mid_y = (ux0 + ux1) / 2, (uy0 + uy1) / 2
    x = int(np.clip(round(mid_x - CROP / 2), 0, w - CROP))
    if uy1 - uy0 <= CROP:
        y = int(np.clip(round(mid_y - CROP / 2), 0, h - CROP))
    else:
        y = int(np.clip(round(uy0 - 0.04 * CROP), 0, h - CROP))
    crop = (x, y)
    coverages, sides, containments, aspects = [], [], [], []
    for box in boxes:
        x0, y0, x1, y1 = box[:4]
        iw = max(0, min(x1, x + CROP) - max(x0, x))
        ih = max(0, min(y1, y + CROP) - max(y0, y))
        coverages.append(iw * ih / CROP ** 2)
        sides.append(min(iw, ih))
        containments.append(iw * ih / max(area(box), 1))
        aspects.append(max(iw, ih) / max(min(iw, ih), 1))
    result.update(crop=crop, min_box_coverage=min(coverages), min_box_side=min(sides),
                  min_box_containment=min(containments), max_visible_aspect=max(aspects))
    if min(coverages) < MIN_BOX_COVERAGE or min(sides) < MIN_BOX_SIDE:
        return {**result, "reason": "small_or_clipped_character"}
    if min(containments) < MIN_CONTAINMENT:
        return {**result, "reason": "too_cropped_closeup"}
    if any(b[1] <= 4 and b[3] >= h - 4 and area(b) > 0.50 * w * h for b in boxes):
        return {**result, "reason": "extreme_closeup_clipped"}
    if any(b[1] <= 4 and (b[3] - b[1]) > 0.70 * h for b in boxes):
        return {**result, "reason": "headless_closeup"}
    if max(aspects) > 3.5:
        return {**result, "reason": "sliver_character"}
    if max(area(box) for box in boxes) > 4 * min(area(box) for box in boxes):
        return {**result, "reason": "box_size_jump"}
    if max(np.linalg.norm(center(boxes[i]) - center(boxes[i + 1])) for i in (0, 1)) > CROP * 0.65:
        return {**result, "reason": "box_position_jump"}

    roi = np.s_[y:y + CROP, x:x + CROP]
    edges = [float((cv2.Canny(g[roi], 60, 150) > 0).mean()) for g in gray]
    result.update(edge_density_mean=float(np.mean(edges)), edge_density_max=max(edges))
    if np.mean(edges) < 0.0030 and max(edges) < 0.0050:
        return {**result, "reason": "blur_or_abstract"}
    for i, g in enumerate(gray):
        side = letterbox_bar(g[roi])
        if side:
            return {**result, "letterbox_side": f"{'ABC'[i]}_{side}", "reason": "letterbox_bar"}

    # Gates run pair by pair (ab, then bc) so a failing ab never pays for the bc measurements; the reject
    # order and reasons are the same as evaluating both pairs first.
    motions, eff = {}, {}
    for i, pair in enumerate(("ab", "bc")):
        m = character_motion(gray[i], gray[i + 1], med[i], med[i + 1], boxes[i], boxes[i + 1],
                             detections[i], detections[i + 1], crop)
        motions[pair] = m
        result.update({f"{k}_{pair}": v for k, v in m.items() if not k.startswith("_")})
        if m["raw_mae"] < MIN_MAE or m["raw_blob"] < MIN_BLOB:
            return {**result, "reason": f"hold_{pair}"}
        if m["deform_mae"] < MIN_MAE or m["deform_blob"] < MIN_BLOB:
            return {**result, "reason": f"rigid_pan_{pair}"}
        if m["char_rigid_inlier"] > MAX_RIGID_INLIER:
            return {**result, "reason": f"rigid_inlier_{pair}"}
        # Camera / background change dominates a modest actor change (works without the matting model).
        if (m["bg_mask_frac"] >= BG_BOX_FRAC and m["deform_mae"] < BG_BOX_MAX_DEFORM
                and m["bg_raw_mae"] > BG_BOX_RATIO * max(m["deform_mae"], 0.5)):
            return {**result, "reason": f"bg_dominated_box_{pair}"}
        eff[pair] = (m["deform_mae"], m["deform_blob"])
    for i, pair in enumerate(("ab", "bc")):
        fl = flow_gate(gray[i], gray[i + 1], med[i], med[i + 1], boxes[i], boxes[i + 1], crop)
        result.update({f"{k}_{pair}": v for k, v in fl.items()})
        if result[f"flow_nr_p75_{pair}"] < MIN_FLOW_NONRIGID_P75:
            return {**result, "reason": f"flow_rigid_{pair}"}
        if result[f"core_flow_p50_{pair}"] < MIN_CORE_FLOW_P50:
            return {**result, "reason": f"flow_static_{pair}"}
        if result[f"core_solid_{pair}"] < MIN_CORE_SOLID:
            return {**result, "reason": f"thin_or_static_core_{pair}"}
    result["flow_asym_p50"] = ratio(result["core_flow_p50_ab"], result["core_flow_p50_bc"], floor=1.0)
    result["flow_asym_solid"] = ratio(result["core_solid_ab"], result["core_solid_bc"], floor=0.01)
    if result["flow_asym_p50"] > MAX_FLOW_ASYM or result["flow_asym_solid"] > MAX_FLOW_ASYM:
        return {**result, "reason": "flow_asymmetry"}
    result["motion_asym"] = ratio(eff["ab"][0], eff["bc"][0])
    result["motion_asym_blob"] = ratio(eff["ab"][1], eff["bc"][1], floor=0.01)
    if result["motion_asym"] > MAX_ASYM_MAE or result["motion_asym_blob"] > MAX_ASYM_BLOB:
        return {**result, "reason": "motion_asymmetry"}

    if segmenter is None:
        result["seg_status"] = "disabled"
    else:
        seg, reject = segmentation_gate(frames, med, boxes, crop, motions, segmenter)
        result.update(seg)
        if reject:
            return {**result, "reason": reject}
    return {**result, "reason": "accepted"}


def read_train_manifest():
    with (ROOT / "04_TRIPLETS/v2/train_triplets_v2.csv").open(encoding="utf-8-sig", newline="") as file:
        return [r for r in csv.DictReader(file)
                if r["split"] == "train" and r["color_policy_v2"].startswith("sdr_bt709_")]


def load_decoder():
    spec = importlib.util.spec_from_file_location("pilot_08e_decoder", ROOT / "scripts/08e_run_dospem_nobg_ft_pilot.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_segmenter(device):
    return roi_module().AnimeCharacterSegmenter(prefer_cuda=(device != "cpu"),
                                                require_cuda=(device == "cuda"))


def process(row, decoder, range_by_clip, detector, segmenter=None):
    clip = (ROOT / row["video_path"]).resolve()
    approved = (ROOT / "02_CLIPS_APPROVED/clips").resolve()
    if not clip.is_relative_to(approved) or not clip.is_file():
        raise ValueError(f"Invalid approved clip: {clip}")
    idx = [int(row[f"idx_{name}"]) for name in "ABC"]
    decoded = decoder(clip, idx, color_range_tag=range_by_clip.get(row["clip_id"], "tv"))
    frames = [decoded[i] for i in idx]
    if any(frame.shape != (1080, 1920, 3) for frame in frames):
        raise ValueError(f"Expected native 1080p frames from {clip}")
    result = assess(frames, [detector(frame) for frame in frames], segmenter)
    return frames, result


def display_crops(frames, result):
    if "crop" not in result:
        return frames
    x, y = result["crop"]
    return [frame[y:y + CROP, x:x + CROP] for frame in frames]


def write_sheet(path, cards):
    cell_w, cell_h = 160, 112
    width = cell_w * 6 + 20
    height = ((len(cards) + 1) // 2) * (cell_h + 30) + 8
    sheet = Image.new("RGB", (width, height), (22, 25, 31))
    draw = ImageDraw.Draw(sheet)
    for i, (caption, tiles) in enumerate(cards):
        x = 5 + (i % 2) * (cell_w * 3 + 10)
        y = 5 + (i // 2) * (cell_h + 30)
        draw.text((x, y), caption, fill="white")
        for j, tile in enumerate(tiles):
            tile_x = x + cell_w * j
            draw.text((tile_x, y + 13), "ABC"[j], fill="white")
            tile.thumbnail((cell_w - 3, cell_h), Image.Resampling.LANCZOS)
            sheet.paste(tile, (tile_x, y + 26))
    sheet.save(path)


def card(caption, frames, result):
    return caption, [Image.fromarray(frame) for frame in display_crops(frames, result)]


REPORT_NAME = "filter_20_report.csv"
OUTPUT_MARKERS = (REPORT_NAME, "00_STRESS_20.png")


def prepare_output(output, overwrite=False):
    output = Path(output)
    if output.exists():
        if not output.is_dir():
            raise FileExistsError(f"Output bukan direktori: {output}")
        if any(output.iterdir()):
            if not overwrite:
                raise FileExistsError(f"Output sudah berisi berkas: {output}. Gunakan --overwrite.")
            if not any((output / name).is_file() for name in OUTPUT_MARKERS):
                raise FileExistsError(f"Menolak menimpa {output}: bukan keluaran pilot ini "
                                      f"(tidak ada {' / '.join(OUTPUT_MARKERS)}).")
            shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    return output


def run(output, model_path, seed, max_per_series, device="auto", overwrite=False, segmenter=None, use_seg=True):
    decoder = load_decoder()
    rows = read_train_manifest()
    ranges = decoder._load_census_color_ranges(ROOT)
    stress = {f"CLIP_{key}": label for label, keys in (("GOOD", GOOD), ("BAD", BAD)) for key in keys}
    by_id = {r["triplet_id"]: r for r in rows}
    if set(stress).difference(by_id):
        raise ValueError(f"Missing stress cases: {sorted(set(stress).difference(by_id))}")
    detector = PersonDetector(model_path, device)
    if segmenter is None and use_seg:
        segmenter = load_segmenter(device)
    cv2.setNumThreads(2)
    output = prepare_output(output, overwrite)
    notes, stress_cards, accepted_cards = [], [], []

    def examine(row, kind, expected=""):
        frames, result = process(row, decoder._decode_selected_frames_bt709, ranges, detector, segmenter)
        tid = row["triplet_id"]
        print(f"{kind} {tid}: {result['reason']}", flush=True)
        note = {"set": kind, "triplet_id": tid, "clip_id": row["clip_id"],
                "anime": row["Series_Group_ID"], "expected": expected,
                **{f"idx_{k}": row[f"idx_{k}"] for k in "ABC"}, **result}
        notes.append(note)
        return frames, result, note

    for tid, expected in stress.items():
        frames, result, note = examine(by_id[tid], "stress", expected)
        note["match"] = (result["reason"] == "accepted") == (expected == "GOOD")
        stress_cards.append(card(f"{tid} {expected}: {result['reason']}", frames, result))
    write_sheet(output / "00_STRESS_20.png", stress_cards)

    stress_clips = {by_id[tid]["clip_id"] for tid in stress}
    groups = defaultdict(list)
    rng = random.Random(seed)
    rng.shuffle(rows)
    distinct_clips = set(stress_clips)
    for row in rows:
        clip_id = row["clip_id"]
        if clip_id not in distinct_clips:
            groups[row["Series_Group_ID"]].append(row)
            distinct_clips.add(clip_id)

    accepted_totals = {}
    for anime, candidates in sorted(groups.items()):
        accepted_totals[anime] = 0
        scanned = 0
        print(f"[{anime}] mulai: {min(len(candidates), max_per_series)} kandidat klip", flush=True)
        for row in candidates[:max_per_series]:
            scanned += 1
            frames, result, note = examine(row, "random")
            if result["reason"] != "accepted":
                continue
            dest = output / anime / row["clip_id"]
            dest.mkdir(parents=True, exist_ok=True)
            tid = row["triplet_id"]
            for name, crop in zip("ABC", display_crops(frames, result)):
                Image.fromarray(crop).save(dest / f"{tid}_{name}.webp", lossless=True)
            note["folder"] = str(dest.relative_to(output))
            accepted_cards.append(card(f"{anime} {tid}", frames, result))
            accepted_totals[anime] += 1
            if accepted_totals[anime] == 2:
                break
        print(f"[{anime}] selesai: lolos {accepted_totals[anime]}/2 dari {scanned} kandidat diperiksa", flush=True)

    if accepted_cards:
        write_sheet(output / "00_ACCEPTED_20.png", accepted_cards)
    columns = list(dict.fromkeys(key for note in notes for key in note))
    with (output / REPORT_NAME).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(notes)
    matched = sum(note.get("match", False) for note in notes)
    print(f"Stress labels matched: {matched}/{len(stress)}. Random accepted: {accepted_totals}", flush=True)
    return 0 if len(accepted_cards) == 20 and len(accepted_totals) == 10 else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "08_VISUAL_COMPARISON/TEST_FILTER_20_SAMPEL")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--max-per-series", type=int, default=120)
    parser.add_argument("--device", choices=DEVICES, default="auto")
    parser.add_argument("--overwrite", action="store_true",
                        help="Hapus keluaran pilot lama (wajib berisi filter_20_report.csv atau 00_STRESS_20.png) sebelum menulis ulang.")
    parser.add_argument("--no-seg", action="store_true",
                        help="Matikan gerbang segmentasi karakter (isnetis.onnx); default aktif.")
    args = parser.parse_args()
    if args.max_per_series < 2:
        parser.error("--max-per-series must be at least 2")
    return run(args.output, args.model_path, args.seed, args.max_per_series, args.device, args.overwrite,
               use_seg=not args.no_seg)


if __name__ == "__main__":
    raise SystemExit(main())
