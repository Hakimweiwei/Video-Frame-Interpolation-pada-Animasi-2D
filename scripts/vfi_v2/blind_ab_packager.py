"""
Stage 07 v2 — generator video blind A/B untuk gerbang C3 (deterministik, kunci tersegel).

Pembanding: `candidate` (model fine-tuned) vs `baseline` (RIFE Pretrained terbaik,
argmin HM-LPIPS dari {Pre s1.0, Pre s0.5}; lihat `select_best_pretrained_baseline`).
Frame berulang (held) TIDAK pernah menjadi lawan.

Dua skenario:
  * "native_24_to_48"   : unit = {"unit_id", "candidate": u8[T,H,W,3], "baseline": u8[T,H,W,3]}.
                          Keduanya urutan 48 fps hasil interpolasi 2x dari sumber 24 fps.
  * "held_frame_infill" : unit = {"unit_id", "source": u8[T,H,W,3] (24 fps, ada slot held
                          on-2s/on-3s), "candidate_fill": u8[S,H,W,3], "baseline_fill": u8[S,H,W,3],
                          opsional "unique_index"}. Slot held di antara dua frame unik diisi
                          hasil interpolasi masing-masing metode (urutan sesuai `held_slot_plan`).
                          Frame unik dan slot held di ujung (tanpa frame unik berikutnya) identik
                          di kedua opsi.

Urutan Option_1 / Option_2 ditentukan SHA-256(seed|unit_id): deterministik, tidak bergantung
urutan unit. Kunci disimpan di `key_path` yang WAJIB berada di luar `rater_dir`, disegel
dengan berkas `.sha256`. `unblind_ratings` membuka penilaian dan menghitung ringkasan.

Encoding:
  * crf=10 (default): libx264, yuv420p — lossy, untuk pemutar umum.
  * crf=0           : libx264rgb, rgb24 — lossless RGB (bit-exact terhadap frame masukan).
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

KEY_VERSION = 2
OPTION_LABELS = ("Option_1", "Option_2")
RATING_CHOICES = ("Option_1", "Option_2", "Tie")
METHODS = ("candidate", "baseline")
SCENARIOS = ("native_24_to_48", "held_frame_infill")
DEFAULT_FPS = {"native_24_to_48": 48, "held_frame_infill": 24}
PRETRAINED_BASELINES = ("pre_s10", "pre_s05")


# ----------------------------------------------------------------------------- baseline

def select_best_pretrained_baseline(hm_lpips: Mapping[str, float]) -> str:
    """argmin HM-LPIPS di antara {pre_s10, pre_s05}. Seri -> pre_s10 (urutan tetap)."""
    missing = [k for k in PRETRAINED_BASELINES if k not in hm_lpips]
    if missing:
        raise ValueError(f"HM-LPIPS hilang untuk {missing}")
    vals = {k: float(hm_lpips[k]) for k in PRETRAINED_BASELINES}
    if any(not np.isfinite(v) for v in vals.values()):
        raise ValueError(f"HM-LPIPS tidak finite: {vals}")
    return min(PRETRAINED_BASELINES, key=lambda k: (vals[k], PRETRAINED_BASELINES.index(k)))


# ----------------------------------------------------------------------------- held slots

def held_frame_infill(frames_24: np.ndarray) -> np.ndarray:
    """[T,H,W,3] -> [2T,H,W,3] dengan mengulang setiap frame (utilitas; bukan lawan C3)."""
    if frames_24.ndim != 4:
        raise ValueError("harus [T,H,W,3]")
    return np.repeat(frames_24, 2, axis=0)


def unique_frame_indices(frames: np.ndarray, mse_threshold: float = 0.0) -> np.ndarray:
    """
    Indeks frame unik. Frame i dianggap held bila MSE(i, frame unik terakhir) <= mse_threshold
    (skala u8). Frame 0 selalu unik.
    """
    if frames.ndim != 4 or frames.shape[0] == 0:
        raise ValueError("harus [T,H,W,3], T>=1")
    keep = [0]
    last = frames[0].astype(np.float64)
    for i in range(1, frames.shape[0]):
        cur = frames[i].astype(np.float64)
        if float(np.mean((cur - last) ** 2)) > mse_threshold:
            keep.append(i)
            last = cur
    return np.asarray(keep, dtype=np.int64)


def held_slot_plan(n_frames: int, unique_index: Sequence[int]) -> List[dict]:
    """
    Rencana pengisian: untuk setiap slot s di antara dua frame unik berurutan a < s < c,
    {"slot": s, "idx_a": a, "idx_c": c, "t": (s-a)/(c-a)}. Slot sebelum frame unik pertama
    atau sesudah frame unik terakhir tidak bisa diinterpolasi dan tidak masuk rencana.
    """
    u = np.asarray(unique_index, dtype=np.int64)
    if u.ndim != 1 or u.size == 0:
        raise ValueError("unique_index kosong")
    if np.any(np.diff(u) <= 0) or u[0] < 0 or u[-1] >= n_frames:
        raise ValueError("unique_index harus naik tegas dan dalam [0, n_frames)")
    plan = []
    for a, c in zip(u[:-1], u[1:]):
        for s in range(int(a) + 1, int(c)):
            plan.append({"slot": s, "idx_a": int(a), "idx_c": int(c), "t": (s - a) / float(c - a)})
    return plan


def make_held_fills(source: np.ndarray, plan: Sequence[dict],
                    interp_fn: Callable[[np.ndarray, np.ndarray, float], np.ndarray]) -> np.ndarray:
    """Panggil interp_fn(frame_a, frame_c, t) -> u8[H,W,3] untuk setiap slot; hasil [S,H,W,3]."""
    out = [np.asarray(interp_fn(source[p["idx_a"]], source[p["idx_c"]], p["t"])) for p in plan]
    if not out:
        return np.zeros((0,) + source.shape[1:], dtype=np.uint8)
    return np.stack(out, axis=0)


def fill_held_slots(source: np.ndarray, plan: Sequence[dict], fills: np.ndarray) -> np.ndarray:
    """Salinan `source` dengan slot di `plan` diganti `fills` (urutan sama dengan plan)."""
    fills = np.asarray(fills)
    if fills.shape != (len(plan),) + source.shape[1:]:
        raise ValueError(f"fills {fills.shape} != {(len(plan),) + source.shape[1:]}")
    if fills.dtype != source.dtype:
        raise ValueError(f"dtype fills {fills.dtype} != source {source.dtype}")
    out = source.copy()
    for p, f in zip(plan, fills):
        out[p["slot"]] = f
    return out


# ----------------------------------------------------------------------------- encoding

def candidate_is_option_2(unit_id: str, seed: int) -> bool:
    """Deterministik per unit: True => `candidate` ditempatkan di Option_2."""
    digest = hashlib.sha256(f"{seed}|{unit_id}".encode("utf-8")).digest()
    return bool(digest[0] & 1)


model_is_option_2 = candidate_is_option_2  # alias kompatibilitas (wave#272)


def _encode_mp4(frames_u8: np.ndarray, out_path: Path, fps: int, crf: int, ffmpeg: str) -> None:
    t, h, w, _ = frames_u8.shape
    if crf == 0:
        codec = ["-c:v", "libx264rgb", "-crf", "0", "-pix_fmt", "rgb24"]
    else:
        codec = ["-c:v", "libx264", "-preset", "slow", "-crf", str(int(crf)), "-pix_fmt", "yuv420p"]
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        *codec, "-movflags", "+faststart", str(out_path),
    ]
    proc = subprocess.run(cmd, input=np.ascontiguousarray(frames_u8).tobytes(), capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg gagal untuk {out_path.name}: {proc.stderr.decode(errors='replace')[-500:]}")


def _probe_frame_count(path: Path, ffprobe: str) -> int:
    out = subprocess.run(
        [ffprobe, "-v", "error", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return int(out)


def _check_u8_video(uid: str, name: str, v: np.ndarray) -> None:
    if v.dtype != np.uint8 or v.ndim != 4 or v.shape[-1] != 3 or v.shape[0] == 0:
        raise ValueError(f"{uid}/{name}: harus uint8 [T,H,W,3], T>=1")


def _unit_sequences(u: Mapping[str, object], uid: str, scenario: str, mse_threshold: float):
    """Kembalikan ({"candidate": seq, "baseline": seq}, meta) untuk satu unit."""
    if scenario == "native_24_to_48":
        for bad in ("model", "held"):
            if bad in u:
                raise ValueError(f"{uid}: kunci {bad!r} tidak lagi didukung; pakai candidate/baseline")
        seqs = {"candidate": np.asarray(u["candidate"]), "baseline": np.asarray(u["baseline"])}
        for k, v in seqs.items():
            _check_u8_video(uid, k, v)
        meta = {"filled_slots": None, "unfillable_held_slots": None}
    else:
        source = np.asarray(u["source"])
        _check_u8_video(uid, "source", source)
        if "unique_index" in u and u["unique_index"] is not None:
            uniq = np.asarray(u["unique_index"], dtype=np.int64)
        else:
            uniq = unique_frame_indices(source, mse_threshold)
        plan = held_slot_plan(source.shape[0], uniq)
        if not plan:
            raise ValueError(f"{uid}: tidak ada slot held yang bisa diisi")
        seqs = {
            "candidate": fill_held_slots(source, plan, np.asarray(u["candidate_fill"])),
            "baseline": fill_held_slots(source, plan, np.asarray(u["baseline_fill"])),
        }
        n_unique_span = int(uniq[-1] - uniq[0] + 1)
        meta = {"filled_slots": [p["slot"] for p in plan],
                "unfillable_held_slots": int(source.shape[0] - n_unique_span)}
    if seqs["candidate"].shape != seqs["baseline"].shape:
        raise ValueError(f"{uid}: bentuk candidate {seqs['candidate'].shape} != baseline {seqs['baseline'].shape}")
    meta["identical_sequences"] = bool(np.array_equal(seqs["candidate"], seqs["baseline"]))
    return seqs, meta


def build_blind_ab_package(
    units: Iterable[Mapping[str, object]],
    rater_dir: Path,
    key_path: Path,
    seed: int,
    scenario: str = "native_24_to_48",
    fps_out: Optional[int] = None,
    crf: int = 10,
    baseline_name: str = "pretrained_best",
    candidate_name: str = "finetuned",
    mse_threshold: float = 0.0,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
) -> Dict[str, object]:
    """Lihat docstring modul untuk format unit per skenario."""
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario harus salah satu {SCENARIOS}")
    if not (0 <= int(crf) <= 51):
        raise ValueError("crf harus 0..51")
    fps = int(DEFAULT_FPS[scenario] if fps_out is None else fps_out)
    if fps <= 0:
        raise ValueError("fps_out harus > 0")
    rater_dir = Path(rater_dir)
    key_path = Path(key_path)
    if rater_dir.resolve() in key_path.resolve().parents or key_path.resolve().parent == rater_dir.resolve():
        raise ValueError("key_path harus berada di luar rater_dir (kunci tidak boleh ikut dibagikan)")

    videos = rater_dir / "videos"
    videos.mkdir(parents=True, exist_ok=True)

    key_units: Dict[str, dict] = {}
    sheet: List[dict] = []
    for u in sorted(units, key=lambda x: str(x["unit_id"])):
        uid = str(u["unit_id"])
        if uid in key_units:
            raise ValueError(f"unit_id duplikat: {uid}")
        seqs, meta = _unit_sequences(u, uid, scenario, mse_threshold)

        order = ("baseline", "candidate") if candidate_is_option_2(uid, seed) else ("candidate", "baseline")
        key_units[uid] = {"Option_1": order[0], "Option_2": order[1],
                          "frames": int(seqs["candidate"].shape[0]), **meta}

        names = {}
        for label, src in zip(OPTION_LABELS, order):
            name = f"{uid}_{label}.mp4"
            out = videos / name
            _encode_mp4(seqs[src], out, fps, int(crf), ffmpeg)
            got = _probe_frame_count(out, ffprobe)
            if got != seqs[src].shape[0]:
                raise RuntimeError(f"{name}: frame {got} != {seqs[src].shape[0]}")
            names[label] = f"videos/{name}"
        sheet.append({"unit_id": uid, "Option_1_video": names["Option_1"],
                      "Option_2_video": names["Option_2"], "rating": "", "notes": ""})

    sheet_path = rater_dir / "rating_sheet.csv"
    with sheet_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["unit_id", "Option_1_video", "Option_2_video", "rating", "notes"])
        w.writeheader()
        w.writerows(sheet)

    key_doc = {"key_version": KEY_VERSION, "seed": int(seed), "scenario": scenario, "fps_out": fps,
               "crf": int(crf), "candidate_name": str(candidate_name), "baseline_name": str(baseline_name),
               "rating_choices": list(RATING_CHOICES), "units": key_units}
    key_bytes = json.dumps(key_doc, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_bytes(key_bytes)
    digest = hashlib.sha256(key_bytes).hexdigest()
    key_path.with_name(key_path.name + ".sha256").write_text(digest + "\n", encoding="utf-8")

    n_identical = sum(1 for v in key_units.values() if v["identical_sequences"])
    return {"units": len(key_units), "scenario": scenario, "fps_out": fps, "crf": int(crf),
            "baseline_name": str(baseline_name), "identical_units": n_identical,
            "sheet": str(sheet_path), "key": str(key_path), "key_sha256": digest}


def unblind_ratings(sheet_csv: Path, key_path: Path) -> Dict[str, object]:
    """
    Membuka penilaian. Kembalian:
      {"per_unit": [{"unit_id", "rating", "winner": "candidate"|"baseline"|"tie"}],
       "n_rated", "wins_candidate", "wins_baseline", "ties", "net_preference_positive",
       "candidate_name", "baseline_name", "scenario"}
    Baris tanpa rating dilewati. Kunci yang diubah, versi lama, unit tak dikenal, atau unit
    ganda di lembar penilaian -> ValueError.
    """
    key_bytes = Path(key_path).read_bytes()
    expected = Path(str(key_path) + ".sha256").read_text(encoding="utf-8").strip()
    if hashlib.sha256(key_bytes).hexdigest() != expected:
        raise ValueError("kunci berubah sejak disegel (hash tidak cocok)")
    key = json.loads(key_bytes.decode("utf-8"))
    if key.get("key_version") != KEY_VERSION:
        raise ValueError(f"versi kunci {key.get('key_version')!r} != {KEY_VERSION} (format model/held lama)")

    per_unit: List[dict] = []
    seen = set()
    with Path(sheet_csv).open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            uid = row["unit_id"]
            if uid not in key["units"]:
                raise ValueError(f"unit tidak dikenal di kunci: {uid}")
            if uid in seen:
                raise ValueError(f"unit ganda di lembar penilaian: {uid}")
            seen.add(uid)
            r = (row.get("rating") or "").strip()
            if r == "":
                continue
            if r not in RATING_CHOICES:
                raise ValueError(f"{uid}: rating tidak valid {r!r}")
            winner = "tie" if r == "Tie" else key["units"][uid][r]
            if winner not in METHODS + ("tie",):
                raise ValueError(f"{uid}: isi kunci tidak valid {winner!r}")
            per_unit.append({"unit_id": uid, "rating": r, "winner": winner})

    wc = sum(1 for x in per_unit if x["winner"] == "candidate")
    wb = sum(1 for x in per_unit if x["winner"] == "baseline")
    ties = sum(1 for x in per_unit if x["winner"] == "tie")
    return {"per_unit": per_unit, "n_rated": len(per_unit), "wins_candidate": wc, "wins_baseline": wb,
            "ties": ties, "net_preference_positive": bool(wc > wb),
            "candidate_name": key["candidate_name"], "baseline_name": key["baseline_name"],
            "scenario": key["scenario"]}
