r"""
Offline unit tests for `scripts/08d_build_dospem_bg_vs_full_demo.py`.

100% offline:
  * Menggunakan frame sintetis (karakter kotak bergerak di atas latar bertekstur).
  * Menggunakan mock `AnimeCharacterSegmenter(predict_fn=...)`, mock `pair_fn`,
    mock `lpips_fn`, dan mock `encode_fn`.
  * Seluruh file sementara ditulis di `tempfile.TemporaryDirectory`.
  * TIDAK membaca klip nyata, TIDAK mengunduh ONNX/LPIPS, dan TIDAK menyentuh
    `08_VISUAL_COMPARISON/`.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.vfi_v2.character_bg_roi import AnimeCharacterSegmenter


def _load_08d_module():
    mod_path = ROOT / "scripts" / "08d_build_dospem_bg_vs_full_demo.py"
    spec = importlib.util.spec_from_file_location("script_08d_dospem_demo", str(mod_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["script_08d_dospem_demo"] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_clip(
    n_frames: int = 7,
    h: int = 96,
    w: int = 160,
    box_size: int = 26,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Buat klip sintetis: karakter merah terang bergerak kanan-bawah di atas latar bergaris."""
    yy, xx = np.mgrid[0:h, 0:w]
    frames: List[np.ndarray] = []
    alphas: List[np.ndarray] = []

    for t in range(n_frames):
        # Latar bertekstur gradien + garis halus yang sedikit bergeser (pan kamera ringan)
        bg = np.zeros((h, w, 3), dtype=np.uint8)
        bg[..., 0] = np.clip(30 + (xx + t * 2) % 80, 0, 255).astype(np.uint8)
        bg[..., 1] = np.clip(60 + (yy * 2) % 100, 0, 255).astype(np.uint8)
        bg[..., 2] = np.clip(110 + ((xx + yy) // 2) % 90, 0, 255).astype(np.uint8)

        # Karakter bergerak jelas antar-frame sehingga meninggalkan lubang disoklusi
        x0 = 12 + t * 14
        y0 = 18 + t * 4
        x1 = min(w - 2, x0 + box_size)
        y1 = min(h - 2, y0 + box_size)

        alpha = np.zeros((h, w), dtype=np.float32)
        alpha[y0:y1, x0:x1] = 1.0

        frame = bg.copy()
        frame[y0:y1, x0:x1] = np.array([235, 40, 35], dtype=np.uint8)
        frames.append(frame)
        alphas.append(alpha)

    return frames, alphas


def _mock_pair_blend(a_u8: np.ndarray, c_u8: np.ndarray) -> np.ndarray:
    """Mock VFI cepat: rata-rata linear A dan C (memicu ghosting realistis pada objek bergerak)."""
    return np.clip(np.rint(0.5 * a_u8.astype(np.float32) + 0.5 * c_u8.astype(np.float32)), 0, 255).astype(np.uint8)


def _mock_lpips(pred_u8: np.ndarray, gt_u8: np.ndarray) -> float:
    """Mock LPIPS deterministik berbasis MAE ternormalisasi [0, 1]."""
    return float(np.mean(np.abs(pred_u8.astype(np.float32) - gt_u8.astype(np.float32))) / 255.0)


def _color_based_alpha(rgb_u8: np.ndarray) -> np.ndarray:
    """Segmenter mock tanpa ONNX: mendeteksi karakter merah terang pada frame sintetis."""
    r = rgb_u8[..., 0].astype(np.float32)
    g = rgb_u8[..., 1].astype(np.float32)
    b = rgb_u8[..., 2].astype(np.float32)
    return ((r > 180.0) & (g < 90.0) & (b < 90.0)).astype(np.float32)


class TestDospemBgVsFullDemoOffline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load_08d_module()

    def test_01_import_has_no_side_effects_and_parse_args(self) -> None:
        # Pastikan direktori demo produksi tidak dibuat saat import/test
        default_dir = ROOT / "08_VISUAL_COMPARISON" / "DOSPEM_DEMO_KARAKTER_VS_BACKGROUND"
        self.assertEqual(self.mod.DEFAULT_OUT_DIR, default_dir)
        self.assertEqual(len(self.mod.DEMO_CLIPS), 3)
        clip_ids = [c["clip_id"] for c in self.mod.DEMO_CLIPS]
        self.assertEqual(clip_ids, ["CLIP_1993", "CLIP_0400", "CLIP_4613"])

        args = self.mod.parse_args(["--max-frames", "48", "--colab-r3-ckpt", "dummy_r3.pt"])
        self.assertEqual(args.max_frames, 48)
        self.assertEqual(args.models, ["rife_pretrained", "r3"])
        self.assertAlmostEqual(args.tau_route, 130.512, places=3)
        self.assertEqual(args.colab_r3_ckpt, Path("dummy_r3.pt"))

    def test_02_synthesize_pair_conditions_and_disocclusion_hole(self) -> None:
        frames, alphas = _make_synthetic_clip(n_frames=5)
        syn = self.mod.synthesize_pair_conditions(
            frame_a_u8=frames[0],
            frame_c_u8=frames[2],
            alpha_a=alphas[0],
            alpha_c=alphas[2],
            pair_fn=_mock_pair_blend,
            hole_thresh=0.25,
            inpaint_radius=5,
        )
        for cond in self.mod.CONDITIONS:
            arr = syn[cond]
            self.assertEqual(arr.shape, frames[0].shape)
            self.assertEqual(arr.dtype, np.uint8)

        naive_hole = syn["naive_hole_mask_u8"] > 0
        inpaint_hole = syn["inpaint_hole_mask_u8"] > 0
        self.assertTrue(naive_hole.any(), "Lubang disoklusi harus terdeteksi")
        self.assertGreaterEqual(int(inpaint_hole.sum()), int(naive_hole.sum()), "Mask inpaint harus terdilasi")
        self.assertFalse(
            np.array_equal(syn["two_stage_naive_hold_bg"], syn["two_stage_inpaint_bg"]),
            "Mode inpaint_bg harus berbeda dari naive_hold_bg",
        )

    def test_03_grid_2x2_and_proof_panel_shapes(self) -> None:
        frames, alphas = _make_synthetic_clip(n_frames=5)
        syn = self.mod.synthesize_pair_conditions(
            frames[0], frames[2], alphas[0], alphas[2], pair_fn=_mock_pair_blend
        )
        grid = self.mod.build_grid_2x2_frame(
            syn["full_frame"],
            syn["char_only_black"],
            syn["two_stage_naive_hold_bg"],
            syn["two_stage_inpaint_bg"],
            titles=("A", "B", "C", "D"),
            header_tag="TEST_CLIP | mock",
        )
        self.assertEqual(grid.shape, (1080, 1920, 3))
        self.assertEqual(grid.dtype, np.uint8)

        clip_meta = {"clip_key": "SYN_CLIP_01", "anime": "SYN", "clip_id": "CLIP_01", "label": "Synthetic 01"}
        rows, best = self.mod.evaluate_even_frame_gt(
            frames_u8=frames,
            alphas=alphas,
            pair_fn=_mock_pair_blend,
            lpips_fn=_mock_lpips,
            clip_meta=clip_meta,
            model_id="rife_pretrained",
            min_roi_px=16,
        )
        # n=5 -> 2 triplet (0,1,2) dan (2,3,4) x 4 kondisi = 8 baris
        self.assertEqual(len(rows), 8)
        for r in rows:
            self.assertTrue(math.isfinite(r["char_roi_psnr"]))
            self.assertTrue(math.isfinite(r["char_roi_mae"]))
            self.assertTrue(math.isfinite(r["char_roi_lpips"]))
            if r["condition"] == "char_only_black":
                self.assertTrue(math.isnan(r["whole_psnr"]))
                self.assertTrue(math.isnan(r["whole_mae"]))
                self.assertTrue(math.isnan(r["whole_lpips"]))
                self.assertTrue(math.isnan(r["motion_roi_psnr"]))
                self.assertTrue(math.isnan(r["motion_roi_mae"]))
            else:
                self.assertTrue(math.isfinite(r["whole_psnr"]))
                self.assertTrue(math.isfinite(r["whole_mae"]))
                self.assertTrue(math.isfinite(r["whole_lpips"]))
                self.assertTrue(math.isfinite(r["motion_roi_psnr"]))
                self.assertTrue(math.isfinite(r["motion_roi_mae"]))

        with tempfile.TemporaryDirectory() as td:
            out_png = Path(td) / "proof.png"
            saved = self.mod.save_gt_proof_panel(best, "Synthetic 01", "Mock RIFE", out_png)
            self.assertTrue(saved.is_file())
            with Image.open(saved) as im:
                self.assertEqual(im.size, (640 * 3, 360 * 2))
                self.assertEqual(im.mode, "RGB")

    def test_04_end_to_end_offline_orchestrator_in_tempdir(self) -> None:
        frames_1, _ = _make_synthetic_clip(n_frames=7, h=96, w=160)
        frames_2, _ = _make_synthetic_clip(n_frames=5, h=96, w=160)

        clip_entries = [
            ({"clip_key": "FIRE_FORCE_CLIP_1993", "anime": "FIRE_FORCE", "clip_id": "CLIP_1993", "label": "FF 1993"}, frames_1),
            ({"clip_key": "CHAINSAW_MAN_CLIP_0400", "anime": "CHAINSAW_MAN", "clip_id": "CLIP_0400", "label": "CSM 0400"}, frames_2),
        ]
        model_specs = [
            ("rife_pretrained", "Mock RIFE Pretrained", _mock_pair_blend),
            ("r3", "Mock R3 Adaptive", _mock_pair_blend),
        ]
        segmenter = AnimeCharacterSegmenter(predict_fn=_color_based_alpha)

        encoded_calls: List[Dict[str, Any]] = []
        concat_calls: List[Dict[str, Any]] = []

        def _mock_encode(frames: Sequence[np.ndarray], out_mp4: Path, fps: int, q_crf: int) -> None:
            out_mp4.parent.mkdir(parents=True, exist_ok=True)
            out_mp4.write_bytes(b"MOCK_MP4")
            encoded_calls.append(
                {
                    "name": out_mp4.name,
                    "path": out_mp4,
                    "n_frames": len(frames),
                    "shape": frames[0].shape,
                    "fps": fps,
                    "crf": q_crf,
                }
            )

        def _mock_concat(input_mp4s: Sequence[Path], out_mp4: Path, expected_frames: int) -> None:
            for inp in input_mp4s:
                self.assertTrue(Path(inp).is_file())
            out_mp4.parent.mkdir(parents=True, exist_ok=True)
            out_mp4.write_bytes(b"MOCK_CONCAT_MP4")
            concat_calls.append(
                {
                    "inputs": [Path(p) for p in input_mp4s],
                    "out": Path(out_mp4),
                    "expected_frames": expected_frames,
                }
            )

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "demo_out"
            manifest = self.mod.run_dospem_demo(
                clip_entries=clip_entries,
                model_specs=model_specs,
                segmenter=segmenter,
                out_dir=out_dir,
                lpips_fn=_mock_lpips,
                encode_fn=_mock_encode,
                concat_fn=_mock_concat,
                crf=10,
                min_roi_px=16,
            )

            # Master grid video dibangun via concat_fn (bukan menumpuk combined_grid_frames di RAM)
            self.assertEqual([c for c in encoded_calls if c["name"] == "09_GRID_2x2_PRESENTASI_DOSEN.mp4"], [])
            grid_enc_calls = [c for c in encoded_calls if c["name"] == "grid_2x2_48fps.mp4"]
            self.assertEqual(len(grid_enc_calls), 4)
            for gc_call in grid_enc_calls:
                self.assertEqual(gc_call["shape"], (1080, 1920, 3))
                self.assertEqual(gc_call["fps"], 48)
            self.assertEqual(len(concat_calls), 1)
            self.assertEqual(len(concat_calls[0]["inputs"]), 4)
            self.assertEqual(concat_calls[0]["expected_frames"], 44)
            self.assertTrue((out_dir / "09_GRID_2x2_PRESENTASI_DOSEN.mp4").is_file())

            # Summary CSV: 2 clips x 2 models x 4 conditions = 16 rows
            summary_csv = out_dir / "metrics_whole_vs_character_roi.csv"
            self.assertTrue(summary_csv.is_file())
            with summary_csv.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                self.assertEqual(reader.fieldnames, self.mod.SUMMARY_CSV_COLUMNS)
                s_rows = list(reader)
            self.assertEqual(len(s_rows), 16)
            self.assertIn("whole_lpips_mean", s_rows[0])
            self.assertIn("char_roi_lpips_mean", s_rows[0])
            self.assertIn("mask_adj_iou_median", s_rows[0])
            for sr in s_rows:
                self.assertTrue(math.isfinite(float(sr["char_roi_psnr_mean"])))
                self.assertTrue(math.isfinite(float(sr["char_roi_lpips_mean"])))
                if sr["condition"] == "char_only_black":
                    self.assertTrue(math.isnan(float(sr["whole_psnr_mean"])))
                    self.assertTrue(math.isnan(float(sr["whole_mae_mean"])))
                    self.assertTrue(math.isnan(float(sr["whole_lpips_mean"])))
                    self.assertTrue(math.isnan(float(sr["motion_roi_psnr_mean"])))
                    self.assertTrue(math.isnan(float(sr["motion_roi_mae_mean"])))
                else:
                    self.assertTrue(math.isfinite(float(sr["whole_psnr_mean"])))
                    self.assertTrue(math.isfinite(float(sr["whole_lpips_mean"])))
                    self.assertTrue(math.isfinite(float(sr["motion_roi_psnr_mean"])))

            # Proof panels: 2 clips x 2 models = 4 PNGs
            self.assertEqual(len(manifest["proof_panels"]), 4)
            for p_str in manifest["proof_panels"]:
                self.assertTrue(Path(p_str).is_file())

            # Advisor Markdown summary
            md_path = out_dir / "RINGKASAN_DEMO_UNTUK_DOSEN.md"
            self.assertTrue(md_path.is_file())
            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("09_GRID_2x2_PRESENTASI_DOSEN.mp4", md_text)
            self.assertIn("FIRE_FORCE_CLIP_1993", md_text)
            self.assertIn("Mask Temporal Flicker", md_text)
            self.assertIn("AnimeInterp (CVPR 2021 §4.2)", md_text)
            self.assertIn("max_c max(|A - GT|, |C - GT|) > 12", md_text)
            self.assertIn("N/A (tanpa BG)", md_text)
            self.assertIn("Validation SDR BT.709", md_text)
            self.assertIn("Stage C2", md_text)
            self.assertIn("seed 1337", md_text)
            self.assertIn("--colab-r3-ckpt", md_text)
            self.assertIn("50 epoch", md_text)
            char_only_lines = [ln for ln in md_text.splitlines() if "| char_only_black |" in ln]
            self.assertEqual(len(char_only_lines), 4)
            for ln in char_only_lines:
                self.assertEqual(ln.count("N/A (tanpa BG)"), 3)

            # Manifest JSON valid
            man_json = json.loads((out_dir / "demo_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(man_json["n_summary_rows"], 16)
            self.assertEqual(man_json["n_master_grid_frames"], 44)

    def test_05_resolve_clip_source_census_schema_and_real_models_plus_encode(self) -> None:
        """
        Uji integrasi nyata tanpa mock palsu (tetap tanpa ONNX & tanpa klip nyata):
          1. `_resolve_clip_source` memakai kolom `franchise` dan `path` (sesuai census CSV).
          2. `build_vfi_pair_fn('rife_pretrained', ...)` dan `build_vfi_pair_fn('r3', ...)`
             berjalan nyata pada pasangan frame sintetis 128x128.
          3. `default_encode_mp4` (`_encode_mp4` + `_probe_frame_count` nyata) pada
             3 frame sintetis 128x128 di dalam `TemporaryDirectory`.
        """
        import gc
        import torch

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # 1. Verifikasi schema census CSV (`franchise`, `path`, `clip_id`, `color_range`)
            census_dir = td_path / "09_FIGURES" / "eda_v2_calib"
            census_dir.mkdir(parents=True, exist_ok=True)
            fake_clip = td_path / "02_CLIPS_APPROVED" / "clips" / "FIRE_FORCE" / "CLIP_1993.mp4"
            fake_clip.parent.mkdir(parents=True, exist_ok=True)
            fake_clip.write_bytes(b"DUMMY")
            census_csv = census_dir / "corpus_color_hdr_census.csv"
            with census_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["clip_id", "path", "franchise", "color_range"])
                w.writeheader()
                w.writerow(
                    {
                        "clip_id": "CLIP_1993",
                        "path": "02_CLIPS_APPROVED/clips/FIRE_FORCE/CLIP_1993.mp4",
                        "franchise": "FIRE_FORCE",
                        "color_range": "pc",
                    }
                )
            resolved_p, resolved_range = self.mod._resolve_clip_source(
                {"anime": "FIRE_FORCE", "clip_id": "CLIP_1993"},
                data_root=td_path,
            )
            self.assertEqual(resolved_p.resolve(), fake_clip.resolve())
            self.assertEqual(resolved_range, "pc")

            # 2. Uji nyata `build_vfi_pair_fn("rife_pretrained")` dan `build_vfi_pair_fn("r3")` pada 128x128 sintetis
            frames_128, _ = _make_synthetic_clip(n_frames=3, h=128, w=128, box_size=28)
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            pre_fn, pre_disp, pre_objs = self.mod.build_vfi_pair_fn("rife_pretrained", device=dev, data_root=ROOT)
            try:
                self.assertIn("RIFE", pre_disp)
                pred_pre = pre_fn(frames_128[0], frames_128[2])
                self.assertEqual(pred_pre.shape, (128, 128, 3))
                self.assertEqual(pred_pre.dtype, np.uint8)
                self.assertGreater(int(pred_pre.max()), int(pred_pre.min()))
            finally:
                for o in pre_objs:
                    del o
                pre_objs.clear()

            r3_fn, r3_disp, r3_objs = self.mod.build_vfi_pair_fn("r3", device=dev, data_root=ROOT)
            try:
                self.assertIn("R3", r3_disp)
                pred_r3 = r3_fn(frames_128[0], frames_128[2])
                self.assertEqual(pred_r3.shape, (128, 128, 3))
                self.assertEqual(pred_r3.dtype, np.uint8)
                self.assertGreater(int(pred_r3.max()), int(pred_r3.min()))
            finally:
                for o in r3_objs:
                    del o
                r3_objs.clear()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # 3. Uji nyata `default_encode_mp4` (streaming per-frame + atomic .part.mp4 + `_probe_frame_count`)
            out_mp4 = td_path / "real_encode_test.mp4"
            got_frames = self.mod.default_encode_mp4(frames_128, out_mp4, fps=48, crf=10)
            self.assertEqual(got_frames, 3)
            self.assertTrue(out_mp4.is_file())
            self.assertGreater(out_mp4.stat().st_size, 0)
            self.assertFalse(out_mp4.with_name("real_encode_test.part.mp4").exists())

    def test_06_streaming_encode_oserror_concat_and_staged_memory_lifecycle(self) -> None:
        """
        Uji regresi wave#317 (100% offline di TemporaryDirectory, tanpa ONNX & tanpa klip nyata):
          1. `default_encode_mp4` menulis per-frame via Popen, tidak menelan OSError EINVAL,
             dan tidak meninggalkan file rusak / `.part.mp4`.
          2. `concat_mp4_files` menggabungkan segmen MP4 via `ffmpeg -f concat -c copy`
             dengan frame count eksak & penulisan atomik.
          3. `run_dospem_demo` menyegmentasi seluruh klip & membebaskan `segmenter` sebelum
             model VFI pertama dimuat, serta memuat/membebaskan model VFI satu per satu.
        """
        import errno
        import io
        import weakref
        from unittest import mock

        frames_a, _ = _make_synthetic_clip(n_frames=3, h=128, w=128, box_size=24)
        frames_b, _ = _make_synthetic_clip(n_frames=4, h=128, w=128, box_size=24)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)

            # 1. Uji penulisan per-frame & propagasi OSError EINVAL (tidak ditelan diam-diam)
            class _FailingStdin:
                def __init__(self) -> None:
                    self.writes = 0
                    self.closed = False

                def write(self, data: bytes) -> int:
                    self.writes += 1
                    if self.writes == 2:
                        raise OSError(errno.EINVAL, "Invalid argument")
                    return len(data)

                def flush(self) -> None:
                    pass

                def close(self) -> None:
                    self.closed = True

            class _FakeProc:
                def __init__(self, cmd: Sequence[str], **_kwargs: Any) -> None:
                    self.cmd = list(cmd)
                    self.stdin = _FailingStdin()
                    self.stderr = io.BytesIO(b"mock pipe error on frame 2\n")
                    Path(self.cmd[-1]).write_bytes(b"CORRUPT_PART")

                def wait(self) -> int:
                    return 1

                def kill(self) -> None:
                    pass

            err_out = td_path / "should_not_exist.mp4"
            with mock.patch.object(self.mod.subprocess, "Popen", side_effect=_FakeProc):
                with self.assertRaises(OSError) as ctx:
                    self.mod.default_encode_mp4(frames_a, err_out, fps=48, crf=10, ffmpeg_exe="ffmpeg", ffprobe_exe="ffprobe")
            self.assertIn("mock pipe error on frame 2", str(ctx.exception))
            self.assertFalse(err_out.exists(), "Output korup tidak boleh dipromosikan saat OSError")
            self.assertFalse(err_out.with_name("should_not_exist.part.mp4").exists(), "File .part.mp4 harus dibersihkan")

            # 2. Uji nyata `default_encode_mp4` + `concat_mp4_files` (`ffmpeg -f concat -safe 0 -c copy`)
            seg1 = td_path / "seg1.mp4"
            seg2 = td_path / "seg2.mp4"
            merged = td_path / "09_GRID_2x2_PRESENTASI_DOSEN.mp4"
            self.assertEqual(self.mod.default_encode_mp4(frames_a, seg1, fps=48, crf=10), 3)
            self.assertEqual(self.mod.default_encode_mp4(frames_b, seg2, fps=48, crf=10), 4)
            got_concat = self.mod.concat_mp4_files([seg1, seg2], merged, expected_total_frames=7)
            self.assertEqual(got_concat, 7)
            self.assertTrue(merged.is_file())
            self.assertGreater(merged.stat().st_size, 0)
            self.assertFalse(merged.with_name(f"{merged.stem}.part.mp4").exists())
            self.assertFalse(merged.with_name(f"{merged.stem}.concat_list.txt").exists())

            # 3. Uji siklus hidup memori bertahap: segmenter bebas sebelum VFI, & model dimuat satu per satu
            events: List[str] = []

            class _TrackedObj:
                def __init__(self, tag: str) -> None:
                    self.tag = tag

            seg_holder: Dict[str, Any] = {}

            class _TrackedSegmenter(AnimeCharacterSegmenter):
                def __init__(self) -> None:
                    super().__init__(predict_fn=_color_based_alpha)
                    seg_holder["ref"] = weakref.ref(self)

                def predict_alpha(self, rgb_u8: np.ndarray) -> np.ndarray:
                    events.append("seg_frame")
                    return super().predict_alpha(rgb_u8)

            model_refs: Dict[str, Any] = {}

            def _make_lazy_spec(mid: str):
                def _loader():
                    events.append(f"load:{mid}")
                    # Pastikan segmenter sudah bebas saat model pertama dimuat
                    self.assertIsNone(seg_holder["ref"](), f"segmenter masih hidup saat memuat {mid}")
                    # Pastikan model sebelumnya sudah bebas sebelum model berikutnya dimuat
                    for prev_mid, prev_ref in model_refs.items():
                        self.assertIsNone(prev_ref(), f"model {prev_mid} belum dibebaskan sebelum memuat {mid}")
                    holder = _TrackedObj(mid)
                    model_refs[mid] = weakref.ref(holder)
                    return _mock_pair_blend, f"Lazy {mid}", [holder]

                return (mid, _loader)

            clip_entries = [
                ({"clip_key": "CLIP_A", "anime": "SYN", "clip_id": "CLIP_A", "label": "Clip A"}, frames_a),
                ({"clip_key": "CLIP_B", "anime": "SYN", "clip_id": "CLIP_B", "label": "Clip B"}, frames_a),
            ]

            def _tiny_encode(frames: Sequence[np.ndarray], out_mp4: Path, fps: int, q_crf: int) -> None:
                out_mp4.parent.mkdir(parents=True, exist_ok=True)
                out_mp4.write_bytes(b"OK")

            def _tiny_concat(input_mp4s: Sequence[Path], out_mp4: Path, expected_frames: int) -> None:
                out_mp4.write_bytes(b"CONCAT_OK")

            manifest = self.mod.run_dospem_demo(
                clip_entries=clip_entries,
                model_specs=[_make_lazy_spec("rife_pretrained"), _make_lazy_spec("r3")],
                segmenter=_TrackedSegmenter(),
                out_dir=td_path / "staged_out",
                lpips_fn=_mock_lpips,
                encode_fn=_tiny_encode,
                concat_fn=_tiny_concat,
                min_roi_px=16,
            )
            self.assertEqual(manifest["n_models"], 2)
            # Semua 6 frame (2 klip x 3 frame) disegmentasi sebelum load:rife_pretrained
            first_load_idx = events.index("load:rife_pretrained")
            second_load_idx = events.index("load:r3")
            self.assertEqual(events[:first_load_idx], ["seg_frame"] * 6)
            self.assertGreater(second_load_idx, first_load_idx)
            self.assertIsNone(model_refs["rife_pretrained"]())
            self.assertIsNone(model_refs["r3"]())


if __name__ == "__main__":
    unittest.main()
