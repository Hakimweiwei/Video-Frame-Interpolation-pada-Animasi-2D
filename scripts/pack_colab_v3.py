"""WF #30 Package 30B — Allowlist-Only Google Colab V3 Bundle Packer & Verifier.

Packs ONLY sterile Train (1,529 DS+JJK) + Dev Unseen (AKUDAMA+KATSUGEKI) +
Ctrl Seen (DS+JJK) assets, verified offline teacher shards, and allowlisted
code/weights into a portable relative-path `.tar` archive + SHA-256 manifest.

Hard sterility guarantees:
- ZERO Val v3, Test, hold24, or FATE/GOHS/VIVY files can ever enter the archive.
- Fail-closed allowlist + denylist guard on every archive member before writing
  and again on readback verification.
- torch_on_import == False, 0 AST assert statements.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.anime_v3.splits_and_teacher import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    DEFAULT_PATCH_ROOT_REL,
    FLOWNET_CKPT_REL,
    FORBIDDEN_EVAL_SERIES,
    FORBIDDEN_PATH_TOKENS,
    PINNED_FLOWNET_SHA256,
    PINNED_RAFT_SHA256,
    RAFT_TEACHER_CKPT_REL,
    _atomic_write_json,
    _sha256_bytes,
    _sha256_file,
    _validate_relative_posix_path,
    assert_sterile_wf30_rows,
    build_and_audit_wf30_splits,
    select_g1_stratified_rows,
    verify_teacher_shards_manifest,
)

COLAB_V3_BUNDLE_SCHEMA_VERSION: str = "wf30_colab_v3_bundle_v2"
DEFAULT_TAR_NAME: str = "vfi_colab_v3.tar"
ALLOWED_ARCHIVE_SUFFIXES: frozenset[str] = frozenset(
    {".py", ".csv", ".json", ".npz", ".webp", ".png", ".pkl", ".safetensors", ".pt", ".pth", ".md"}
)

ALLOWLISTED_STATIC_CODE_RELS: Tuple[str, ...] = (
    "model/__init__.py",
    "model/IFNet_HDv3.py",
    "model/IFNet_AnimeV3.py",
    "model/RIFE_HDv3.py",
    "model/loss.py",
    "model/warplayer.py",
    "scripts/config.py",
    "scripts/pack_colab_v3.py",
    "scripts/train_ifnet_anime_v3.py",
    "scripts/rife_anime_pipeline_p0.py",
    "scripts/diag_rife_anime_anatomy.py",
    "scripts/vfi_v2/__init__.py",
    "scripts/vfi_v2/character_bg_roi.py",
    "scripts/vfi_v2/metrics_and_stats_1080p.py",
    "scripts/vfi_v2/raft_splat_unet.py",
    "scripts/precheck_v3/__init__.py",
    "scripts/precheck_v3/data_and_models.py",
    "scripts/precheck_v3/metrics_g1_v3.py",
    "scripts/precheck_v4/__init__.py",
    "scripts/precheck_v4/multiscale_arms.py",
    "scripts/precheck_v4/oracle_and_stats.py",
    "08_VISUAL_COMPARISON/stage_a_gate/dists_metric.py",
    "08_VISUAL_COMPARISON/gate0_flow_teacher_audit/audit_gate0_flow_teachers.py",
    "08_VISUAL_COMPARISON/gate0_flow_teacher_audit/gmflow/__init__.py",
    "08_VISUAL_COMPARISON/gate0_flow_teacher_audit/gmflow/backbone.py",
    "08_VISUAL_COMPARISON/gate0_flow_teacher_audit/gmflow/geometry.py",
    "08_VISUAL_COMPARISON/gate0_flow_teacher_audit/gmflow/gmflow.py",
    "08_VISUAL_COMPARISON/gate0_flow_teacher_audit/gmflow/matching.py",
    "08_VISUAL_COMPARISON/gate0_flow_teacher_audit/gmflow/position.py",
    "08_VISUAL_COMPARISON/gate0_flow_teacher_audit/gmflow/transformer.py",
    "08_VISUAL_COMPARISON/gate0_flow_teacher_audit/gmflow/trident_conv.py",
    "08_VISUAL_COMPARISON/gate0_flow_teacher_audit/gmflow/utils.py",
)

FORBIDDEN_SERIES_LOWER: frozenset[str] = frozenset(s.lower() for s in FORBIDDEN_EVAL_SERIES)


def assert_safe_colab_v3_arcname(arcname: str, *, context: str = "colab_v3_pack") -> str:
    """Fail-closed guard rejecting any Val/Test/hold24/G2-holdout, traversal, or disallowed suffix."""
    norm = _validate_relative_posix_path(arcname, context=context)
    low = norm.lower()
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok in low:
            raise ValueError(f"{context}: menolak arcname terlarang '{norm}' (token='{tok}').")
    parts_low = [p.lower() for p in norm.split("/")]
    for ser_low in FORBIDDEN_SERIES_LOWER:
        if any(ser_low in part for part in parts_low):
            raise ValueError(f"{context}: menolak seri holdout terlarang '{ser_low}' pada '{norm}'.")
    suffix = Path(norm).suffix.lower()
    if suffix not in ALLOWED_ARCHIVE_SUFFIXES:
        raise ValueError(f"{context}: ekstensi tidak diizinkan '{suffix}' pada '{norm}'.")
    return norm


def _add_file_to_tar(
    tar: tarfile.TarFile,
    src_path: Path,
    arcname: str,
    *,
    members_sha: Dict[str, Dict[str, Any]],
) -> None:
    safe_arc = assert_safe_colab_v3_arcname(arcname)
    if safe_arc in members_sha:
        return
    if not src_path.is_file():
        raise FileNotFoundError(f"Berkas sumber tidak ditemukan untuk archive '{safe_arc}': {src_path}")
    file_sha = _sha256_file(src_path)
    file_size = int(src_path.stat().st_size)
    tar.add(str(src_path), arcname=safe_arc, recursive=False)
    members_sha[safe_arc] = {"sha256": file_sha, "bytes": file_size}


def _add_bytes_to_tar(
    tar: tarfile.TarFile,
    payload: bytes,
    arcname: str,
    *,
    members_sha: Dict[str, Dict[str, Any]],
) -> None:
    safe_arc = assert_safe_colab_v3_arcname(arcname)
    if safe_arc in members_sha:
        return
    info = tarfile.TarInfo(name=safe_arc)
    info.size = len(payload)
    tar.addfile(info, io.BytesIO(payload))
    members_sha[safe_arc] = {"sha256": _sha256_bytes(payload), "bytes": len(payload)}


def build_eval_frames_png_cache(
    rows: Sequence[Mapping[str, Any]],
    out_dir: Path | str,
    *,
    data_root: Path | str = DEFAULT_DATA_ROOT,
    decode_fn: Optional[Any] = None,
    expected_hw: Optional[Tuple[int, int]] = (1080, 1920),
) -> Dict[str, Any]:
    """Decode sterile G1/G2 eval triplets once into lossless SHA-pinned 1080p PNGs (identical Local & Colab)."""
    import cv2
    import numpy as np

    assert_sterile_wf30_rows(rows, context="build_eval_frames_png_cache")
    root = Path(data_root)
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    if decode_fn is None:
        from scripts.diag_rife_anime_anatomy import _default_decode_triplet_1080p

        dec = _default_decode_triplet_1080p
    else:
        dec = decode_fn

    exp_hw_pair: Optional[Tuple[int, int]] = (
        (int(expected_hw[0]), int(expected_hw[1])) if expected_hw is not None else None
    )

    entries: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        tid = str(row["triplet_id"]).strip()
        if tid in entries:
            continue
        img_a, img_b, img_c = dec(root, row)
        arrs = [np.asarray(x, dtype=np.float32) for x in (img_a, img_b, img_c)]
        for lt, arr in zip(("A", "B", "C"), arrs):
            if arr.ndim != 3 or int(arr.shape[2]) != 3:
                raise ValueError(
                    f"build_eval_frames_png_cache: frame {tid}_{lt} wajib berbentuk (H, W, 3), diterima {tuple(arr.shape)}."
                )
        ref_hw = (int(arrs[0].shape[0]), int(arrs[0].shape[1]))
        if any((int(a.shape[0]), int(a.shape[1])) != ref_hw for a in arrs[1:]):
            raise ValueError(
                f"build_eval_frames_png_cache: dimensi A/B/C tidak seragam untuk {tid}: "
                f"{[tuple(a.shape[:2]) for a in arrs]}."
            )
        if exp_hw_pair is not None and ref_hw != exp_hw_pair:
            raise ValueError(
                f"build_eval_frames_png_cache: dimensi frame {tid}={ref_hw} != expected_hw={exp_hw_pair} "
                "(tolak patch sebagai full-frame 1080p)."
            )

        per_t: Dict[str, Any] = {}
        for lt, arr in zip(("A", "B", "C"), arrs):
            rgb_u8 = np.clip(np.round(arr * 255.0), 0.0, 255.0).astype(np.uint8)
            bgr_u8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
            fname = f"{tid}_{lt}.png"
            dest = od / fname
            ok = cv2.imwrite(str(dest), bgr_u8, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            if not ok:
                raise RuntimeError(f"Gagal menulis PNG lossless: {dest}")
            per_t[f"rel_{lt}"] = fname
            per_t[f"sha256_{lt}"] = _sha256_file(dest)
            per_t["hw"] = [ref_hw[0], ref_hw[1]]
        entries[tid] = per_t

    manifest = {
        "schema_version": "wf30_eval_frames_png_v1",
        "n_triplets": len(entries),
        "triplets": entries,
    }
    _atomic_write_json(od / "eval_frames_manifest.json", manifest)
    return manifest


def pack_colab_v3_bundle(
    out_dir: Path | str,
    *,
    data_root: Path | str = DEFAULT_DATA_ROOT,
    patch_root: Optional[Path | str] = None,
    split_result: Optional[Mapping[str, Any]] = None,
    split_artifacts_dir: Optional[Path | str] = None,
    teacher_shards_dir: Optional[Path | str] = None,
    eval_frames_dir: Optional[Path | str] = None,
    build_eval_frames_png: bool = False,
    eval_decode_fn: Optional[Any] = None,
    include_flownet_pkl: bool = False,
    include_raft_ckpt: bool = False,
    include_patches: bool = True,
    tar_name: str = DEFAULT_TAR_NAME,
    enforce_exact_counts: bool = True,
    check_frame_hashes: bool = True,
    allow_mock_teacher: bool = False,
    require_complete_bundle: Optional[bool] = None,
    expected_eval_hw: Optional[Tuple[int, int]] = (1080, 1920),
) -> Dict[str, Any]:
    """Create allowlist-only Colab V3 `.tar` bundle + relative SHA-256 manifest (0 Val/Test/holdout)."""
    root = Path(data_root)
    p_patches = Path(patch_root) if patch_root is not None else (root / DEFAULT_PATCH_ROOT_REL)
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)

    if split_result is None:
        split_dir_tmp = Path(split_artifacts_dir) if split_artifacts_dir is not None else (od / "splits")
        split_res = build_and_audit_wf30_splits(
            data_root=root,
            patch_root=p_patches,
            enforce_exact_counts=enforce_exact_counts,
            check_frame_hashes=bool(check_frame_hashes),
            out_dir=split_dir_tmp,
        )
    else:
        split_res = dict(split_result)
        split_dir_tmp = Path(split_artifacts_dir) if split_artifacts_dir is not None else None

    train_rows: Sequence[Mapping[str, Any]] = split_res["train_rows"]
    dev_unseen_rows: Sequence[Mapping[str, Any]] = split_res["dev_unseen_rows"]
    ctrl_seen_rows: Sequence[Mapping[str, Any]] = split_res["ctrl_seen_rows"]

    # Re-assert sterility before packing anything!
    assert_sterile_wf30_rows(train_rows, context="pack_colab_v3:train")
    assert_sterile_wf30_rows(dev_unseen_rows, context="pack_colab_v3:dev_unseen")
    assert_sterile_wf30_rows(ctrl_seen_rows, context="pack_colab_v3:ctrl_seen")

    eff_require_complete = bool(enforce_exact_counts) if require_complete_bundle is None else bool(require_complete_bundle)
    g1_rows_24 = select_g1_stratified_rows(train_rows, n_total=24)
    eval_54_rows = list(g1_rows_24) + list(dev_unseen_rows) + list(ctrl_seen_rows)
    expected_eval_ids = {str(r["triplet_id"]).strip() for r in eval_54_rows}

    if eval_frames_dir is None and bool(build_eval_frames_png):
        ef_auto_dir = od / "eval_frames_png"
        build_eval_frames_png_cache(
            eval_54_rows, ef_auto_dir, data_root=root, decode_fn=eval_decode_fn, expected_hw=expected_eval_hw
        )
        eval_frames_dir = ef_auto_dir

    expected_train_ids = {str(r["triplet_id"]).strip() for r in train_rows}
    verified_teacher_manifest: Optional[Dict[str, Any]] = None
    t_dir: Optional[Path] = Path(teacher_shards_dir) if teacher_shards_dir is not None else None
    if t_dir is not None:
        verified_teacher_manifest = verify_teacher_shards_manifest(
            t_dir / "teacher_shards_manifest.json",
            shards_root=t_dir,
            allow_dry_run_mock=bool(allow_mock_teacher),
        )
        t_idx = verified_teacher_manifest.get("triplet_index", {})
        missing_train_t = sorted(expected_train_ids - set(t_idx.keys()))
        if missing_train_t:
            raise ValueError(
                f"Teacher shards tidak lengkap: {len(missing_train_t)} triplet train hilang (contoh: {missing_train_t[:3]})."
            )
        extra_train_t = sorted(set(t_idx.keys()) - expected_train_ids)
        if extra_train_t:
            raise ValueError(
                f"Teacher shards memuat {len(extra_train_t)} triplet ekstra di luar allowlist train (#709): {extra_train_t[:5]}."
            )
    elif eff_require_complete:
        raise ValueError(
            "Bundel Colab lengkap wajib menyertakan --teacher-shards-dir (v3 terverifikasi) saat require_complete_bundle=True."
        )

    if eval_frames_dir is None and eff_require_complete:
        raise ValueError(
            "Bundel Colab lengkap wajib menyertakan 54 triplet PNG lossless (24 G1 + 30 G2) via --eval-frames-dir atau --build-eval-frames-png."
        )

    # Pin weights SHA-256 (default to canonical pinned hashes if weights staged via Drive)
    pinned_weights_sha: Dict[str, str] = {
        FLOWNET_CKPT_REL: PINNED_FLOWNET_SHA256,
        RAFT_TEACHER_CKPT_REL: PINNED_RAFT_SHA256,
    }
    flownet_p = root / FLOWNET_CKPT_REL
    if flownet_p.is_file():
        pinned_weights_sha[FLOWNET_CKPT_REL] = _sha256_file(flownet_p)
    raft_p = root / RAFT_TEACHER_CKPT_REL
    if raft_p.is_file():
        pinned_weights_sha[RAFT_TEACHER_CKPT_REL] = _sha256_file(raft_p)

    tar_path = od / tar_name
    members_sha: Dict[str, Dict[str, Any]] = {}
    fd, tmp_tar_name = tempfile.mkstemp(prefix=f".{tar_name}.", suffix=".tmp", dir=str(od))
    os.close(fd)
    tmp_tar_p = Path(tmp_tar_name)

    try:
        with tarfile.open(str(tmp_tar_p), mode="w") as tar:
            # 1) Allowlisted code files (only existing files; never wildcards into eval/test dirs)
            for rel in ALLOWLISTED_STATIC_CODE_RELS:
                p = root / rel
                if p.is_file():
                    _add_file_to_tar(tar, p, rel, members_sha=members_sha)

            anime_v3_dir = root / "scripts/anime_v3"
            if anime_v3_dir.is_dir():
                for py_f in sorted(anime_v3_dir.glob("*.py")):
                    rel = py_f.relative_to(root).as_posix()
                    _add_file_to_tar(tar, py_f, rel, members_sha=members_sha)

            # Ensure package markers exist inside archive
            for pkg_init in ("scripts/__init__.py", "model/__init__.py", "scripts/vfi_v2/__init__.py", "scripts/precheck_v3/__init__.py", "scripts/precheck_v4/__init__.py"):
                if pkg_init not in members_sha:
                    sp = root / pkg_init
                    if sp.is_file():
                        _add_file_to_tar(tar, sp, pkg_init, members_sha=members_sha)
                    else:
                        _add_bytes_to_tar(tar, b'"""Auto-generated package marker."""\n', pkg_init, members_sha=members_sha)

            if include_flownet_pkl:
                _add_file_to_tar(tar, flownet_p, FLOWNET_CKPT_REL, members_sha=members_sha)
            if include_raft_ckpt:
                _add_file_to_tar(tar, raft_p, RAFT_TEACHER_CKPT_REL, members_sha=members_sha)

            # 2) Sterile split manifests & audit JSON
            if split_dir_tmp is not None and split_dir_tmp.is_dir():
                for fname in (
                    "wf30_train_1529_manifest.csv",
                    "wf30_dev_unseen_16_manifest.csv",
                    "wf30_ctrl_seen_14_manifest.csv",
                    "wf30_split_audit.json",
                ):
                    sf = split_dir_tmp / fname
                    if sf.is_file():
                        _add_file_to_tar(tar, sf, f"splits/{fname}", members_sha=members_sha)
            else:
                audit_bytes = json.dumps(split_res.get("audit", {}), indent=2, sort_keys=True).encode("utf-8")
                _add_bytes_to_tar(tar, audit_bytes, "splits/wf30_split_audit.json", members_sha=members_sha)

            # 3) Sterile Train + Dev Unseen + Ctrl Seen patch files (.webp)
            if include_patches:
                patch_prefix = _validate_relative_posix_path(DEFAULT_PATCH_ROOT_REL, context="patch_prefix")
                for split_label, rows_group in (
                    ("train", train_rows),
                    ("dev_unseen", dev_unseen_rows),
                    ("ctrl_seen", ctrl_seen_rows),
                ):
                    for r in rows_group:
                        for k in ("rel_A", "rel_B", "rel_C"):
                            rel_img = _validate_relative_posix_path(str(r[k]), context=f"pack:{split_label}:{k}")
                            src_img = (p_patches / rel_img).resolve()
                            if not src_img.is_relative_to(p_patches.resolve()):
                                raise ValueError(f"Patch path keluar dari patch_root: {rel_img}")
                            arc_img = f"{patch_prefix}/{rel_img}"
                            _add_file_to_tar(tar, src_img, arc_img, members_sha=members_sha)

            # 4) Verified offline teacher shards (relative paths only) + actual NPZ triplet_ids parity (#709)
            if t_dir is not None and verified_teacher_manifest is not None:
                import numpy as np

                t_idx_map = verified_teacher_manifest.get("triplet_index", {})
                shards_list = verified_teacher_manifest.get("shards", [])
                npz_seen_ids: Set[str] = set()
                _add_file_to_tar(
                    tar,
                    t_dir / "teacher_shards_manifest.json",
                    "teacher_shards/teacher_shards_manifest.json",
                    members_sha=members_sha,
                )
                for s_entry in shards_list:
                    s_rel = _validate_relative_posix_path(str(s_entry["rel_path"]), context="pack:teacher_shard")
                    shard_fp = t_dir / s_rel
                    with np.load(str(shard_fp), allow_pickle=False) as zf:
                        if "triplet_ids" not in zf.files:
                            raise ValueError(f"Shard teacher '{s_rel}' tidak memiliki array 'triplet_ids' (#709).")
                        actual_tids = [str(x).strip() for x in zf["triplet_ids"].tolist()]
                        n_tids = len(actual_tids)
                        for arr_k in zf.files:
                            if arr_k == "triplet_ids":
                                continue
                            arr_v = zf[arr_k]
                            if arr_v.ndim < 1 or int(arr_v.shape[0]) != n_tids:
                                raise ValueError(
                                    f"Shard teacher '{s_rel}' array '{arr_k}' memiliki {arr_v.shape[0] if arr_v.ndim >= 1 else 'scalar'} "
                                    f"baris != len(triplet_ids)={n_tids} (#709)."
                                )
                    for loc_i, a_tid in enumerate(actual_tids):
                        if a_tid not in t_idx_map:
                            raise ValueError(
                                f"Shard teacher '{s_rel}'[{loc_i}] memuat triplet tersembunyi '{a_tid}' di luar triplet_index (#709)."
                            )
                        meta_i = t_idx_map[a_tid]
                        if str(meta_i.get("rel_path", "")) != s_rel or int(meta_i.get("local_idx", -1)) != loc_i:
                            raise ValueError(
                                f"Ketidakcocokan triplet_index untuk '{a_tid}' di '{s_rel}'[{loc_i}] (#709)."
                            )
                        if a_tid in npz_seen_ids:
                            raise ValueError(f"Duplikat triplet_id '{a_tid}' lintas shard NPZ (#709).")
                        npz_seen_ids.add(a_tid)
                    _add_file_to_tar(tar, shard_fp, f"teacher_shards/{s_rel}", members_sha=members_sha)
                if shards_list and (npz_seen_ids != expected_train_ids):
                    diff_extra = sorted(npz_seen_ids - expected_train_ids)
                    diff_miss = sorted(expected_train_ids - npz_seen_ids)
                    raise ValueError(
                        f"Isi NPZ teacher shards tidak cocok dengan allowlist train (#709): "
                        f"extra={diff_extra[:3]}, missing={diff_miss[:3]}."
                    )

            # 5) Pre-decoded lossless PNG eval frames (24 G1 + 30 G2 = 54 triplets) with exact-set & 1080p check (#707)
            if eval_frames_dir is not None:
                import cv2

                ef_dir = Path(eval_frames_dir)
                ef_man_p = ef_dir / "eval_frames_manifest.json"
                if not ef_man_p.is_file():
                    raise FileNotFoundError(f"eval_frames_manifest.json tidak ditemukan di {ef_dir}")
                with ef_man_p.open("r", encoding="utf-8") as fh:
                    ef_man = json.load(fh)
                triplets_map = ef_man.get("triplets", {})
                # Always reject extra eval IDs outside the exact allowlisted 54-triplet set (#707)!
                extra_eval = sorted(set(triplets_map.keys()) - expected_eval_ids)
                if extra_eval:
                    raise ValueError(
                        f"eval_frames_manifest memuat {len(extra_eval)} triplet ekstra di luar allowlist 54 eval (#707): "
                        f"{extra_eval[:5]}."
                    )
                if eff_require_complete:
                    missing_eval = sorted(expected_eval_ids - set(triplets_map.keys()))
                    if missing_eval:
                        raise ValueError(
                            f"eval_frames_manifest tidak lengkap: {len(missing_eval)}/{len(expected_eval_ids)} triplet hilang "
                            f"(contoh: {missing_eval[:5]})."
                        )
                exp_hw_list = [int(expected_eval_hw[0]), int(expected_eval_hw[1])] if expected_eval_hw is not None else None
                validated_pngs: List[Tuple[Path, str, str, str]] = []
                for tid, meta in triplets_map.items():
                    if exp_hw_list is not None:
                        m_hw = meta.get("hw")
                        if (not isinstance(m_hw, list)) or len(m_hw) != 2 or [int(m_hw[0]), int(m_hw[1])] != exp_hw_list:
                            raise ValueError(
                                f"eval_frames_manifest meta['hw'] untuk '{tid}'={m_hw!r} != {exp_hw_list} (#707)."
                            )
                    for lt in ("A", "B", "C"):
                        fn = _validate_relative_posix_path(str(meta[f"rel_{lt}"]), context=f"pack:eval_png:{tid}:{lt}")
                        src_png = ef_dir / fn
                        if not src_png.is_file():
                            raise FileNotFoundError(f"File PNG eval hilang: {src_png}")
                        if exp_hw_list is not None:
                            im = cv2.imread(str(src_png), cv2.IMREAD_COLOR)
                            if im is None or [int(im.shape[0]), int(im.shape[1])] != exp_hw_list:
                                got_hw = None if im is None else [int(im.shape[0]), int(im.shape[1])]
                                raise ValueError(
                                    f"Dimensi aktual PNG eval '{fn}'={got_hw} != {exp_hw_list} (#707)."
                                )
                        validated_pngs.append((src_png, fn, tid, lt))
                if str(ef_man.get("schema_version", "")) != "wf30_eval_frames_png_v1":
                    raise ValueError(
                        f"eval_frames_manifest schema_version mismatch: {ef_man.get('schema_version')!r} != 'wf30_eval_frames_png_v1'."
                    )
                for src_png, fn, tid, lt in validated_pngs:
                    meta = triplets_map[tid]
                    exp_sha = str(meta.get(f"sha256_{lt}", "")).strip()
                    if not exp_sha:
                        raise ValueError(f"eval_frames_manifest sha256_{lt} kosong untuk '{tid}' (fail-closed).")
                    got_sha = _sha256_file(src_png)
                    if got_sha != exp_sha:
                        raise ValueError(f"SHA-256 PNG eval '{fn}' mismatch ({got_sha} != {exp_sha}).")
                _add_file_to_tar(tar, ef_man_p, "eval_frames_png/eval_frames_manifest.json", members_sha=members_sha)
                for src_png, fn, _tid, _lt in validated_pngs:
                    _add_file_to_tar(tar, src_png, f"eval_frames_png/{fn}", members_sha=members_sha)

        os.replace(str(tmp_tar_p), str(tar_path))
    finally:
        if tmp_tar_p.exists():
            tmp_tar_p.unlink(missing_ok=True)

    bundle_sha = _sha256_file(tar_path)
    bundle_manifest: Dict[str, Any] = {
        "schema_version": COLAB_V3_BUNDLE_SCHEMA_VERSION,
        "tar_name": tar_name,
        "tar_sha256": bundle_sha,
        "tar_bytes": int(tar_path.stat().st_size),
        "n_members": len(members_sha),
        "split_counts": split_res.get("audit", {}).get("counts", {}),
        "teacher_shards_included": bool(verified_teacher_manifest is not None),
        "n_teacher_triplets": int(verified_teacher_manifest["n_triplets"]) if verified_teacher_manifest is not None else 0,
        "eval_frames_png_included": bool(eval_frames_dir is not None),
        "pinned_weights_sha256": pinned_weights_sha,
        "members": members_sha,
    }
    manifest_path = od / "colab_v3_bundle_manifest.json"
    _atomic_write_json(manifest_path, bundle_manifest)
    return bundle_manifest


def verify_colab_v3_bundle(tar_path: Path | str, manifest_path: Path | str) -> Dict[str, Any]:
    """Fail-closed verification of a Colab V3 tar bundle: SHA-256, member parity, and 0 forbidden entries."""
    tp = Path(tar_path)
    mp = Path(manifest_path)
    if not tp.is_file():
        raise FileNotFoundError(f"Bundle tar tidak ditemukan: {tp}")
    if not mp.is_file():
        raise FileNotFoundError(f"Bundle manifest tidak ditemukan: {mp}")

    with mp.open("r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    if not isinstance(manifest, Mapping):
        raise ValueError("colab_v3_bundle_manifest.json bukan objek JSON valid.")
    if str(manifest.get("schema_version", "")) != COLAB_V3_BUNDLE_SCHEMA_VERSION:
        raise ValueError(f"schema_version mismatch: {manifest.get('schema_version')!r}")

    disk_tar_sha = _sha256_file(tp)
    if disk_tar_sha != str(manifest.get("tar_sha256", "")):
        raise ValueError(f"SHA-256 bundle tar mismatch ({disk_tar_sha} != {manifest.get('tar_sha256')!r}).")

    exp_members = manifest.get("members")
    if not isinstance(exp_members, Mapping):
        raise ValueError("members pada bundle manifest bukan mapping.")

    seen_members: Set[str] = set()
    with tarfile.open(str(tp), mode="r") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                raise ValueError(f"Entri non-file tidak diizinkan di tar: {member.name!r}")
            safe_name = assert_safe_colab_v3_arcname(member.name, context="verify_colab_v3_bundle")
            if safe_name in seen_members:
                raise ValueError(f"Duplikat member di tar: {safe_name!r}")
            if safe_name not in exp_members:
                raise ValueError(f"Member tidak terdaftar di manifest: {safe_name!r}")
            fh_mem = tar.extractfile(member)
            if fh_mem is None:
                raise ValueError(f"Gagal membaca isi member: {safe_name!r}")
            content = fh_mem.read()
            c_sha = _sha256_bytes(content)
            exp_sha = str(exp_members[safe_name].get("sha256", ""))
            if c_sha != exp_sha:
                raise ValueError(f"SHA-256 member '{safe_name}' mismatch ({c_sha} != {exp_sha}).")
            seen_members.add(safe_name)

    if seen_members != set(exp_members.keys()):
        missing = sorted(set(exp_members.keys()) - seen_members)
        raise ValueError(f"Member hilang dari tar dibanding manifest: {missing[:5]}")

    return dict(manifest)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="WF #30 Package 30B — Allowlist-Only Colab V3 Packer")
    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--teacher-shards-dir", type=str, default=None)
    p.add_argument("--eval-frames-dir", type=str, default=None)
    p.add_argument("--build-eval-frames-png", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--include-flownet-pkl", action="store_true")
    p.add_argument("--include-raft-ckpt", action="store_true")
    p.add_argument("--no-patches", action="store_true")
    p.add_argument("--no-check-frame-hashes", action="store_true")
    p.add_argument("--tar-name", type=str, default=DEFAULT_TAR_NAME)
    p.add_argument("--verify-only", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    od = Path(args.out_dir)
    if args.verify_only:
        res = verify_colab_v3_bundle(od / args.tar_name, od / "colab_v3_bundle_manifest.json")
        print(json.dumps({"verified": True, "n_members": res["n_members"], "tar_sha256": res["tar_sha256"]}, indent=2))
        return 0
    res = pack_colab_v3_bundle(
        od,
        data_root=args.data_root,
        teacher_shards_dir=args.teacher_shards_dir,
        eval_frames_dir=args.eval_frames_dir,
        build_eval_frames_png=bool(args.build_eval_frames_png),
        include_flownet_pkl=bool(args.include_flownet_pkl),
        include_raft_ckpt=bool(args.include_raft_ckpt),
        include_patches=(not bool(args.no_patches)),
        tar_name=args.tar_name,
        enforce_exact_counts=True,
        check_frame_hashes=(not bool(args.no_check_frame_hashes)),
    )
    verify_colab_v3_bundle(od / args.tar_name, od / "colab_v3_bundle_manifest.json")
    print(json.dumps({"packed_and_verified": True, "n_members": res["n_members"], "tar_sha256": res["tar_sha256"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
