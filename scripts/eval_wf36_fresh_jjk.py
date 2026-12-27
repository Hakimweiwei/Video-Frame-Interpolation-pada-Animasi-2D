"""WF #36 Tahap 2 companion evaluator: DS ho_fresh32 Arm F vs M selection & quarantined single-shot fresh JJK eval."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EVAL_WF36_SCHEMA_VERSION: str = "wf36_fresh_jjk_eval_v1"
VALID_EVAL_MODES: Tuple[str, ...] = ("select_ds_ho_fresh32", "eval_fresh_jjk_once")
VALID_ARMS: Tuple[str, ...] = ("arm_f", "arm_m")
FRESH_JJK_ONCE_SENTINEL_NAME: str = ".wf36_fresh_jjk_once.sentinel"
GLOBAL_FRESH_JJK_SENTINEL_DIR: Path = REPO_ROOT / "09_WORK_WF30" / ".wf36_fresh_jjk_once_registry"

PINNED_WF35_DIAG_JJK24_CLIPS: Tuple[str, ...] = (
    "CLIP_2616",
    "CLIP_2617",
    "CLIP_2644",
    "CLIP_2646",
    "CLIP_2657",
    "CLIP_2716",
    "CLIP_2723",
    "CLIP_2734",
    "CLIP_2756",
    "CLIP_2765",
    "CLIP_2832",
    "CLIP_2834",
    "CLIP_2835",
    "CLIP_2856",
    "CLIP_2857",
    "CLIP_2901",
    "CLIP_2907",
    "CLIP_2908",
    "CLIP_2910",
    "CLIP_3007",
    "CLIP_3063",
    "CLIP_3162",
    "CLIP_3193",
    "CLIP_3218",
)
PINNED_WF35_DIAG_JJK24_SHA256: str = "154a39d08d6df822279140f4ee16aa0d1a22a251b7816b8320e33f47f61986ee"

PINNED_WF36_QUARANTINE_JJK64_CLIPS: Tuple[str, ...] = (
    "CLIP_2581",
    "CLIP_2582",
    "CLIP_2585",
    "CLIP_2587",
    "CLIP_2589",
    "CLIP_2591",
    "CLIP_2592",
    "CLIP_2593",
    "CLIP_2616",
    "CLIP_2617",
    "CLIP_2635",
    "CLIP_2644",
    "CLIP_2646",
    "CLIP_2648",
    "CLIP_2657",
    "CLIP_2661",
    "CLIP_2683",
    "CLIP_2710",
    "CLIP_2716",
    "CLIP_2723",
    "CLIP_2732",
    "CLIP_2734",
    "CLIP_2756",
    "CLIP_2765",
    "CLIP_2775",
    "CLIP_2777",
    "CLIP_2782",
    "CLIP_2792",
    "CLIP_2804",
    "CLIP_2809",
    "CLIP_2832",
    "CLIP_2834",
    "CLIP_2835",
    "CLIP_2845",
    "CLIP_2850",
    "CLIP_2856",
    "CLIP_2857",
    "CLIP_2863",
    "CLIP_2868",
    "CLIP_2875",
    "CLIP_2901",
    "CLIP_2907",
    "CLIP_2908",
    "CLIP_2910",
    "CLIP_2938",
    "CLIP_2977",
    "CLIP_2995",
    "CLIP_3007",
    "CLIP_3008",
    "CLIP_3017",
    "CLIP_3063",
    "CLIP_3085",
    "CLIP_3092",
    "CLIP_3118",
    "CLIP_3130",
    "CLIP_3131",
    "CLIP_3133",
    "CLIP_3152",
    "CLIP_3162",
    "CLIP_3184",
    "CLIP_3193",
    "CLIP_3197",
    "CLIP_3202",
    "CLIP_3218",
)
PINNED_WF36_QUARANTINE_JJK64_SHA256: str = "a7e604da5d85801893767e03df92715510b91e5e17b12dd137068c2f3949c6f6"


def _clips_list_sha256(clips: Iterable[str]) -> str:
    ordered = sorted(str(c) for c in clips)
    return hashlib.sha256(json.dumps(ordered, separators=(",", ":")).encode("utf-8")).hexdigest().lower()


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_sha256_hex(v: Any) -> bool:
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdefABCDEF" for c in v)


def _script_sha256() -> str:
    return _sha256_file(Path(__file__).resolve())


def _write_json_exclusive(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, sort_keys=False) + "\n").encode("utf-8")
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    fd = os.open(str(path), flags, 0o644)
    with os.fdopen(fd, "wb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def _is_finite(v: Any) -> bool:
    if v is None or isinstance(v, (bool, np.bool_)):
        return False
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _row_clip_id(row: Mapping[str, Any], idx: int = 0) -> str:
    return str(row.get("clip_id") or row.get("Clip_ID") or row.get("triplet_id") or f"row_{idx}").strip()


def _row_triplet_id(row: Mapping[str, Any], idx: int = 0) -> str:
    return str(row.get("triplet_id") or row.get("clip_id") or f"row_{idx}").strip()


def compute_quarantine_and_fresh_jjk_rows(
    train_rows: Sequence[Mapping[str, Any]],
    *,
    seed: int = 42,
    target_n: int = 32,
    enforce_pinned_quarantine: bool = True,
) -> Dict[str, Any]:
    """Build deterministic 64-clip JJK quarantine union (with pinned historical constants) and select clean JJK rows."""
    from scripts.anime_v3.splits_and_teacher import select_g1_stratified_rows
    from scripts.eval_wf32_sterile import select_rand64_train_rows
    from scripts.train_ifnet_anime_v3 import _select_clip_stratified_rows

    if int(target_n) <= 0:
        raise ValueError(f"target_n wajib > 0, diterima: {target_n!r}")

    pinned_d24_sha = _clips_list_sha256(PINNED_WF35_DIAG_JJK24_CLIPS)
    if len(PINNED_WF35_DIAG_JJK24_CLIPS) != 24 or pinned_d24_sha != PINNED_WF35_DIAG_JJK24_SHA256:
        raise ValueError(
            f"Integritas konstanta PINNED_WF35_DIAG_JJK24_CLIPS rusak: count={len(PINNED_WF35_DIAG_JJK24_CLIPS)}, sha={pinned_d24_sha}"
        )
    pinned_q64_sha = _clips_list_sha256(PINNED_WF36_QUARANTINE_JJK64_CLIPS)
    if len(PINNED_WF36_QUARANTINE_JJK64_CLIPS) != 64 or pinned_q64_sha != PINNED_WF36_QUARANTINE_JJK64_SHA256:
        raise ValueError(
            f"Integritas konstanta PINNED_WF36_QUARANTINE_JJK64_CLIPS rusak: count={len(PINNED_WF36_QUARANTINE_JJK64_CLIPS)}, sha={pinned_q64_sha}"
        )

    g1_rows = select_g1_stratified_rows(list(train_rows), n_total=24)
    rand64_rows = select_rand64_train_rows(list(train_rows), g1_rows, seed=int(seed), per_series=32)
    jjk_all = [
        dict(r)
        for r in train_rows
        if str(r.get("Series_Group_ID", "")).strip().upper() == "JUJUTSU_KAISEN"
    ]
    if not jjk_all:
        raise ValueError("Tidak ditemukan baris JUJUTSU_KAISEN pada train_rows.")
    jjk_val24_rows = _select_clip_stratified_rows(jjk_all, max_n=24, seed=int(seed))

    g1_jjk_clips = {
        _row_clip_id(r, i)
        for i, r in enumerate(g1_rows)
        if str(r.get("Series_Group_ID", "")).strip().upper() == "JUJUTSU_KAISEN"
    }
    rand64_jjk_clips = {
        _row_clip_id(r, i)
        for i, r in enumerate(rand64_rows)
        if str(r.get("Series_Group_ID", "")).strip().upper() == "JUJUTSU_KAISEN"
    }
    val24_jjk_clips = {_row_clip_id(r, i) for i, r in enumerate(jjk_val24_rows)}

    pinned_d24_set = set(PINNED_WF35_DIAG_JJK24_CLIPS)
    pinned_q64_set = set(PINNED_WF36_QUARANTINE_JJK64_CLIPS)
    quarantine_set = g1_jjk_clips | rand64_jjk_clips | val24_jjk_clips | pinned_q64_set
    quarantine_sha256 = _clips_list_sha256(quarantine_set)

    clean_pool_rows = [r for i, r in enumerate(jjk_all) if _row_clip_id(r, i) not in quarantine_set]
    clean_pool_clips = sorted({_row_clip_id(r, i) for i, r in enumerate(clean_pool_rows)})
    if len(clean_pool_rows) < int(target_n):
        raise ValueError(
            f"Clean fresh-JJK pool kurang dari target_n={target_n}: hanya tersedia {len(clean_pool_rows)} baris."
        )

    selected_rows = _select_clip_stratified_rows(clean_pool_rows, max_n=int(target_n), seed=int(seed))
    selected_clips = sorted({_row_clip_id(r, i) for i, r in enumerate(selected_rows)})
    overlap_clips = sorted(set(selected_clips) & quarantine_set)
    if overlap_clips:
        raise RuntimeError(f"JJK quarantine leak terdeteksi: {overlap_clips[:5]}")
    if len(selected_rows) != int(target_n):
        raise ValueError(f"Jumlah fresh-JJK terpilih {len(selected_rows)} != target_n={target_n}.")

    quarantine_verified_pinned = bool(
        val24_jjk_clips == pinned_d24_set
        and quarantine_set == pinned_q64_set
        and quarantine_sha256 == PINNED_WF36_QUARANTINE_JJK64_SHA256
        and len(clean_pool_rows) == 621
        and len(clean_pool_clips) == 286
        and len(overlap_clips) == 0
    )
    if enforce_pinned_quarantine:
        if val24_jjk_clips != pinned_d24_set:
            raise ValueError(
                f"val24_jjk_clips tidak cocok dengan PINNED_WF35_DIAG_JJK24_CLIPS "
                f"(got_n={len(val24_jjk_clips)}, got_sha={_clips_list_sha256(val24_jjk_clips)})."
            )
        if quarantine_set != pinned_q64_set or quarantine_sha256 != PINNED_WF36_QUARANTINE_JJK64_SHA256:
            raise ValueError(
                f"quarantine_set tidak cocok dengan PINNED_WF36_QUARANTINE_JJK64_CLIPS "
                f"(got_n={len(quarantine_set)}, got_sha={quarantine_sha256})."
            )
        if len(clean_pool_rows) != 621 or len(clean_pool_clips) != 286:
            raise ValueError(
                f"Clean fresh-JJK pool count tidak cocok dengan pinned splits: "
                f"rows={len(clean_pool_rows)} (expected 621), clips={len(clean_pool_clips)} (expected 286)."
            )

    return {
        "quarantine_clips": sorted(quarantine_set),
        "quarantine_sha256": quarantine_sha256,
        "quarantine_verified_pinned": quarantine_verified_pinned,
        "g1_jjk_clips": sorted(g1_jjk_clips),
        "rand64_jjk_clips": sorted(rand64_jjk_clips),
        "val24_jjk_clips": sorted(val24_jjk_clips),
        "clean_pool_rows": clean_pool_rows,
        "clean_pool_clips": clean_pool_clips,
        "selected_rows": selected_rows,
        "selected_clips": selected_clips,
        "overlap_count": len(overlap_clips),
    }


def compute_ds_ho_fresh32_rows(
    train_rows: Sequence[Mapping[str, Any]],
    *,
    seed: int = 42,
    target_n: int = 32,
) -> Dict[str, Any]:
    """Deterministically extract DS ho_fresh clip-disjoint rows excluding tr_sub and ho32_default."""
    from scripts.train_ifnet_anime_v3 import _select_clip_stratified_rows, split_rows_clip_disjoint_holdout

    if int(target_n) <= 0:
        raise ValueError(f"target_n wajib > 0, diterima: {target_n!r}")

    ds_rows = [
        dict(r)
        for r in train_rows
        if str(r.get("Series_Group_ID", "")).strip().upper() == "DEMON_SLAYER"
    ]
    if not ds_rows:
        raise ValueError("Tidak ditemukan baris DEMON_SLAYER pada train_rows.")

    tr_sub, ho_sub = split_rows_clip_disjoint_holdout(ds_rows, holdout_frac=0.20, seed=int(seed))
    ho32_default = _select_clip_stratified_rows(ho_sub, max_n=32, seed=int(seed))
    ho32_clips = {_row_clip_id(r, i) for i, r in enumerate(ho32_default)}
    tr_clips = {_row_clip_id(r, i) for i, r in enumerate(tr_sub)}

    fresh_pool = [
        r
        for i, r in enumerate(ho_sub)
        if _row_clip_id(r, i) not in ho32_clips and _row_clip_id(r, i) not in tr_clips
    ]
    if len(fresh_pool) < int(target_n):
        raise ValueError(
            f"DS ho_fresh pool tidak cukup setelah exclude tr_sub & ho32_default: "
            f"{len(fresh_pool)} < target_n={target_n}."
        )

    selected_rows = _select_clip_stratified_rows(fresh_pool, max_n=int(target_n), seed=int(seed))
    selected_clips = sorted({_row_clip_id(r, i) for i, r in enumerate(selected_rows)})
    overlap_tr_or_ho32 = sorted((set(selected_clips) & tr_clips) | (set(selected_clips) & ho32_clips))
    if overlap_tr_or_ho32:
        raise RuntimeError(f"DS ho_fresh overlap dengan tr_sub/ho32_default: {overlap_tr_or_ho32[:5]}")

    return {
        "tr_sub_count": len(tr_sub),
        "ho_sub_count": len(ho_sub),
        "fresh_pool_count": len(fresh_pool),
        "selected_rows": selected_rows,
        "selected_clips": selected_clips,
        "overlap_count": len(overlap_tr_or_ho32),
    }


class _ModelForwardSpy:
    """Delegate model call while capturing latest full-res mask_final for streaming row metrics."""

    def __init__(self, inner: Any, on_mask: Callable[[np.ndarray], None]) -> None:
        self._inner = inner
        self._on_mask = on_mask

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        out = self._inner(*args, **kwargs)
        if isinstance(out, tuple) and len(out) >= 4 and isinstance(out[3], Mapping):
            aux = out[3]
            mask_t = aux.get("mask") if aux.get("mask") is not None else aux.get("mask_final")
            if mask_t is not None:
                orig_hw = kwargs.get("orig_hw")
                if orig_hw is not None:
                    oh, ow = int(orig_hw[0]), int(orig_hw[1])
                else:
                    oh, ow = int(mask_t.shape[-2]), int(mask_t.shape[-1])
                mask_np = mask_t[0, 0, :oh, :ow].detach().clamp(0.0, 1.0).cpu().numpy().astype(np.float32)
                self._on_mask(mask_np)
        return out


class _PerRowExtendedCollector:
    """Streaming O(1)-RAM sidecar around frozen eval_models_2x2_and_drift() for wrs20/rel_drop/rings/mask_ext."""

    def __init__(self, cand_names: Sequence[str], *, seed: int = 42, n_boot: int = 2000) -> None:
        self.cand_names = list(cand_names)
        self.seed = int(seed)
        self.n_boot = int(n_boot)
        self._row_by_tid: Dict[str, Mapping[str, Any]] = {}
        self._cur_cid: Optional[str] = None
        self._cur_base_mask: Optional[np.ndarray] = None
        self._cur_base_lp: Optional[np.ndarray] = None
        self._cur_cand_masks: Dict[str, np.ndarray] = {}
        self._cur_cand_lps: Dict[Tuple[str, str], np.ndarray] = {}
        self._expect_stage: str = "idle"  # idle | base_mask | cand_lps:<mname>:<idx>
        self._active_cand: Optional[str] = None
        self._variant_idx: int = 0
        self._records: Dict[Tuple[str, str], List[Dict[str, Any]]] = {
            (m, v): [] for m in self.cand_names for v in ("flow_only", "mask_only", "full")
        }
        self._mask_ext_records: Dict[str, List[Tuple[int, int, int]]] = {m: [] for m in self.cand_names}

    def register_rows(self, rows: Sequence[Mapping[str, Any]]) -> None:
        for i, r in enumerate(rows):
            self._row_by_tid[_row_triplet_id(r, i)] = r

    def _reset_current(self) -> None:
        self._cur_cid = None
        self._cur_base_mask = None
        self._cur_base_lp = None
        self._cur_cand_masks.clear()
        self._cur_cand_lps.clear()
        self._expect_stage = "idle"
        self._active_cand = None
        self._variant_idx = 0

    def flush_current(self) -> None:
        if self._cur_cid is None or self._cur_base_lp is None or self._cur_base_mask is None:
            self._reset_current()
            return
        from scripts.precheck_v3.metrics_g1_v3 import DAMAGED_LPIPS_THRESH, RECOVERED_REL_DROP, _distance_transform_edt

        base_lp = self._cur_base_lp
        clean_mask = base_lp < float(DAMAGED_LPIPS_THRESH)
        damaged = ~clean_mask
        n_dmg = int(damaged.sum())
        if n_dmg > 0:
            dist = np.asarray(_distance_transform_edt(~damaged), dtype=np.float32)
            r08_mask = clean_mask & (dist <= 8.0)
            r832_mask = clean_mask & (dist > 8.0) & (dist <= 32.0)
            far32_mask = clean_mask & (dist > 32.0)
        else:
            r08_mask = np.zeros_like(clean_mask, dtype=bool)
            r832_mask = np.zeros_like(clean_mask, dtype=bool)
            far32_mask = clean_mask

        n_r08 = int(r08_mask.sum())
        n_r832 = int(r832_mask.sum())
        n_far32 = int(far32_mask.sum())

        base_ext_dmg = int(((self._cur_base_mask[damaged] < 0.05) | (self._cur_base_mask[damaged] > 0.95)).sum()) if n_dmg > 0 else 0
        for mname in self.cand_names:
            cmask = self._cur_cand_masks.get(mname)
            fin_ext_dmg = int(((cmask[damaged] < 0.05) | (cmask[damaged] > 0.95)).sum()) if (cmask is not None and n_dmg > 0) else 0
            self._mask_ext_records[mname].append((base_ext_dmg, fin_ext_dmg, n_dmg))

            for vtype in ("flow_only", "mask_only", "full"):
                pred_lp = self._cur_cand_lps.get((mname, vtype))
                if pred_lp is None:
                    raise RuntimeError(f"Collector kehilangan pred_lp untuk {self._cur_cid}:{mname}:{vtype}")
                if n_dmg > 0:
                    b_d = base_lp[damaged]
                    p_d = pred_lp[damaged]
                    thresh = float(RECOVERED_REL_DROP) * b_d
                    n_rec = int(((b_d - p_d) >= thresh).sum())
                    n_wrs = int(((p_d - b_d) >= thresh).sum())
                    rel_drop_sum = float(np.sum((b_d - p_d) / np.maximum(b_d, 1e-8), dtype=np.float64))
                else:
                    n_rec, n_wrs, rel_drop_sum = 0, 0, 0.0
                self._records[(mname, vtype)].append(
                    {
                        "cid": self._cur_cid,
                        "n_dmg": n_dmg,
                        "n_rec": n_rec,
                        "n_wrs": n_wrs,
                        "rel_drop_sum": rel_drop_sum,
                        "r08_sum": float(np.sum(pred_lp[r08_mask] - base_lp[r08_mask], dtype=np.float64)) if n_r08 > 0 else 0.0,
                        "n_r08": n_r08,
                        "r832_sum": float(np.sum(pred_lp[r832_mask] - base_lp[r832_mask], dtype=np.float64)) if n_r832 > 0 else 0.0,
                        "n_r832": n_r832,
                        "far32_sum": float(np.sum(pred_lp[far32_mask] - base_lp[far32_mask], dtype=np.float64)) if n_far32 > 0 else 0.0,
                        "n_far32": n_far32,
                    }
                )
        self._reset_current()

    def wrap_decode(
        self,
        decode_fn: Callable[[str, Mapping[str, Any]], Tuple[np.ndarray, np.ndarray, np.ndarray]],
    ) -> Callable[[str, Mapping[str, Any]], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        def _wrapped(tid: str, cache: Mapping[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            self.flush_current()
            row = self._row_by_tid.get(str(tid))
            self._cur_cid = _row_clip_id(row, 0) if row is not None else str(tid)
            self._expect_stage = "base_lp"
            return decode_fn(tid, cache)

        return _wrapped

    def wrap_base_model(self, mdl: Any) -> _ModelForwardSpy:
        def _on_mask(mask_np: np.ndarray) -> None:
            self._cur_base_mask = mask_np

        return _ModelForwardSpy(mdl, _on_mask)

    def wrap_cand_model(self, mname: str, mdl: Any) -> _ModelForwardSpy:
        def _on_mask(mask_np: np.ndarray) -> None:
            self._cur_cand_masks[mname] = mask_np
            self._expect_stage = "cand_lps"
            self._active_cand = mname
            self._variant_idx = 0

        return _ModelForwardSpy(mdl, _on_mask)

    def wrap_lpips(
        self,
        lpips_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    ) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
        v_order = ("flow_only", "mask_only", "full")

        def _wrapped(pred_hwc: np.ndarray, gt_hwc: np.ndarray) -> np.ndarray:
            lp = np.asarray(lpips_fn(pred_hwc, gt_hwc), dtype=np.float32)
            if self._expect_stage == "base_lp":
                self._cur_base_lp = lp.copy()
                self._expect_stage = "cand_wait"
            elif self._expect_stage == "cand_lps" and self._active_cand is not None:
                if self._variant_idx >= len(v_order):
                    raise RuntimeError("Urutan panggilan LPIPS melebihi 3 varian (flow_only/mask_only/full).")
                vtype = v_order[self._variant_idx]
                self._cur_cand_lps[(self._active_cand, vtype)] = lp.copy()
                self._variant_idx += 1
            return lp

        return _wrapped

    def summarize_arm(
        self,
        mname: str,
        eval_summary: Mapping[str, Any],
    ) -> Dict[str, Any]:
        from scripts.eval_wf32_sterile import bootstrap_ci95_clip_clustered

        variants = eval_summary["variants"]
        ext_recs = self._mask_ext_records[mname]
        tot_ext_base = sum(b for b, _, _ in ext_recs)
        tot_ext_fin = sum(f for _, f, _ in ext_recs)
        tot_dmg_m = sum(d for _, _, d in ext_recs)
        mask_ext_dmg_base = float(tot_ext_base / max(1, tot_dmg_m))
        mask_ext_dmg_fin = float(tot_ext_fin / max(1, tot_dmg_m))

        out: Dict[str, Any] = {}
        for vtype in ("flow_only", "mask_only", "full"):
            vk = f"{mname}_{vtype}"
            ev = variants[vk]
            rlist = self._records[(mname, vtype)]
            tot_dmg = sum(r["n_dmg"] for r in rlist)
            tot_rec = sum(r["n_rec"] for r in rlist)
            tot_wrs = sum(r["n_wrs"] for r in rlist)
            tot_rel = sum(r["rel_drop_sum"] for r in rlist)

            rec20 = float(tot_rec / max(1, tot_dmg))
            wrs20 = float(tot_wrs / max(1, tot_dmg))
            net_rec20 = rec20 - wrs20
            mean_rel_drop = float(tot_rel / max(1, tot_dmg))

            rec_pairs = [(r["cid"], float(r["n_rec"]) / float(r["n_dmg"])) for r in rlist if r["n_dmg"] > 0]
            net_pairs = [(r["cid"], float(r["n_rec"] - r["n_wrs"]) / float(r["n_dmg"])) for r in rlist if r["n_dmg"] > 0]
            mrel_pairs = [(r["cid"], float(r["rel_drop_sum"]) / float(r["n_dmg"])) for r in rlist if r["n_dmg"] > 0]

            tot_r08 = sum(r["n_r08"] for r in rlist)
            tot_r832 = sum(r["n_r832"] for r in rlist)
            tot_far32 = sum(r["n_far32"] for r in rlist)

            v_summary: Dict[str, Any] = {
                "rec20": rec20,
                "wrs20": wrs20,
                "net_rec20": net_rec20,
                "mean_rel_drop": mean_rel_drop,
                "dclean": float(ev["delta_lpips_clean"]),
                "dclean_inside": float(ev["delta_lpips_clean_inside"]),
                "dclean_outside": float(ev["delta_lpips_clean_outside"]),
                "delta_psnr_db": float(ev["delta_psnr_db"]),
                "rec20_ci95": bootstrap_ci95_clip_clustered(rec_pairs, seed=self.seed, n_boot=self.n_boot),
                "net_rec20_ci95": bootstrap_ci95_clip_clustered(net_pairs, seed=self.seed, n_boot=self.n_boot),
                "mean_rel_drop_ci95": bootstrap_ci95_clip_clustered(mrel_pairs, seed=self.seed, n_boot=self.n_boot),
                "dclean_rings": {
                    "r08": float(sum(r["r08_sum"] for r in rlist) / tot_r08) if tot_r08 > 0 else None,
                    "r832": float(sum(r["r832_sum"] for r in rlist) / tot_r832) if tot_r832 > 0 else None,
                    "far32": float(sum(r["far32_sum"] for r in rlist) / tot_far32) if tot_far32 > 0 else None,
                },
                "dclean_rings_px": {"r08": int(tot_r08), "r832": int(tot_r832), "far32": int(tot_far32)},
                "clean_line_f1_delta": dict(ev["line_f1"]["clean"]["delta_f1_clip_clustered"]),
                "all_line_f1_delta": dict(ev["line_f1"]["all"]["delta_f1_clip_clustered"]),
            }
            if vtype == "full":
                v_summary["mask_ext_dmg_base"] = mask_ext_dmg_base
                v_summary["mask_ext_dmg_fin"] = mask_ext_dmg_fin
                v_summary["line_thickness_std_delta"] = float(ev.get("line_thickness_std_delta", 0.0))
                v_summary["gate_diagnostics"] = dict(ev.get("gate_diagnostics", {}))
            out[vtype] = v_summary

        drift_info = eval_summary.get("clean_flow_drift_fullres", {}).get(mname, {})
        out["clean_flow_drift_fullres"] = drift_info
        out["max_sanity_diff"] = float(eval_summary.get("max_sanity_diff", {}).get(mname, 0.0))
        return out


def _check_arm_basic_qualification(arm: Mapping[str, Any], *, dclean_max: float, flow_rec_min: float) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    fl = arm.get("flow_only", {})
    fu = arm.get("full", {})
    req_vals = (
        fl.get("rec20"),
        fu.get("rec20"),
        fu.get("wrs20"),
        fu.get("net_rec20"),
        fu.get("mean_rel_drop"),
        fu.get("dclean"),
    )
    if not all(_is_finite(v) for v in req_vals):
        return False, ["non_finite_metric"]
    if float(fu["dclean"]) > dclean_max:
        reasons.append(f"dclean_full={float(fu['dclean']):.6f}>{dclean_max}")
    if float(fl["rec20"]) < flow_rec_min:
        reasons.append(f"rec20_flow_only={float(fl['rec20']):.6f}<{flow_rec_min}")
    if float(fu["net_rec20"]) <= 0.0:
        reasons.append(f"net_rec20_full={float(fu['net_rec20']):.6f}<=0")
    if float(fu["mean_rel_drop"]) <= 0.0:
        reasons.append(f"mean_rel_drop_full={float(fu['mean_rel_drop']):.6f}<=0")
    return (len(reasons) == 0), reasons


def _check_arm_m_intrinsic(arm_m: Mapping[str, Any]) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    mo = arm_m.get("mask_only", {})
    fu = arm_m.get("full", {})
    req_vals = (
        mo.get("net_rec20"),
        mo.get("mean_rel_drop"),
        fu.get("mask_ext_dmg_base"),
        fu.get("mask_ext_dmg_fin"),
    )
    if not all(_is_finite(v) for v in req_vals):
        return False, ["non_finite_mask_intrinsic"]
    if float(mo["net_rec20"]) <= 0.0:
        reasons.append(f"net_rec20_mask_only={float(mo['net_rec20']):.6f}<=0")
    if float(mo["mean_rel_drop"]) <= 0.0:
        reasons.append(f"mean_rel_drop_mask_only={float(mo['mean_rel_drop']):.6f}<=0")
    if float(fu["mask_ext_dmg_fin"]) > float(fu["mask_ext_dmg_base"]):
        reasons.append(
            f"mask_ext_dmg_fin={float(fu['mask_ext_dmg_fin']):.6f}>base={float(fu['mask_ext_dmg_base']):.6f}"
        )
    return (len(reasons) == 0), reasons


def select_winner_arm_f_vs_m(
    arm_f: Mapping[str, Any],
    arm_m: Mapping[str, Any],
    *,
    dclean_max: float = 0.001,
    flow_rec_min: float = 0.015,
    wrs20_margin: float = 0.01,
) -> Dict[str, Any]:
    """Select Arm F vs Arm M per WF #36 DS ho_fresh32 rules (fail-closed; M intrinsic is mandatory even if sole qualifier)."""
    f_basic_ok, f_reasons = _check_arm_basic_qualification(arm_f, dclean_max=dclean_max, flow_rec_min=flow_rec_min)
    m_basic_ok, m_basic_reasons = _check_arm_basic_qualification(arm_m, dclean_max=dclean_max, flow_rec_min=flow_rec_min)
    m_intr_ok, m_intr_reasons = _check_arm_m_intrinsic(arm_m)
    m_eligible = bool(m_basic_ok and m_intr_ok)
    m_reasons = list(m_basic_reasons) + list(m_intr_reasons)

    m_beats_f = False
    beat_reasons: List[str] = []
    if f_basic_ok and m_eligible:
        f_fu = arm_f["full"]
        m_fu = arm_m["full"]
        net_win = float(m_fu["net_rec20"]) > float(f_fu["net_rec20"])
        mrel_win = float(m_fu["mean_rel_drop"]) > float(f_fu["mean_rel_drop"])
        wrs_ok = float(m_fu["wrs20"]) <= float(f_fu["wrs20"]) + float(wrs20_margin)
        m_beats_f = bool(net_win and mrel_win and wrs_ok)
        if not net_win:
            beat_reasons.append("net_rec20_not_strictly_greater")
        if not mrel_win:
            beat_reasons.append("mean_rel_drop_not_strictly_greater")
        if not wrs_ok:
            beat_reasons.append("wrs20_exceeds_f_plus_margin")

    if (not f_basic_ok) and (not m_eligible):
        winner = "HARD_STOP"
        decided_by = "neither_arm_qualified"
    elif m_eligible and (not f_basic_ok):
        winner = "arm_m"
        decided_by = "m_sole_qualifier"
    elif f_basic_ok and (not m_eligible):
        winner = "arm_f"
        decided_by = "f_sole_qualifier"
    elif m_beats_f:
        winner = "arm_m"
        decided_by = "m_strictly_beats_f"
    else:
        winner = "arm_f"
        decided_by = "f_default_tie_or_wrs20_guard"

    return {
        "winner": winner,
        "decided_by": decided_by,
        "f_basic_ok": bool(f_basic_ok),
        "f_fail_reasons": f_reasons,
        "m_basic_ok": bool(m_basic_ok),
        "m_intrinsic_ok": bool(m_intr_ok),
        "m_eligible": bool(m_eligible),
        "m_fail_reasons": m_reasons,
        "m_beats_f": bool(m_beats_f),
        "head_to_head_notes": beat_reasons,
    }


def evaluate_fresh_jjk_gates_and_anti_goodhart(
    arm_metrics: Mapping[str, Any],
    *,
    winner_arm: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Evaluate Gate 1-4 (from WF32 pregate constants) and Anti-Goodhart checks on fresh JJK single-shot metrics."""
    from scripts.train_ifnet_anime_v3 import (
        WF32_PREGATE_ALL_LINEF1_CI95_HI_MIN,
        WF32_PREGATE_ALL_LINEF1_MIN,
        WF32_PREGATE_CLEAN_LINEF1_CI95_LO_MIN_RAND64,
        WF32_PREGATE_DCLEAN_MAX,
        WF32_PREGATE_FLOW_ONLY_REC_MIN,
        WF32_PREGATE_FULL_REC_MIN,
    )

    fl = arm_metrics["flow_only"]
    fu = arm_metrics["full"]

    g1_ok = bool(
        _is_finite(fl["rec20"])
        and _is_finite(fu["rec20"])
        and float(fl["rec20"]) >= float(WF32_PREGATE_FLOW_ONLY_REC_MIN)
        and float(fu["rec20"]) >= float(WF32_PREGATE_FULL_REC_MIN)
    )
    fl_cln_lo = fl["clean_line_f1_delta"].get("ci95_lo")
    fu_cln_lo = fu["clean_line_f1_delta"].get("ci95_lo")
    g2_ok = bool(_is_finite(fl_cln_lo) and float(fl_cln_lo) >= float(WF32_PREGATE_CLEAN_LINEF1_CI95_LO_MIN_RAND64))
    all_mean = fu["all_line_f1_delta"].get("mean")
    all_hi = fu["all_line_f1_delta"].get("ci95_hi")
    g3_ok = bool(
        _is_finite(all_mean)
        and _is_finite(all_hi)
        and float(all_mean) >= float(WF32_PREGATE_ALL_LINEF1_MIN)
        and float(all_hi) >= float(WF32_PREGATE_ALL_LINEF1_CI95_HI_MIN)
    )
    g4_ok = bool(
        _is_finite(fu["dclean"])
        and _is_finite(fl["dclean"])
        and _is_finite(fu["dclean_outside"])
        and float(fu["dclean"]) <= float(WF32_PREGATE_DCLEAN_MAX)
        and float(fl["dclean"]) <= float(WF32_PREGATE_DCLEAN_MAX)
        and float(fu["dclean_outside"]) <= float(WF32_PREGATE_DCLEAN_MAX)
    )
    gates_1_to_4 = {
        "gate1_recovery": g1_ok,
        "gate2_clean_linef1": g2_ok,
        "gate2_diag_full_clean_linef1_ci95_lo": float(fu_cln_lo) if _is_finite(fu_cln_lo) else None,
        "gate3_all_linef1": g3_ok,
        "gate4_dclean": g4_ok,
        "passed": bool(g1_ok and g2_ok and g3_ok and g4_ok),
    }

    rec_ci_lo = fu["rec20_ci95"].get("ci95_lo")
    ag_checks: Dict[str, Any] = {
        "net_rec20_gt_0": bool(_is_finite(fu["net_rec20"]) and float(fu["net_rec20"]) > 0.0),
        "mean_rel_drop_gt_0": bool(_is_finite(fu["mean_rel_drop"]) and float(fu["mean_rel_drop"]) > 0.0),
    }
    if winner_arm == "arm_m":
        m_intr_ok, m_intr_reasons = _check_arm_m_intrinsic(arm_metrics)
        ag_checks["arm_m_intrinsic_passed"] = bool(m_intr_ok)
        ag_checks["arm_m_intrinsic_reasons"] = m_intr_reasons
    ag_passed = all(v for k, v in ag_checks.items() if isinstance(v, bool))
    anti_goodhart = {
        **ag_checks,
        "diag_rec20_ci95_lo": float(rec_ci_lo) if _is_finite(rec_ci_lo) else None,
        "passed": bool(ag_passed),
    }
    return gates_1_to_4, anti_goodhart


def _resolve_splits_and_guard(
    *,
    splits_dir: Path | str | None,
    splits_data: Optional[Mapping[str, Any]],
) -> Tuple[Dict[str, Any], Any]:
    from scripts.eval_wf32_sterile import SPLITS_DIR, SterileEvalGuard
    from scripts.anime_v3.splits_and_teacher import load_and_verify_prebuilt_wf30_splits

    if splits_data is not None:
        sp = {
            "train_rows": [dict(r) for r in splits_data["train_rows"]],
            "ctrl_seen_rows": [dict(r) for r in splits_data.get("ctrl_seen_rows", [])],
            "dev_unseen_rows": [dict(r) for r in splits_data.get("dev_unseen_rows", [])],
        }
    else:
        eff_splits = Path(splits_dir) if splits_dir is not None else Path(SPLITS_DIR)
        sp = load_and_verify_prebuilt_wf30_splits(
            eff_splits,
            enforce_exact_counts=True,
            require_frame_hashes_checked=True,
        )

    dev_rows = sp.get("dev_unseen_rows", [])
    guard = SterileEvalGuard(
        forbidden_triplet_ids=[_row_triplet_id(r, i) for i, r in enumerate(dev_rows)],
        forbidden_clip_ids=[_row_clip_id(r, i) for i, r in enumerate(dev_rows)],
    )
    return sp, guard


def _load_real_models_and_cache(
    *,
    rows: Sequence[Mapping[str, Any]],
    ckpt_map: Mapping[str, Path],
    device: str,
    dry_run_mock: bool,
    data_root: Optional[Path | str],
    backbone_ckpt: Optional[Path | str],
    train_fullframe_dir: Optional[Path | str],
    png_cache: Optional[Mapping[str, Any]],
    base_model: Optional[Any],
    model_loader_fn: Optional[Callable[..., Tuple[Any, Dict[str, Any]]]],
    lpips_spatial_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]],
) -> Tuple[
    Dict[str, Any],
    Any,
    Dict[str, Any],
    Callable[[np.ndarray, np.ndarray], np.ndarray],
    Optional[str],
    Dict[str, str],
    Optional[List[Any]],
]:
    from model.IFNet_AnimeV3 import build_ifnet_anime_v3, load_anime_v3_checkpoint
    from scripts.eval_wf32_sterile import TRAIN_FF_DIR, validate_eval_checkpoint
    from scripts.train_ifnet_anime_v3 import _load_fullframe_source_png_cache, _resolve_and_verify_backbone_ckpt

    eff_loader = model_loader_fn if model_loader_fn is not None else (
        lambda p, **_kw: load_anime_v3_checkpoint(p, device=device, use_ema=True)
    )
    eff_png_cache: Dict[str, Any]
    if png_cache is not None:
        eff_png_cache = dict(png_cache)
    else:
        eff_ff_dir = Path(train_fullframe_dir) if train_fullframe_dir is not None else Path(TRAIN_FF_DIR)
        eff_png_cache = _load_fullframe_source_png_cache(
            rows,
            mode="g2_train_sterile",
            train_fullframe_dir=eff_ff_dir,
            eval_frames_dir=None,
            dry_run_mock=dry_run_mock,
            enforce_exact_counts=False,
        )

    if base_model is not None:
        eff_base = base_model
        bb_sha = None
    else:
        eff_root = Path(data_root) if data_root is not None else REPO_ROOT
        bb_path = _resolve_and_verify_backbone_ckpt(
            data_root=eff_root,
            backbone_ckpt=Path(backbone_ckpt) if backbone_ckpt is not None else None,
            dry_run_mock=dry_run_mock,
        )
        if (not dry_run_mock) and (bb_path is None):
            raise FileNotFoundError(
                f"Backbone checkpoint (flownet.pkl) tidak ditemukan di data_root={eff_root} / backbone_ckpt={backbone_ckpt}."
            )
        bb_sha = _sha256_file(bb_path) if (bb_path is not None and bb_path.is_file()) else None
        eff_base = build_ifnet_anime_v3(
            backbone_ckpt_path=bb_path,
            device=device,
        )
        if hasattr(eff_base, "eval"):
            eff_base.eval()

    cand_models: Dict[str, Any] = {}
    ckpt_shas: Dict[str, str] = {}
    for arm_name, ckpt_p in ckpt_map.items():
        if arm_name not in VALID_ARMS:
            raise ValueError(f"Nama arm tidak valid: {arm_name!r}, wajib salah satu dari {VALID_ARMS}")
        if not ckpt_p.is_file():
            raise FileNotFoundError(f"Checkpoint {arm_name} tidak ditemukan: {ckpt_p}")
        ckpt_shas[arm_name] = _sha256_file(ckpt_p)
        if model_loader_fn is None:
            validate_eval_checkpoint(ckpt_p, strict_pregate=False)
        mdl, _ = eff_loader(ckpt_p, device=device, use_ema=True)
        got_twin = getattr(mdl, "enable_gated_twin_mask", None)
        exp_twin = arm_name == "arm_m"
        if not isinstance(got_twin, bool) or got_twin != exp_twin:
            raise ValueError(
                f"Identitas arsitektur {arm_name} tidak cocok: enable_gated_twin_mask={got_twin!r}, "
                f"diharapkan {exp_twin!r}."
            )
        if hasattr(mdl, "eval"):
            mdl.eval()
        cand_models[arm_name] = mdl

    lpips_refs: Optional[List[Any]] = None
    if lpips_spatial_fn is not None:
        eff_lpips = lpips_spatial_fn
    elif dry_run_mock:
        eff_lpips = lambda pred_hwc, gt_hwc: np.mean(np.abs(pred_hwc - gt_hwc), axis=2).astype(np.float32) * 1.2
    else:
        import torch
        from scripts.diag_rife_anime_anatomy import _default_lpips_spatial_fn

        eff_lpips, lpips_refs = _default_lpips_spatial_fn(torch.device(device))

    return eff_png_cache, eff_base, cand_models, eff_lpips, bb_sha, ckpt_shas, lpips_refs


def _cleanup_eval_resources(
    *,
    lpips_refs: Optional[List[Any]],
    device: str,
) -> None:
    if lpips_refs is not None:
        lpips_refs.clear()
    gc.collect()
    if str(device).startswith("cuda"):
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _run_collector_eval(
    *,
    subset_name: str,
    rows: Sequence[Mapping[str, Any]],
    guard: Any,
    png_cache: Mapping[str, Any],
    base_model: Any,
    cand_models: Mapping[str, Any],
    lpips_spatial_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    device: str,
    seed: int,
    n_boot: int,
    decode_fn: Optional[Callable[[str, Mapping[str, Any]], Tuple[np.ndarray, np.ndarray, np.ndarray]]],
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    from scripts.eval_wf32_sterile import (
        _decode_from_eval_png_cache_u8,
        configure_deterministic_torch,
        eval_models_2x2_and_drift,
    )

    configure_deterministic_torch(device)
    collector = _PerRowExtendedCollector(list(cand_models.keys()), seed=int(seed), n_boot=int(n_boot))
    collector.register_rows(rows)

    base_decode = (
        decode_fn
        if decode_fn is not None
        else (lambda tid, cache: _decode_from_eval_png_cache_u8(tid, cache, verify_sha=True))
    )
    wrapped_decode = collector.wrap_decode(base_decode)
    wrapped_base = collector.wrap_base_model(base_model)
    wrapped_cands = {k: collector.wrap_cand_model(k, m) for k, m in cand_models.items()}
    wrapped_lpips = collector.wrap_lpips(lpips_spatial_fn)
    allowed_ids = {_row_triplet_id(r, i) for i, r in enumerate(rows)}

    raw_summary, _ = eval_models_2x2_and_drift(
        subset_name,
        rows,
        allowed_ids,
        png_cache,
        wrapped_base,
        wrapped_cands,
        wrapped_lpips,
        None,
        device,
        battle_tids=None,
        guard=guard,
        decode_fn=wrapped_decode,
    )
    collector.flush_current()
    arms_out = {k: collector.summarize_arm(k, raw_summary) for k in cand_models}
    return raw_summary, arms_out


def run_select_ds_ho_fresh32(
    *,
    arm_f_ckpt: Path | str,
    arm_m_ckpt: Path | str,
    out_json: Path | str,
    splits_dir: Optional[Path | str] = None,
    train_fullframe_dir: Optional[Path | str] = None,
    data_root: Optional[Path | str] = None,
    backbone_ckpt: Optional[Path | str] = None,
    device: str = "cpu",
    seed: int = 42,
    n_boot: int = 2000,
    dry_run_mock: bool = False,
    splits_data: Optional[Mapping[str, Any]] = None,
    png_cache: Optional[Mapping[str, Any]] = None,
    base_model: Optional[Any] = None,
    model_loader_fn: Optional[Callable[..., Tuple[Any, Dict[str, Any]]]] = None,
    decode_fn: Optional[Callable[[str, Mapping[str, Any]], Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    lpips_spatial_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
) -> Dict[str, Any]:
    """Evaluate Arm F and Arm M on DS ho_fresh32 (0 JJK, 0 dev_unseen) and select winner."""
    from scripts.eval_wf32_sterile import get_evaluator_sha256
    from scripts.train_ifnet_anime_v3 import _atomic_write_json_safe

    arm_f_p = Path(arm_f_ckpt)
    arm_m_p = Path(arm_m_ckpt)
    if arm_f_p.resolve() == arm_m_p.resolve():
        raise ValueError(
            f"--arm-f-ckpt dan --arm-m-ckpt tidak boleh menunjuk path yang sama: {arm_f_p.resolve()}"
        )
    if not arm_f_p.is_file():
        raise FileNotFoundError(f"Checkpoint arm_f tidak ditemukan: {arm_f_p}")
    if not arm_m_p.is_file():
        raise FileNotFoundError(f"Checkpoint arm_m tidak ditemukan: {arm_m_p}")
    if _sha256_file(arm_f_p) == _sha256_file(arm_m_p):
        raise ValueError(
            f"--arm-f-ckpt dan --arm-m-ckpt memiliki SHA-256 identik ({_sha256_file(arm_f_p)}); wajib checkpoint terpisah."
        )

    sp, guard = _resolve_splits_and_guard(splits_dir=splits_dir, splits_data=splits_data)
    ds_sel = compute_ds_ho_fresh32_rows(sp["train_rows"], seed=int(seed), target_n=32)
    rows = ds_sel["selected_rows"]
    jjk_rows_in_eval = sum(
        1 for r in rows if str(r.get("Series_Group_ID", "")).strip().upper() == "JUJUTSU_KAISEN"
    )
    if jjk_rows_in_eval != 0:
        raise RuntimeError(f"Kebocoran JJK ke select_ds_ho_fresh32: jjk_rows={jjk_rows_in_eval}")

    ckpt_map = {"arm_f": arm_f_p, "arm_m": arm_m_p}
    eff_cache, eff_base, cand_models, eff_lpips, bb_sha, ckpt_shas, lpips_refs = _load_real_models_and_cache(
        rows=rows,
        ckpt_map=ckpt_map,
        device=device,
        dry_run_mock=dry_run_mock,
        data_root=data_root,
        backbone_ckpt=backbone_ckpt,
        train_fullframe_dir=train_fullframe_dir,
        png_cache=png_cache,
        base_model=base_model,
        model_loader_fn=model_loader_fn,
        lpips_spatial_fn=lpips_spatial_fn,
    )
    try:
        raw_summary, arms_out = _run_collector_eval(
            subset_name="ds_ho_fresh32",
            rows=rows,
            guard=guard,
            png_cache=eff_cache,
            base_model=eff_base,
            cand_models=cand_models,
            lpips_spatial_fn=eff_lpips,
            device=device,
            seed=int(seed),
            n_boot=int(n_boot),
            decode_fn=decode_fn,
        )
    finally:
        eff_lpips = None  # type: ignore[assignment]
        eff_base = None
        cand_models.clear()
        _cleanup_eval_resources(lpips_refs=lpips_refs, device=device)
    selection = select_winner_arm_f_vs_m(arms_out["arm_f"], arms_out["arm_m"])

    payload: Dict[str, Any] = {
        "schema_version": EVAL_WF36_SCHEMA_VERSION,
        "mode": "select_ds_ho_fresh32",
        "evaluator_sha256": get_evaluator_sha256(),
        "script_sha256": _script_sha256(),
        "dry_run_mock": bool(dry_run_mock),
        "seed": int(seed),
        "n_boot": int(n_boot),
        "n_triplets": len(rows),
        "n_unique_clips": len(ds_sel["selected_clips"]),
        "jjk_frames_decoded": int(raw_summary["jjk_count"]),
        "dev_unseen_frames_decoded": int(guard.dev_unseen_frames_decoded),
        "dev_unseen_evaluated": int(guard.dev_unseen_evaluated),
        "allowed_frames_decoded": int(guard.allowed_frames_decoded),
        "backbone_sha256": bb_sha,
        "checkpoints": {
            arm: {"path": str(ckpt_map[arm]), "sha256": ckpt_shas[arm]} for arm in ("arm_f", "arm_m")
        },
        "arms": arms_out,
        "selection": selection,
        "winner": selection["winner"],
        "winner_ckpt_sha256": ckpt_shas.get(selection["winner"]) if selection["winner"] in ckpt_shas else None,
        "selected_triplet_ids": [_row_triplet_id(r, i) for i, r in enumerate(rows)],
        "selected_clip_ids": ds_sel["selected_clips"],
    }
    _atomic_write_json_safe(Path(out_json), payload)
    return payload


def _validate_selection_json(
    selection_json: Optional[Path | str],
    *,
    eff_arm: str,
    actual_sha: str,
    dry_run_mock: bool,
    expected_evaluator_sha256: str,
    expected_script_sha256: str,
) -> Dict[str, Any]:
    if selection_json is None or not str(selection_json).strip():
        raise ValueError("eval_fresh_jjk_once mewajibkan --selection-json yang valid (fail-closed).")
    sel_p = Path(selection_json)
    if not sel_p.is_file():
        raise FileNotFoundError(f"--selection-json tidak ditemukan: {sel_p}")
    try:
        sel_data = json.loads(sel_p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"--selection-json bukan JSON valid ({sel_p}): {exc}") from exc
    if not isinstance(sel_data, Mapping):
        raise ValueError(f"--selection-json wajib berupa objek JSON, diterima: {type(sel_data).__name__}")

    if sel_data.get("schema_version") != EVAL_WF36_SCHEMA_VERSION:
        raise ValueError(
            f"selection_json.schema_version tidak valid: {sel_data.get('schema_version')!r} != {EVAL_WF36_SCHEMA_VERSION!r}"
        )
    if sel_data.get("mode") != "select_ds_ho_fresh32":
        raise ValueError(
            f"selection_json.mode tidak valid: {sel_data.get('mode')!r} != 'select_ds_ho_fresh32'"
        )
    if sel_data.get("evaluator_sha256") != expected_evaluator_sha256:
        raise ValueError(
            f"selection_json.evaluator_sha256 tidak cocok: {sel_data.get('evaluator_sha256')!r} != {expected_evaluator_sha256!r}"
        )
    if sel_data.get("script_sha256") != expected_script_sha256:
        raise ValueError(
            f"selection_json.script_sha256 tidak cocok: {sel_data.get('script_sha256')!r} != {expected_script_sha256!r}"
        )

    dev_dec = sel_data.get("dev_unseen_frames_decoded")
    if not _is_strict_int(dev_dec) or dev_dec != 0:
        raise ValueError(f"selection_json.dev_unseen_frames_decoded wajib integer 0, diterima: {dev_dec!r}")
    jjk_dec = sel_data.get("jjk_frames_decoded")
    if not _is_strict_int(jjk_dec) or jjk_dec != 0:
        raise ValueError(f"selection_json.jjk_frames_decoded wajib integer 0, diterima: {jjk_dec!r}")

    sel_mock = sel_data.get("dry_run_mock")
    if not isinstance(sel_mock, bool):
        raise ValueError(f"selection_json.dry_run_mock wajib bool, diterima: {sel_mock!r}")
    if sel_mock is not bool(dry_run_mock):
        raise ValueError(
            f"Mismatch dry_run_mock: selection_json.dry_run_mock={sel_mock!r} != run dry_run_mock={bool(dry_run_mock)!r}."
        )

    sel_winner = sel_data.get("winner")
    if not isinstance(sel_winner, str) or not sel_winner.strip():
        raise ValueError(f"selection_json.winner tidak valid: {sel_winner!r}")
    sel_winner = sel_winner.strip()
    if sel_winner == "HARD_STOP":
        raise ValueError("eval_fresh_jjk_once ditolak fail-closed: selection_json berstatus HARD_STOP.")
    if sel_winner not in VALID_ARMS or sel_winner != eff_arm:
        raise ValueError(
            f"Mismatch --winner-arm ({eff_arm!r}) vs selection_json.winner ({sel_winner!r})."
        )

    exp_sha = sel_data.get("winner_ckpt_sha256")
    if not _is_sha256_hex(exp_sha) or exp_sha.lower() != actual_sha:
        raise ValueError(
            f"Mismatch atau invalid SHA-256 winner checkpoint ({actual_sha}) vs selection_json.winner_ckpt_sha256 ({exp_sha!r})."
        )

    checkpoints = sel_data.get("checkpoints")
    if not isinstance(checkpoints, Mapping):
        raise ValueError("selection_json.checkpoints hilang atau tidak valid.")
    ckpt_shas: Dict[str, str] = {}
    for arm_k in VALID_ARMS:
        entry = checkpoints.get(arm_k)
        if not isinstance(entry, Mapping):
            raise ValueError(f"selection_json.checkpoints[{arm_k!r}] hilang atau tidak valid.")
        c_sha = entry.get("sha256")
        if not _is_sha256_hex(c_sha):
            raise ValueError(f"selection_json.checkpoints[{arm_k!r}].sha256 tidak valid: {c_sha!r}")
        ckpt_shas[arm_k] = c_sha.lower()
    if ckpt_shas["arm_f"] == ckpt_shas["arm_m"]:
        raise ValueError(
            f"selection_json.checkpoints memiliki SHA-256 arm_f == arm_m ({ckpt_shas['arm_f']}); wajib dua checkpoint berbeda."
        )
    if ckpt_shas[eff_arm] != actual_sha:
        raise ValueError(
            f"Mismatch SHA-256 winner checkpoint ({actual_sha}) vs selection_json.checkpoints[{eff_arm!r}].sha256 ({ckpt_shas[eff_arm]!r})."
        )

    arms_obj = sel_data.get("arms")
    if (
        not isinstance(arms_obj, Mapping)
        or not isinstance(arms_obj.get("arm_f"), Mapping)
        or not isinstance(arms_obj.get("arm_m"), Mapping)
    ):
        raise ValueError("selection_json.arms wajib memuat objek metrik 'arm_f' dan 'arm_m'.")
    recomputed = select_winner_arm_f_vs_m(arms_obj["arm_f"], arms_obj["arm_m"])
    if recomputed["winner"] == "HARD_STOP":
        raise ValueError(
            "eval_fresh_jjk_once ditolak fail-closed: rekalkulasi metrik selection_json.arms menghasilkan HARD_STOP."
        )
    if recomputed["winner"] != sel_winner or recomputed["winner"] != eff_arm:
        raise ValueError(
            f"Mismatch rekalkulasi winner ({recomputed['winner']!r}) vs selection_json.winner ({sel_winner!r}) / --winner-arm ({eff_arm!r})."
        )

    selection_obj = sel_data.get("selection")
    if not isinstance(selection_obj, Mapping):
        raise ValueError("selection_json.selection hilang atau tidak valid.")
    if selection_obj.get("winner") != recomputed["winner"]:
        raise ValueError(
            f"Mismatch selection_json.selection.winner ({selection_obj.get('winner')!r}) vs rekalkulasi ({recomputed['winner']!r})."
        )
    if selection_obj.get("decided_by") != recomputed["decided_by"]:
        raise ValueError(
            f"Mismatch selection_json.selection.decided_by ({selection_obj.get('decided_by')!r}) vs rekalkulasi ({recomputed['decided_by']!r})."
        )
    return dict(sel_data)


def run_eval_fresh_jjk_once(
    *,
    winner_ckpt: Path | str,
    winner_arm: str,
    out_json: Path | str,
    selection_json: Optional[Path | str] = None,
    splits_dir: Optional[Path | str] = None,
    train_fullframe_dir: Optional[Path | str] = None,
    data_root: Optional[Path | str] = None,
    backbone_ckpt: Optional[Path | str] = None,
    device: str = "cpu",
    seed: int = 42,
    n_boot: int = 2000,
    dry_run_mock: bool = False,
    enforce_pinned_quarantine: bool = True,
    _mock_sentinel_registry_dir: Optional[Path | str] = None,
    splits_data: Optional[Mapping[str, Any]] = None,
    png_cache: Optional[Mapping[str, Any]] = None,
    base_model: Optional[Any] = None,
    model_loader_fn: Optional[Callable[..., Tuple[Any, Dict[str, Any]]]] = None,
    decode_fn: Optional[Callable[[str, Mapping[str, Any]], Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    lpips_spatial_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
) -> Dict[str, Any]:
    """Evaluate the single winning arm ONCE on quarantined clean fresh-JJK (32 rows) with hard one-shot sentinel."""
    from scripts.eval_wf32_sterile import get_evaluator_sha256

    if (not dry_run_mock) and (_mock_sentinel_registry_dir is not None):
        raise ValueError("_mock_sentinel_registry_dir hanya diizinkan saat dry_run_mock=True.")

    if dry_run_mock:
        missing_fixtures = [
            name
            for name, val in (
                ("splits_data", splits_data),
                ("png_cache", png_cache),
                ("base_model", base_model),
                ("model_loader_fn", model_loader_fn),
                ("decode_fn", decode_fn),
                ("lpips_spatial_fn", lpips_spatial_fn),
            )
            if val is None
        ]
        if missing_fixtures:
            raise ValueError(
                f"eval_fresh_jjk_once(dry_run_mock=True) mewajibkan seluruh 6 fixture sintetis disuntikkan eksplisit; hilang: {missing_fixtures}"
            )
        forbidden_real_paths = [
            name
            for name, val in (
                ("splits_dir", splits_dir),
                ("train_fullframe_dir", train_fullframe_dir),
                ("data_root", data_root),
                ("backbone_ckpt", backbone_ckpt),
            )
            if val is not None
        ]
        if forbidden_real_paths:
            raise ValueError(
                f"eval_fresh_jjk_once(dry_run_mock=True) menolak path disk riil: {forbidden_real_paths}"
            )

    eff_arm = str(winner_arm or "").strip().lower()
    if eff_arm not in VALID_ARMS:
        raise ValueError(f"--winner-arm wajib salah satu dari {VALID_ARMS}, diterima: {winner_arm!r}")

    ckpt_p = Path(winner_ckpt)
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"Checkpoint winner tidak ditemukan: {ckpt_p}")
    actual_sha = _sha256_file(ckpt_p)

    eval_sha = get_evaluator_sha256()
    scr_sha = _script_sha256()
    _validate_selection_json(
        selection_json,
        eff_arm=eff_arm,
        actual_sha=actual_sha,
        dry_run_mock=bool(dry_run_mock),
        expected_evaluator_sha256=eval_sha,
        expected_script_sha256=scr_sha,
    )

    if not dry_run_mock:
        from scripts.eval_wf32_sterile import SPLITS_DIR, TRAIN_FF_DIR, validate_eval_checkpoint
        from scripts.train_ifnet_anime_v3 import _resolve_and_verify_backbone_ckpt

        if splits_data is None:
            eff_splits_dir = Path(splits_dir) if splits_dir is not None else Path(SPLITS_DIR)
            if not eff_splits_dir.is_dir():
                raise FileNotFoundError(f"Pre-flight gagal: splits_dir tidak ditemukan: {eff_splits_dir}")
        if png_cache is None:
            eff_ff_dir = Path(train_fullframe_dir) if train_fullframe_dir is not None else Path(TRAIN_FF_DIR)
            if not eff_ff_dir.is_dir():
                raise FileNotFoundError(f"Pre-flight gagal: train_fullframe_dir tidak ditemukan: {eff_ff_dir}")
        if base_model is None:
            eff_root = Path(data_root) if data_root is not None else REPO_ROOT
            bb_path = _resolve_and_verify_backbone_ckpt(
                data_root=eff_root,
                backbone_ckpt=Path(backbone_ckpt) if backbone_ckpt is not None else None,
                dry_run_mock=False,
            )
            if bb_path is None or not bb_path.is_file():
                raise FileNotFoundError(
                    f"Pre-flight gagal: backbone checkpoint (flownet.pkl) tidak ditemukan di data_root={eff_root} / backbone_ckpt={backbone_ckpt}."
                )
        if model_loader_fn is None:
            validate_eval_checkpoint(ckpt_p, strict_pregate=False)

    out_p = Path(out_json)
    sel_p_res = Path(selection_json).resolve()  # type: ignore[arg-type]
    sel_file_sha = _sha256_file(sel_p_res)
    ckpt_p_res = ckpt_p.resolve()

    if not dry_run_mock:
        reg_dir = GLOBAL_FRESH_JJK_SENTINEL_DIR.resolve()
    elif _mock_sentinel_registry_dir is not None:
        reg_dir = Path(_mock_sentinel_registry_dir).resolve()
    else:
        reg_dir = (sel_p_res.parent / ".wf36_fresh_jjk_mock_registry").resolve()

    reg_global = reg_dir / "wf36_fresh_jjk_once.global.sentinel"
    reg_sel = reg_dir / f"wf36_fresh_jjk_once.sel_{sel_file_sha[:16]}.sentinel"
    reg_ckpt = reg_dir / f"wf36_fresh_jjk_once.ckpt_{actual_sha[:16]}.sentinel"
    out_sentinel = out_p.resolve().parent / FRESH_JJK_ONCE_SENTINEL_NAME
    sel_sentinel = sel_p_res.parent / f".wf36_fresh_jjk_once.sel_{sel_file_sha[:16]}.sentinel"
    ckpt_sentinel = ckpt_p_res.parent / f".wf36_fresh_jjk_once.ckpt_{actual_sha[:16]}.sentinel"
    sentinels = (reg_global, reg_sel, reg_ckpt, out_sentinel, sel_sentinel, ckpt_sentinel)

    if out_p.exists():
        raise FileExistsError(f"Output eval_fresh_jjk_once sudah ada (write-once): {out_p}")
    for sentinel_p in sentinels:
        if sentinel_p.exists():
            raise FileExistsError(f"Sentinel single-shot eval_fresh_jjk_once sudah ada: {sentinel_p}")

    sentinel_meta = {
        "schema_version": EVAL_WF36_SCHEMA_VERSION,
        "mode": "eval_fresh_jjk_once",
        "evaluator_sha256": eval_sha,
        "script_sha256": scr_sha,
        "selection_json_sha256": sel_file_sha,
        "winner_arm": eff_arm,
        "winner_ckpt_sha256": actual_sha,
        "out_json": str(out_p.resolve()),
        "registry_dir": str(reg_dir),
        "dry_run_mock": bool(dry_run_mock),
    }
    for sentinel_p in sentinels:
        _write_json_exclusive(sentinel_p, sentinel_meta)

    eff_enforce_pinned = True if (splits_data is None or not dry_run_mock) else bool(enforce_pinned_quarantine)
    sp, guard = _resolve_splits_and_guard(splits_dir=splits_dir, splits_data=splits_data)
    jjk_sel = compute_quarantine_and_fresh_jjk_rows(
        sp["train_rows"],
        seed=int(seed),
        target_n=32,
        enforce_pinned_quarantine=eff_enforce_pinned,
    )
    rows = jjk_sel["selected_rows"]

    eff_cache, eff_base, cand_models, eff_lpips, bb_sha, _, lpips_refs = _load_real_models_and_cache(
        rows=rows,
        ckpt_map={eff_arm: ckpt_p},
        device=device,
        dry_run_mock=dry_run_mock,
        data_root=data_root,
        backbone_ckpt=backbone_ckpt,
        train_fullframe_dir=train_fullframe_dir,
        png_cache=png_cache,
        base_model=base_model,
        model_loader_fn=model_loader_fn,
        lpips_spatial_fn=lpips_spatial_fn,
    )
    try:
        _, arms_out = _run_collector_eval(
            subset_name="fresh_jjk_clean32",
            rows=rows,
            guard=guard,
            png_cache=eff_cache,
            base_model=eff_base,
            cand_models=cand_models,
            lpips_spatial_fn=eff_lpips,
            device=device,
            seed=int(seed),
            n_boot=int(n_boot),
            decode_fn=decode_fn,
        )
    finally:
        eff_lpips = None  # type: ignore[assignment]
        eff_base = None
        cand_models.clear()
        _cleanup_eval_resources(lpips_refs=lpips_refs, device=device)
    arm_metrics = arms_out[eff_arm]
    gates_1_to_4, anti_goodhart = evaluate_fresh_jjk_gates_and_anti_goodhart(arm_metrics, winner_arm=eff_arm)

    payload: Dict[str, Any] = {
        "schema_version": EVAL_WF36_SCHEMA_VERSION,
        "mode": "eval_fresh_jjk_once",
        "evaluator_sha256": eval_sha,
        "script_sha256": scr_sha,
        "dry_run_mock": bool(dry_run_mock),
        "seed": int(seed),
        "n_boot": int(n_boot),
        "winner_arm": eff_arm,
        "winner_ckpt": str(ckpt_p),
        "winner_ckpt_sha256": actual_sha,
        "backbone_sha256": bb_sha,
        "n_triplets": len(rows),
        "n_unique_clips": len(jjk_sel["selected_clips"]),
        "quarantine_clip_count": len(jjk_sel["quarantine_clips"]),
        "quarantine_sha256": jjk_sel["quarantine_sha256"],
        "quarantine_verified_pinned": bool(jjk_sel["quarantine_verified_pinned"]),
        "clean_pool_row_count": len(jjk_sel["clean_pool_rows"]),
        "clean_pool_clip_count": len(jjk_sel["clean_pool_clips"]),
        "quarantine_overlap_count": int(jjk_sel["overlap_count"]),
        "dev_unseen_frames_decoded": int(guard.dev_unseen_frames_decoded),
        "dev_unseen_evaluated": int(guard.dev_unseen_evaluated),
        "allowed_frames_decoded": int(guard.allowed_frames_decoded),
        "metrics": arm_metrics,
        "gates_1_to_4": gates_1_to_4,
        "anti_goodhart": anti_goodhart,
        "overall_passed": bool(gates_1_to_4["passed"] and anti_goodhart["passed"]),
        "selected_triplet_ids": [_row_triplet_id(r, i) for i, r in enumerate(rows)],
        "selected_clip_ids": jjk_sel["selected_clips"],
        "quarantine_clips": jjk_sel["quarantine_clips"],
    }
    _write_json_exclusive(out_p, payload)
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="WF #36 companion evaluator: DS ho_fresh32 Arm F vs M selection and single-shot quarantined fresh JJK evaluation."
    )
    ap.add_argument("--mode", required=True, choices=list(VALID_EVAL_MODES))
    ap.add_argument("--arm-f-ckpt", type=str, default=None)
    ap.add_argument("--arm-m-ckpt", type=str, default=None)
    ap.add_argument("--winner-ckpt", type=str, default=None)
    ap.add_argument("--winner-arm", type=str, default=None, choices=list(VALID_ARMS))
    ap.add_argument("--selection-json", type=str, default=None)
    ap.add_argument("--out-json", type=str, required=True)
    ap.add_argument("--splits-dir", type=str, default=None)
    ap.add_argument("--train-fullframe-dir", type=str, default=None)
    ap.add_argument("--data-root", type=str, default=None)
    ap.add_argument("--backbone-ckpt", type=str, default=None)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--dry-run-mock", action="store_true")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.mode == "select_ds_ho_fresh32":
        if args.winner_ckpt is not None or args.winner_arm is not None or args.selection_json is not None:
            raise ValueError(
                "Mode select_ds_ho_fresh32 menolak --winner-ckpt/--winner-arm/--selection-json."
            )
        if not args.arm_f_ckpt or not args.arm_m_ckpt:
            raise ValueError("Mode select_ds_ho_fresh32 mewajibkan --arm-f-ckpt dan --arm-m-ckpt.")
        res = run_select_ds_ho_fresh32(
            arm_f_ckpt=args.arm_f_ckpt,
            arm_m_ckpt=args.arm_m_ckpt,
            out_json=args.out_json,
            splits_dir=args.splits_dir,
            train_fullframe_dir=args.train_fullframe_dir,
            data_root=args.data_root,
            backbone_ckpt=args.backbone_ckpt,
            device=args.device,
            seed=int(args.seed),
            n_boot=int(args.n_boot),
            dry_run_mock=bool(args.dry_run_mock),
        )
        print(json.dumps({"mode": args.mode, "winner": res["winner"]}, indent=2))
        return 0

    if bool(args.dry_run_mock):
        raise ValueError(
            "Mode eval_fresh_jjk_once menolak --dry-run-mock di CLI (jalur mock hanya untuk uji sintetis Python terisolasi)."
        )
    if args.arm_f_ckpt is not None or args.arm_m_ckpt is not None:
        raise ValueError(
            "Mode eval_fresh_jjk_once menolak --arm-f-ckpt/--arm-m-ckpt (hanya boleh 1 winner checkpoint)."
        )
    if not args.winner_ckpt or not args.winner_arm:
        raise ValueError("Mode eval_fresh_jjk_once mewajibkan --winner-ckpt dan --winner-arm.")
    if not args.selection_json:
        raise ValueError("Mode eval_fresh_jjk_once mewajibkan --selection-json.")
    res = run_eval_fresh_jjk_once(
        winner_ckpt=args.winner_ckpt,
        winner_arm=args.winner_arm,
        out_json=args.out_json,
        selection_json=args.selection_json,
        splits_dir=args.splits_dir,
        train_fullframe_dir=args.train_fullframe_dir,
        data_root=args.data_root,
        backbone_ckpt=args.backbone_ckpt,
        device=args.device,
        seed=int(args.seed),
        n_boot=int(args.n_boot),
        dry_run_mock=bool(args.dry_run_mock),
    )
    print(json.dumps({"mode": args.mode, "overall_passed": res["overall_passed"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
