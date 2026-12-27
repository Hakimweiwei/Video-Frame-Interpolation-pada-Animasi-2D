import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
import scripts.config as config


def _balanced_partition(
    group_counts: Dict[str, int],
) -> Tuple[List[str], List[str], List[str]]:
    """
    Partisi deterministik berbasis Series_Group_ID menjadi Train / Val / Test:
    - Jika n_groups >= 9: cari kombinasi optimal (val=3 grup, test=3 grup) dekat target 70/15/15
      sambil meminimalkan dominasi satu grup di dalam Val dan Test.
    - Jika 3 <= n_groups < 9 (subset pilot/smoke-test): cari alokasi seimbang proporsional.
    """
    items = sorted(group_counts.items(), key=lambda x: (-x[1], x[0]))
    n_groups = len(items)
    tot = sum(c for _, c in items)

    if n_groups >= 9:
        k_val, k_test = config.TARGET_SPLIT_GROUP_COUNTS[1], config.TARGET_SPLIT_GROUP_COUNTS[2]
        bands = [(0.12, 0.18), (0.09, 0.22), (0.0, 1.0)]
    else:
        k_val = max(1, round(config.TARGET_SPLIT_RATIOS[1] * n_groups))
        k_test = max(1, round(config.TARGET_SPLIT_RATIOS[2] * n_groups))
        if k_val + k_test >= n_groups:
            k_val = 1
            k_test = 1
        bands = [(0.0, 1.0)]

    best = None
    all_idx = list(range(n_groups))
    for low_r, high_r in bands:
        for te in combinations(all_idx, k_test):
            te_sum = sum(items[i][1] for i in te)
            te_r = te_sum / tot
            if not (low_r <= te_r <= high_r):
                continue
            rem = [i for i in all_idx if i not in te]
            for va in combinations(rem, k_val):
                va_sum = sum(items[i][1] for i in va)
                va_r = va_sum / tot
                if not (low_r <= va_r <= high_r):
                    continue
                tr = [i for i in rem if i not in va]
                if not tr:
                    continue
                te_max = max(items[i][1] for i in te) / max(1, te_sum)
                va_max = max(items[i][1] for i in va) / max(1, va_sum)
                score = abs(te_r - 0.15) + abs(va_r - 0.15) + 0.35 * (te_max + va_max)
                if best is None or score < best[0]:
                    best = (score, tr, va, te)
        if best is not None:
            break

    assert best is not None, "Gagal menemukan partisi Series_Group_ID yang valid!"
    _, tr_i, va_i, te_i = best
    return (
        [items[i][0] for i in tr_i],
        [items[i][0] for i in va_i],
        [items[i][0] for i in te_i],
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def split_dataset(
    force: bool = False,
    pin_train: Optional[List[str]] = None,
    val_groups_fixed: Optional[List[str]] = None,
    test_groups_fixed: Optional[List[str]] = None,
) -> None:
    """Bagi clean_triplets.csv per Series_Group_ID tanpa data leakage dan bekukan split_manifest.json."""
    config.set_seed()
    if config.JSON_SPLIT_MANIFEST.exists() and not force:
        raise RuntimeError(
            f"Split sudah dibekukan di {config.JSON_SPLIT_MANIFEST} untuk mencegah test leakage. "
            f"Gunakan --force jika benar-benar ingin membangun ulang dari nol."
        )

    if not config.CSV_CLEAN_TRIPLETS.exists():
        print("clean_triplets.csv tidak ditemukan.")
        return

    df = pd.read_csv(config.CSV_CLEAN_TRIPLETS, keep_default_na=False)
    if df.empty:
        print("Tidak ada data di clean_triplets.csv.")
        return

    group_counts = df["Series_Group_ID"].value_counts().to_dict()
    n_groups = len(group_counts)

    if n_groups < 3:
        raise ValueError(
            f"Minimal 3 Series_Group_ID unik diperlukan untuk mencegah data leakage "
            f"antar train, val, dan test. Ditemukan {n_groups}: {list(group_counts.keys())}"
        )
    if n_groups < 8:
        print(f"WARNING: Jumlah Series_Group_ID ({n_groups}) < 8 (khusus subset uji atau perlu catatan keterbatasan).")

    pin_train_set = set(pin_train or [])
    known_groups = set(group_counts.keys())
    unknown_pins = (pin_train_set | set(val_groups_fixed or []) | set(test_groups_fixed or [])) - known_groups
    if unknown_pins:
        raise ValueError(f"Series_Group_ID tidak dikenal pada argumen split: {sorted(unknown_pins)}")

    if val_groups_fixed and test_groups_fixed:
        val_groups = sorted(set(val_groups_fixed), key=lambda g: (-group_counts[g], g))
        test_groups = sorted(set(test_groups_fixed), key=lambda g: (-group_counts[g], g))
        if set(val_groups) & set(test_groups):
            raise ValueError("Overlap antara --val-groups dan --test-groups!")
        if pin_train_set & (set(val_groups) | set(test_groups)):
            raise ValueError("Overlap antara --pin-train dengan --val-groups/--test-groups!")
        train_groups = sorted(known_groups - set(val_groups) - set(test_groups), key=lambda g: (-group_counts[g], g))
        split_policy = "a_priori_constrained_group_split"
    elif pin_train_set:
        # Optimasi otomatis pada grup non-pinned sambil mengunci pin_train_set ke Train
        rem_counts = {g: c for g, c in group_counts.items() if g not in pin_train_set}
        tr_rem, val_groups, test_groups = _balanced_partition(rem_counts)
        train_groups = sorted(list(pin_train_set) + tr_rem, key=lambda g: (-group_counts[g], g))
        split_policy = "a_priori_pinned_balanced_partition"
    else:
        train_groups, val_groups, test_groups = _balanced_partition(group_counts)
        split_policy = "auto_balanced_partition"

    df_train = df[df["Series_Group_ID"].isin(train_groups)].copy()
    df_val = df[df["Series_Group_ID"].isin(val_groups)].copy()
    df_test = df[df["Series_Group_ID"].isin(test_groups)].copy()

    # Audit Leakage Otomatis (Blueprint Poin 14.5)
    assert train_groups and val_groups and test_groups, "Split grup gagal!"
    tg, vg, eg = set(df_train["Series_Group_ID"]), set(df_val["Series_Group_ID"]), set(df_test["Series_Group_ID"])
    assert not (tg & vg or tg & eg or vg & eg), "Data Leakage: Series_Group_ID overlap!"

    tc, vc, ec = set(df_train["clip_id"]), set(df_val["clip_id"]), set(df_test["clip_id"])
    assert not (tc & vc or tc & ec or vc & ec), "Data Leakage: clip_id overlap!"

    tt, vt, et = set(df_train["triplet_id"]), set(df_val["triplet_id"]), set(df_test["triplet_id"])
    assert len(tt) == len(df_train) and len(vt) == len(df_val) and len(et) == len(df_test), "Duplikasi triplet_id!"
    assert not (tt & vt or tt & et or vt & et), "Data Leakage: triplet_id overlap!"

    df_train.to_csv(config.CSV_TRAIN_TRIPLETS, index=False)
    df_val.to_csv(config.CSV_VAL_TRIPLETS, index=False)
    df_test.to_csv(config.CSV_TEST_TRIPLETS, index=False)

    total = len(df)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": config.SEED,
        "frozen": True,
        "split_policy": split_policy,
        "pinned_train_groups": sorted(pin_train_set),
        "total_triplets": total,
        "total_groups": n_groups,
        "train": {"groups": train_groups, "triplets": len(df_train), "clips": int(df_train["clip_id"].nunique()), "ratio": round(len(df_train) / total, 4)},
        "val": {"groups": val_groups, "triplets": len(df_val), "clips": int(df_val["clip_id"].nunique()), "ratio": round(len(df_val) / total, 4)},
        "test": {"groups": test_groups, "triplets": len(df_test), "clips": int(df_test["clip_id"].nunique()), "ratio": round(len(df_test) / total, 4)},
        "test_csv_sha256": _sha256_file(config.CSV_TEST_TRIPLETS),
    }
    config.JSON_SPLIT_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("Dataset Split Seimbang Berhasil!")
    print(f"  Train: {len(df_train):,} triplets ({len(df_train) / total * 100:.1f}%) | {len(train_groups)} grup: {train_groups}")
    print(f"  Val  : {len(df_val):,} triplets ({len(df_val) / total * 100:.1f}%) | {len(val_groups)} grup: {val_groups}")
    print(f"  Test : {len(df_test):,} triplets ({len(df_test) / total * 100:.1f}%) | {len(test_groups)} grup: {test_groups}")
    print(f"Manifest beku disimpan di: {config.JSON_SPLIT_MANIFEST}")
    print("Audit Leakage (Series_Group_ID, clip_id, triplet_id): PASS")


def main() -> None:
    parser = argparse.ArgumentParser(description="Balanced Series_Group_ID split dengan freeze manifest anti-leakage")
    parser.add_argument("--force", action="store_true", help="Izinkan menimpa split_manifest.json yang sudah dibekukan.")
    parser.add_argument("--pin-train", nargs="*", default=None, help="Series_Group_ID yang dikunci a priori di Train.")
    parser.add_argument("--val-groups", nargs="*", default=None, help="Opsional: daftar eksplisit Series_Group_ID untuk Val (harus bersama --test-groups).")
    parser.add_argument("--test-groups", nargs="*", default=None, help="Opsional: daftar eksplisit Series_Group_ID untuk Test (harus bersama --val-groups).")
    args = parser.parse_args()
    split_dataset(
        force=args.force,
        pin_train=args.pin_train,
        val_groups_fixed=args.val_groups,
        test_groups_fixed=args.test_groups,
    )


if __name__ == "__main__":
    main()
