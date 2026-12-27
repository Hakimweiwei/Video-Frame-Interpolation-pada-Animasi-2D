"""Measure frame differences in an 08f five-panel MP4 using CPU decoding."""

import argparse
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np


ARMS = ("pretrained", "ft_nobg", "ft_fullbg", "ft_char_weighted")


def split_panels(frame):
    if frame.shape != (720, 1920, 3):
        raise ValueError("Expected the 08f five-panel layout (1920x720).")
    # Crop off text and give its compression blocks some clearance.
    return tuple(
        frame[row * 360 + 48:(row + 1) * 360, col * 640:(col + 1) * 640]
        for row, col in ((0, 0), (0, 1), (0, 2), (1, 0), (1, 1))
    )


def panel_mae(left, right):
    return cv2.norm(left, right, cv2.NORM_L1) / left.size


def tile_mae(left, right):
    """Return one MAE per 32x32 tile, including partial edge tiles."""
    diff = cv2.absdiff(left, right).sum(axis=2, dtype=np.int32)
    height, width = diff.shape
    y_starts = np.arange(0, height, 32)
    x_starts = np.arange(0, width, 32)
    sums = np.add.reduceat(np.add.reduceat(diff, y_starts, axis=0), x_starts, axis=1)
    counts = np.outer(np.diff(np.r_[y_starts, height]), np.diff(np.r_[x_starts, width]))
    return (sums / (3 * counts)).ravel()


def measure(render, multi, difference=panel_mae):
    capture = cv2.VideoCapture(str(render))
    groups = []
    interval = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            interval.append(split_panels(frame))
            if len(interval) != multi + 1:
                continue
            source_mae = difference(interval[0][0], interval[-1][0])
            hold_mae = [
                difference(a[0], b[0]) for a, b in pairwise(interval[:-1])
            ]
            model_mae = [
                [difference(a[panel], b[panel]) for a, b in pairwise(interval)]
                for panel in range(1, len(ARMS) + 1)
            ]
            groups.append((source_mae, hold_mae, model_mae))
            interval = interval[-1:]
    finally:
        capture.release()
    if not groups:
        raise ValueError("No complete source interval could be decoded.")
    return groups, len(interval) - 1


def midpoint_tile_summary(source, hold, steps):
    threshold = np.percentile(hold, 99, axis=(0, 1))
    active = source > threshold
    counts = active.sum(axis=1)
    moving = counts >= 3
    summary = {
        "held": int((counts == 0).sum()),
        "ambiguous": int(((counts > 0) & ~moving).sum()),
        "moving": int(moving.sum()),
    }
    if summary["moving"]:
        # Reuse the Original-derived mask for every model and step in an interval.
        scores = np.stack([
            model_steps[..., mask].mean(axis=-1)
            for model_steps, mask in zip(steps[moving], active[moving])
        ])
        deltas = scores[:, 1:] - scores[:, :1]
        toward_midpoint = ((deltas[:, :, (0, 3)] > 0).all(axis=-1)
                           & (deltas[:, :, (1, 2)] < 0).all(axis=-1))
        summary["deltas"] = np.median(deltas, axis=0)
        summary["matching"] = toward_midpoint.sum(axis=0)
    return summary


def report_midpoint_tiles(groups):
    source, hold, steps = (np.asarray(values) for values in zip(*groups))
    summary = midpoint_tile_summary(source, hold, steps)
    print("Source intervals by active tiles (32x32, Original hold p99 per tile): "
          f"0 = {summary['held']}, 1-2 = {summary['ambiguous']}, >=3 = {summary['moving']}")
    if summary["moving"]:
        print("Median paired step MAE delta vs pretrained (outer / inner / inner / outer):")
        for arm, deltas, matching in zip(ARMS[1:], summary["deltas"], summary["matching"]):
            values = " / ".join(f"{v:+.3f}" for v in deltas)
            print(f"{arm:16} {values} | both outer up and both inner down: "
                  f"{matching}/{summary['moving']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("render", type=Path)
    parser.add_argument("--multi", type=int, required=True, help="Interpolation factor used for render.")
    parser.add_argument("--tiles", action="store_true", help="Check midpoint spacing in a 4x render.")
    parser.add_argument(
        "--min-source-mae", type=float, default=2.0,
        help="Minimum Original A-to-B MAE for the moving subset (default 2.0/255).",
    )
    args = parser.parse_args()
    if args.multi < 3 or not np.isfinite(args.min_source_mae) or args.min_source_mae <= 0:
        parser.error("Require --multi >= 3 and a positive finite --min-source-mae.")
    if args.tiles and args.multi != 4:
        parser.error("--tiles expects --multi 4 to include a midpoint and two outer predictions.")
    try:
        difference = tile_mae if args.tiles else panel_mae
        groups, trailing = measure(args.render, args.multi, difference)
    except (ValueError, cv2.error) as exc:
        parser.error(str(exc))

    print(f"{args.render.name} | {args.multi}x | {len(groups)} complete source intervals")
    if args.tiles:
        print(f"Trailing slots ignored = {trailing}")
        report_midpoint_tiles(groups)
        return

    hold = [value for _, steps, _ in groups for value in steps]
    noise_p95 = float(np.percentile(hold, 95))
    moving = [(source, models) for source, _, models in groups if source >= args.min_source_mae]
    print(f"Original hold MAE p95 = {noise_p95:.3f}/255 | trailing slots ignored = {trailing}")
    print(f"Source MAE >= {args.min_source_mae:g}/255: {len(moving)}/{len(groups)} intervals")
    if not moving:
        print("No intervals reach the source-change threshold.")
        return

    source = np.array([row[0] for row in moving])
    models = np.array([row[1] for row in moving])
    for arm, steps in zip(ARMS, models.transpose(1, 0, 2)):
        internal = steps[:, 1:-1]
        step_medians = " / ".join(f"{v:.3f}" for v in np.median(steps, axis=0))
        ratio = np.median(internal / source[:, None])
        near_hold = np.any(internal <= noise_p95, axis=1).sum()
        print(
            f"{arm:16} step MAE medians = {step_medians} | "
            f"internal/source median = {ratio:.3f} | "
            f"any internal step <= hold p95: {near_hold}/{len(moving)} intervals"
        )


if __name__ == "__main__":
    main()
