# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "opencv-python==5.1.0.95", "psutil>=6,<8"]
# ///
"""Create camera-free replay fixtures and profile one desktop tracker per process."""

import argparse
import csv
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import psutil

from compare import comparison_input, corner_error, load_example, make_tracker
from tracking import photo_corners


def export_fixtures(folder):
    folder.mkdir(parents=True, exist_ok=True)
    target = load_example("chameleon")
    if not cv2.imwrite(str(folder / "target.png"), target):
        raise OSError("Failed to save reference")
    lines = []
    for i in range(16):
        frame, _, truth = comparison_input(target, (i + 0.5) * 2 * np.pi / 16, 3)
        name = f"frame-{i:02}.png"
        if not cv2.imwrite(str(folder / name), frame):
            raise OSError(f"Failed to save {name}")
        lines.append(" ".join([name, *(f"{v:.7f}" for v in truth.ravel())]))
    (folder / "poses.txt").write_text("\n".join(lines * 4) + "\n", encoding="ascii")


def profile(folder, name):
    target = cv2.imread(str(folder / "target.png"))
    corners = photo_corners(target)
    tracker = make_tracker(target, name)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("pose", "tracking_ms", "corner_error_px"))
    for i, line in enumerate((folder / "poses.txt").read_text().splitlines()):
        filename, *coords = line.split()
        truth = np.float32(coords).reshape(4, 2)
        frame = cv2.imread(str(folder / filename))
        if i == 0:
            for _ in range(4):
                tracker.track(frame)
        start = perf_counter()
        detection = tracker.track(frame)
        ms = 1000 * (perf_counter() - start)
        error = ""
        if detection.matrix is not None:
            predicted = cv2.perspectiveTransform(corners[None], detection.matrix)[0]
            error = f"{corner_error(predicted, truth):.5f}"
        writer.writerow((i, f"{ms:.5f}", error))
    mem = psutil.Process().memory_info()
    print(f"Final RSS MiB: {mem.rss / 2**20:.2f}", file=sys.stderr)
    if hasattr(mem, "peak_wset"):
        print(f"Peak working set MiB: {mem.peak_wset / 2**20:.2f}", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--tracker", choices=["ORB", "XFeat tuned"])
    args = parser.parse_args()
    cv2.setNumThreads(2)
    if args.tracker:
        profile(args.folder, args.tracker)
    else:
        export_fixtures(args.folder)
