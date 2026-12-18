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

from compare import EXAMPLES, comparison_input, corner_error, load_example, make_tracker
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


def export_sequence(folder, example):
    """Write a continuous physical-camera projection; no device inputs are opened."""
    folder.mkdir(parents=True, exist_ok=True)
    target = load_example(example)
    if not cv2.imwrite(str(folder / "target.png"), target):
        raise OSError("Failed to save reference")
    corners = photo_corners(target)
    plane = np.zeros((4, 3), np.float64)
    plane[:, :2] = (corners - corners.mean(axis=0)) * (.18 / (target.shape[1] - 1))
    camera = np.float64([[640, 0, 280], [0, 640, 168], [0, 0, 1]])
    rng = np.random.default_rng(518)
    lines = []
    for index in range(80):
        phase = max(0, index - 11) * .085
        rot = np.float64([.18 + .09*np.sin(phase), -.23 + .16*np.sin(.8*phase), .09*np.sin(phase)])
        pos = np.float64([.014*np.sin(phase), .01*np.cos(phase), .30+.02*np.sin(.6*phase)])
        if index >= 38:
            pos[0] -= .019
        truth, _ = cv2.projectPoints(plane, rot, pos, camera, None)
        truth = np.float32(truth.reshape(4, 2))
        warp = cv2.getPerspectiveTransform(corners, truth)
        frame = cv2.warpPerspective(target, warp, (560, 336), borderValue=(36, 32, 30))
        visible = not 32 <= index < 38
        if not visible:
            frame[:] = (36, 32, 30)
        sigma = 2. + np.sin(phase)**2
        frame = cv2.GaussianBlur(frame, (0, 0), sigma)
        noise = rng.normal(0, 1.2, frame.shape[:2]).astype(np.int16)
        frame = np.clip(frame.astype(np.int16) + noise[:, :, None], 0, 255).astype(np.uint8)
        filename = f"scene-{index:03}.png"
        if not cv2.imwrite(str(folder / filename), frame):
            raise OSError(f"Failed to write {filename}")
        lines.append(" ".join([filename, str(int(visible)), *(f"{v:.7f}" for v in truth.ravel())]))
    (folder / "sequence.txt").write_text("\n".join(lines) + "\n", encoding="ascii")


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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tracker", choices=["ORB", "XFeat tuned"])
    mode.add_argument("--sequence", choices=EXAMPLES, help="export a moving target for the native character benchmark")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    if args.tracker:
        profile(args.folder, args.tracker)
    elif args.sequence:
        export_sequence(args.folder, args.sequence)
    else:
        export_fixtures(args.folder)
