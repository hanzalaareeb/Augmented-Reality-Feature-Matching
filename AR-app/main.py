# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "opencv-python==5.1.0.95"]
# ///
"""Run the ORB video overlay demo from legacy code/Proj/lab01.py."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from compare import EXAMPLES, run_comparison
from tracking import find_target, photo_corners, sample_frame

ASSETS = Path(__file__).resolve().parent / "legacy code" / "Proj"
WINDOW = "AR feature matching  |  Input and overlay  |  Q to quit"


def matching_view(target, reference_points, frame, detection, result):
    green = (100, 245, 125)
    h, w = frame.shape[:2]
    features = cv2.drawKeypoints(frame, detection.points, None, color=(0, 215, 255))
    outline = frame.copy()
    if detection.matrix is not None:
        corners = photo_corners(target)
        contour = cv2.perspectiveTransform(corners[None], detection.matrix)
        cv2.polylines(outline, np.int32(contour), True, green, 3, cv2.LINE_AA)

    # Fit both images in one panel and map the original keypoints to those views.
    links = np.full_like(frame, 28)
    def thumbnail(img, left, width):
        ih, iw = img.shape[:2]
        scale = min(width / iw, h / ih)
        size = (max(1, round(iw * scale)), max(1, round(ih * scale)))
        x = left + (width - size[0]) // 2
        y = (h - size[1]) // 2
        links[y:y+size[1], x:x+size[0]] = cv2.resize(img, size)
        return lambda point: (round(x + point[0] * scale), round(y + point[1] * scale))

    target_xy = thumbnail(target, 0, w // 2)
    frame_xy = thumbnail(frame, w // 2, w - w // 2)
    for m in sorted(detection.inliers, key=lambda m: m.distance)[:24]:
        a = target_xy(reference_points[m.queryIdx].pt)
        b = frame_xy(detection.points[m.trainIdx].pt)
        cv2.line(links, a, b, green, 1, cv2.LINE_AA)
        for p in (a, b):
            cv2.circle(links, p, 2, green, -1)

    def panel(img, title):
        canvas = cv2.copyMakeBorder(img, 30, 0, 0, 0, cv2.BORDER_CONSTANT, value=(32, 32, 32))
        cv2.putText(canvas, title, (9, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                    (235, 235, 235), 1, cv2.LINE_AA)
        return canvas

    counts = f"{len(detection.matches)} matches | {len(detection.inliers)} inliers"
    status = "Target outline" if detection.matrix is not None else "Looking for target"
    return np.vstack((
        np.hstack((panel(features, f"ORB | {len(detection.points)} keypoints"),
                   panel(links, counts))),
        np.hstack((panel(outline, status), panel(result, "Video overlay"))),
    ))


def overlay(frame, video, matrix, target_size):
    ok, clip = video.read()
    if not ok:
        video.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, clip = video.read()
    if not ok:
        raise SystemExit("Could not decode the chameleon video.")
    clip = cv2.resize(clip, target_size)
    return cv2.warpPerspective(
        clip,
        matrix,
        frame.shape[1::-1],
        dst=frame.copy(),
        borderMode=cv2.BORDER_TRANSPARENT,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--camera", type=int, help="use a webcam, starting with index 0")
    mode.add_argument("--preview", type=Path, help="save one demo frame and exit")
    view_mode = parser.add_mutually_exclusive_group()
    view_mode.add_argument("--compare", action="store_true", help="compare ORB and XFeat on a moving photo")
    view_mode.add_argument("--inspect", action="store_true", help="show keypoints, matches, outline and overlay")
    view_mode.add_argument("--benchmark", type=Path, metavar="CSV", help="measure all comparison trackers on bundled examples and save per-frame results")
    parser.add_argument("--example", choices=EXAMPLES, help="initial photo for --compare")
    parser.add_argument("--blur", type=int, choices=range(13), metavar="0..12",
                        help="initial Gaussian blur sigma in pixels for --compare")
    args = parser.parse_args()
    if (args.compare or args.benchmark) and args.camera is not None:
        parser.error("comparison and benchmark modes use bundled photos and cannot take --camera")
    if args.example and not args.compare:
        parser.error("--example requires --compare")
    if args.blur is not None and not args.compare:
        parser.error("--blur requires --compare")

    if args.benchmark:
        if args.preview:
            parser.error("--benchmark writes a CSV and cannot take --preview")
        from benchmark_compare import benchmark
        benchmark(args.benchmark)
        return
    if args.compare:
        run_comparison(args.example or "chameleon", args.blur or 0, args.preview)
        return

    target_path = ASSETS / "Image01.jpg"
    target = cv2.imread(str(target_path))
    if target is None:
        raise SystemExit(f"Could not read {target_path}")
    orb = cv2.ORB_create(nfeatures=1000, edgeThreshold=15)
    reference = orb.detectAndCompute(target, None)
    if reference[1] is None:
        raise SystemExit(f"No features found in {target_path}")
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    video_path = ASSETS / "chameleonspedup.mp4"
    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        raise SystemExit(f"Could not open {video_path}")
    camera = None
    try:
        if args.camera is None and not args.inspect:
            frame = sample_frame(target)
            detection = find_target(frame, orb, matcher, reference)
            if detection.matrix is None:
                raise SystemExit("Could not match the sample image.")
        elif args.camera is not None:
            print(f"Show the camera a copy of {target_path}")
            camera = cv2.VideoCapture(args.camera)

        phase = 0.0
        window = "AR feature matching | Space to pause | Q to quit" if args.inspect else WINDOW
        if args.inspect and not args.preview:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window, 800, 523)
        while True:
            if camera is not None:
                ok, frame = camera.read()
                if not ok:
                    raise SystemExit(
                        f"Cannot read camera {args.camera}. Check camera permissions "
                        "or run without --camera for the sample."
                    )
                if frame.shape[1] > 640:
                    frame = cv2.resize(
                        frame, (640, round(frame.shape[0] * 640 / frame.shape[1]))
                    )

            elif args.inspect:
                frame = sample_frame(target, phase)
                phase += 0.035

            if camera is not None or args.inspect:
                detection = find_target(frame, orb, matcher, reference)

            if detection.matrix is None:
                result = frame.copy()
                cv2.putText(
                    result,
                    "Looking for Image01.jpg",
                    (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 220, 255),
                    2,
                )
            else:
                result = overlay(frame, video, detection.matrix, target.shape[1::-1])
            if args.inspect:
                view = matching_view(target, reference[0], frame, detection, result)
            else:
                view = np.hstack((frame, result))
            if args.preview:
                if not cv2.imwrite(str(args.preview), view):
                    raise SystemExit(f"Could not write {args.preview}")
                print(f"Matched the sample and saved {args.preview}")
                return

            cv2.imshow(window, view)
            key = cv2.waitKey(30) & 0xFF
            if args.inspect and key == ord(" "):
                while cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1:
                    key = cv2.waitKey(60) & 0xFF
                    if key in (ord(" "), ord("q"), ord("Q"), 27):
                        break
            if key in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if camera is not None:
            camera.release()
        video.release()
        if not args.preview:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
