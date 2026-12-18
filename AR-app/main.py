# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.1.2", "opencv-python==4.10.0.84"]
# ///
"""Run the ORB video overlay demo from legacy code/Proj/lab01.py."""

import argparse
from pathlib import Path

import cv2
import numpy as np

ASSETS = Path(__file__).resolve().parent / "legacy code" / "Proj"
WINDOW = "AR feature matching  |  Input and overlay  |  Q to quit"


def sample_frame(target):
    """Simulate a slightly tilted print so the demo also works without a camera."""
    h, w = target.shape[:2]
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    tilted = np.float32([[60, 66], [490, 36], [512, 279], [83, 300]])
    transform = cv2.getPerspectiveTransform(corners, tilted)
    return cv2.warpPerspective(target, transform, (560, 336), borderValue=(38, 34, 31))


def find_target(frame, orb, matcher, reference):
    points, descriptors = reference
    frame_points, frame_descriptors = orb.detectAndCompute(frame, None)
    if frame_descriptors is None or len(frame_descriptors) < 2:
        return None
    pairs = matcher.knnMatch(descriptors, frame_descriptors, k=2)
    good = [a for a, b in pairs if a.distance < 0.75 * b.distance]
    if len(good) < 20:
        return None
    src = np.float32([points[m.queryIdx].pt for m in good])
    dst = np.float32([frame_points[m.trainIdx].pt for m in good])
    matrix, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 5)
    if matrix is None or inliers.sum() < 12:
        return None
    return matrix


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
    args = parser.parse_args()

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
        if args.camera is None:
            frame = sample_frame(target)
            matrix = find_target(frame, orb, matcher, reference)
            if matrix is None:
                raise SystemExit("Could not match the sample image.")
        else:
            print(f"Show the camera a copy of {target_path}")
            camera = cv2.VideoCapture(args.camera)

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

                matrix = find_target(frame, orb, matcher, reference)

            if matrix is None:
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
                result = overlay(frame, video, matrix, target.shape[1::-1])
            view = np.hstack((frame, result))
            if args.preview:
                if not cv2.imwrite(str(args.preview), view):
                    raise SystemExit(f"Could not write {args.preview}")
                print(f"Matched the sample and saved {args.preview}")
                return

            cv2.imshow(WINDOW, view)
            if cv2.waitKey(30) & 0xFF in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if camera is not None:
            camera.release()
        video.release()
        if not args.preview:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
