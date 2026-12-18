"""Compare CPU feature trackers on identical frames with known geometry."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from tracking import Detection, find_target, fit_target, photo_corners, sample_scene


WINDOW = "ORB vs XFeat | N: next photo | B: baseline | Space: pause | Q: quit"
SLIDER = "Blur (sigma px)"
ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "xfeat.onnx"
EXAMPLES = {
    "chameleon": ROOT / "legacy code/Proj/Image01.jpg",
    "wave": ROOT / "legacy code/Proj/TargetImage.jpg",
    "train": ROOT / "examples/train.jpg",
    "tunnel": ROOT / "examples/tunnel.jpg",
}
ESTIMATE = (102, 238, 147)
TRUTH = (255, 210, 100)
INK = (236, 237, 239)
DARK = (34, 32, 29)


def load_example(name):
    target = cv2.imread(str(EXAMPLES[name]))
    if target is None:
        raise SystemExit(f"Could not read {EXAMPLES[name]}")
    return target


def enhance(image, clahe):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    contrast = clahe.apply(gray)
    return cv2.addWeighted(contrast, 2, cv2.GaussianBlur(contrast, (0, 0), 2), -1, 0)


@dataclass
class Tracker:
    name: str
    detector: cv2.Feature2D
    matcher: cv2.BFMatcher
    reference: tuple
    clahe: cv2.CLAHE | None
    reference_area: int

    def track(self, frame):
        if self.clahe is None:
            return find_target(frame, self.detector, self.matcher, self.reference)
        points, desc = self.detector.detectAndCompute(enhance(frame, self.clahe), None)
        detection = Detection(points, [], [])
        if desc is None:
            return detection
        ref_points, ref_desc = self.reference
        detection.matches = sorted(self.matcher.match(ref_desc, desc), key=lambda m: m.distance)
        if len(detection.matches) < 12:
            return detection
        fit_target(detection, ref_points, cv2.USAC_MAGSAC, 4)
        if detection.matrix is not None:
            support = np.float32([ref_points[m.queryIdx].pt for m in detection.inliers])
            area = cv2.contourArea(cv2.convexHull(support))
            if area < 0.06 * self.reference_area or len(support) < 0.25 * len(detection.matches):
                detection.matrix = None
        return detection


def make_tracker(target, name):
    preprocess = None
    if name == "ORB":
        detector = cv2.ORB_create(nfeatures=1000, edgeThreshold=15)
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    elif name in ("XFeat baseline", "XFeat tuned"):
        tuned = name == "XFeat tuned"
        detector = cv2.XFeat_create(str(MODEL), maxKeypoints=1000, scoreThreshold=0.03 if tuned else 0.05)
        matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=tuned)
        if tuned:
            preprocess = cv2.createCLAHE(2.5, (6, 6))
    else:
        raise ValueError(f"Unknown tracker {name}")
    image = enhance(target, preprocess) if preprocess is not None else target
    reference = detector.detectAndCompute(image, None)
    if reference[1] is None:
        raise SystemExit(f"{name} could not extract features from the reference photo.")
    return Tracker(name, detector, matcher, reference, preprocess, image.shape[0] * image.shape[1])


def make_trackers(target):
    return [make_tracker(target, name) for name in ("ORB", "XFeat baseline", "XFeat tuned")]


def draw_text(image, text, position, scale=0.55, color=INK):
    cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def corner_error(predicted, truth):
    return float(np.linalg.norm(predicted - truth, axis=1).mean())


def tracker_panel(name, frame, detection, corners, truth, elapsed_ms):
    marked = frame.copy()
    error_text = "Tracking lost"
    for match in detection.inliers:
        point = detection.points[match.trainIdx].pt
        cv2.circle(marked, tuple(np.rint(point).astype(int)), 2, ESTIMATE, -1, cv2.LINE_AA)
    if detection.matrix is not None:
        predicted = cv2.perspectiveTransform(corners[None], detection.matrix)[0]
        error_px = corner_error(predicted, truth)
        error_text = f"{error_px:.2f} px corner error"
        cv2.polylines(marked, [np.rint(predicted).astype(np.int32)], True, ESTIMATE, 2, cv2.LINE_AA)
    for corner in np.rint(truth).astype(int):
        cv2.drawMarker(marked, tuple(corner), TRUTH, cv2.MARKER_CROSS, 15, 2, cv2.LINE_AA)

    panel = cv2.copyMakeBorder(marked, 66, 0, 0, 0, cv2.BORDER_CONSTANT, value=DARK)
    draw_text(panel, name, (14, 27), scale=0.82)
    draw_text(panel, f"{error_text}    {elapsed_ms:.1f} ms/frame    {len(detection.inliers)} inliers",
              (14, 53))
    return panel


def comparison_input(target, phase, blur):
    frame, transform = sample_scene(target, phase)
    if blur:
        frame = cv2.GaussianBlur(frame, (0, 0), sigmaX=blur)
    corners = photo_corners(target)
    truth = cv2.perspectiveTransform(corners[None], transform)[0]
    return frame, corners, truth


def comparison_frame(target, trackers, phase, blur, example):
    frame, corners, truth = comparison_input(target, phase, blur)
    panels = []
    for tracker in trackers:
        start = perf_counter()
        detection = tracker.track(frame)
        elapsed_ms = (perf_counter() - start) * 1000
        panels.append(tracker_panel(tracker.name, frame, detection, corners, truth, elapsed_ms))
    view = cv2.copyMakeBorder(np.hstack(panels), 0, 36, 0, 0, cv2.BORDER_CONSTANT, value=DARK)
    y = view.shape[0] - 11
    draw_text(view, "+  True corners", (14, y), color=TRUTH)
    draw_text(view, "Outline: estimate    Dots: inliers", (210, y), color=ESTIMATE)
    draw_text(view, f"Photo: {example}    Blur: {blur} px", (752, y))
    return view


def run_comparison(example, initial_blur, preview):
    cv2.setNumThreads(2)
    target = load_example(example)
    orb = make_tracker(target, "ORB")
    right = make_tracker(target, "XFeat tuned")
    if preview:
        view = comparison_frame(target, (orb, right), 0.0, initial_blur, example)
        if not cv2.imwrite(str(preview), view):
            raise SystemExit(f"Could not write {preview}")
        print(f"Saved ORB and XFeat comparison to {preview}")
        return

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    try:
        cv2.resizeWindow(WINDOW, 1000, 440)
        cv2.createTrackbar(SLIDER, WINDOW, initial_blur, 12, lambda _: None)
        phase = 0.0
        paused = False
        choices = list(EXAMPLES)
        last_pose = None
        while True:
            blur = cv2.getTrackbarPos(SLIDER, WINDOW)
            if last_pose != (phase, blur):
                cv2.imshow(WINDOW, comparison_frame(target, (orb, right), phase, blur, example))
                last_pose = (phase, blur)
            key = cv2.waitKey(40) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" "):
                paused = not paused
            elif key in (ord("n"), ord("N")):
                example = choices[(choices.index(example) + 1) % len(choices)]
                target = load_example(example)
                orb = make_tracker(target, "ORB")
                right = make_tracker(target, right.name)
                last_pose = None
            elif key in (ord("b"), ord("B")):
                name = "XFeat baseline" if right.name == "XFeat tuned" else "XFeat tuned"
                right = make_tracker(target, name)
                last_pose = None
            if not paused:
                phase += 0.035
    finally:
        cv2.destroyAllWindows()
