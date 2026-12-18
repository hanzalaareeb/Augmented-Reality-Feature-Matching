"""Measure tracking accuracy and latency on identical, independently scored frames."""

import csv
from time import perf_counter

import cv2
import numpy as np

from compare import EXAMPLES, comparison_input, corner_error, load_example, make_trackers


def benchmark(path):
    cv2.setNumThreads(2)
    phases = (np.arange(16) + 0.5) * (2 * np.pi / 16)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("photo", "blur_sigma_px", "pose", "tracker", "corner_error_px", "tracking_ms"))
        for example in EXAMPLES:
            target = load_example(example)
            trackers = make_trackers(target)
            for blur in range(13):
                for pose, phase in enumerate(phases):
                    frame, corners, truth = comparison_input(target, phase, blur)
                    for tracker in trackers:
                        start = perf_counter()
                        detection = tracker.track(frame)
                        ms = (perf_counter() - start) * 1000
                        error = ""
                        if detection.matrix is not None:
                            predicted = cv2.perspectiveTransform(corners[None], detection.matrix)[0]
                            error = f"{corner_error(predicted, truth):.4f}"
                        writer.writerow((example, blur, pose, tracker.name, error, f"{ms:.3f}"))
            print(f"Measured {example}", flush=True)
