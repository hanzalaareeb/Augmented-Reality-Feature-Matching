# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "opencv-python==5.1.0.95"]
# ///
"""Silent, camera-free 3D pose and lip-sync feasibility demo."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from compare import load_example, make_tracker
from tracking import photo_corners


def render_head(frame, camera, rotation, translation, mouth):
    def project(points):
        pixels, _ = cv2.projectPoints(np.float64(points), rotation, translation, camera, None)
        return np.int32(np.rint(pixels.reshape(-1, 2)))

    # An original beveled robot head. Coordinates are metres in the print's frame.
    face = np.float64([[-.032, -.029], [.032, -.029], [.040, -.021], [.040, .018],
                       [.030, .027], [-.030, .027], [-.040, .018], [-.040, -.021]])
    def layer(z):
        return np.column_stack((face, np.full(len(face), z)))

    back, front = layer(-.006), layer(-.025)
    view_rotation, _ = cv2.Rodrigues(rotation)
    sides = [np.array([back[i-1], back[i], front[i], front[i-1]]) for i in range(len(face))]
    for side in sorted(sides, key=lambda poly: (poly @ view_rotation.T)[:, 2].mean(), reverse=True):
        cv2.fillConvexPoly(frame, project(side), (88, 74, 51), cv2.LINE_AA)
    cv2.fillConvexPoly(frame, project(front), (59, 48, 36), cv2.LINE_AA)
    cv2.polylines(frame, [project(front)], True, (209, 215, 166), 2, cv2.LINE_AA)
    for x in (-.018, .018):
        eye = [[x-.005, -.010, -.025], [x+.005, -.010, -.025],
               [x+.005, -.005, -.025], [x-.005, -.005, -.025]]
        cv2.fillConvexPoly(frame, project(eye), (173, 237, 161), cv2.LINE_AA)
    opening = .001 + .006 * mouth
    lips = [[-.012, .010-opening, -.025], [.012, .010-opening, -.025],
            [.012, .010+opening, -.025], [-.012, .010+opening, -.025]]
    cv2.fillConvexPoly(frame, project(lips), (132, 184, 251), cv2.LINE_AA)


def preview(path):
    cv2.setNumThreads(2)
    target = load_example("wave")
    h, w = target.shape[:2]
    corners = photo_corners(target)
    # Known virtual camera and 18 cm print; all tracking uses only the rendered pixels.
    plane = np.zeros((4, 3), np.float64)
    plane[:, :2] = (corners - [(w - 1) / 2, (h - 1) / 2]) * (.18 / (w - 1))
    camera = np.float64([[640, 0, 280], [0, 640, 168], [0, 0, 1]])
    generated, _ = cv2.projectPoints(plane, np.float64([.27, -.38, -.08]),
                                      np.float64([0, 0, .29]), camera, None)
    transform = cv2.getPerspectiveTransform(corners, np.float32(generated.reshape(4, 2)))
    frame = cv2.warpPerspective(target, transform, (560, 336), borderValue=(36, 32, 30))
    frame = cv2.GaussianBlur(frame, (0, 0), 2)
    detection = make_tracker(target, "XFeat tuned").track(frame)
    if detection.matrix is None:
        raise RuntimeError("XFeat lost the reference print")
    estimated = cv2.perspectiveTransform(corners[None], detection.matrix)[0]
    ok, rotation, translation = cv2.solvePnP(plane, estimated, camera, None, flags=cv2.SOLVEPNP_IPPE)
    if not ok or translation[2, 0] <= 0:
        raise RuntimeError("Could not recover a visible planar pose")

    tone = .55 * np.sin(2 * np.pi * 160 * np.arange(480) / 24000)
    panels = []
    for label, pcm in (("Silent", np.zeros_like(tone)), ("Synthetic voice envelope", tone)):
        panel = frame.copy()
        render_head(panel, camera, rotation, translation, min(1., 2.5 * np.sqrt(np.mean(pcm**2))))
        cv2.putText(panel, label, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, .64, (235, 235, 235), 1, cv2.LINE_AA)
        panels.append(panel)
    if not cv2.imwrite(str(path), np.hstack(panels)):
        raise OSError(f"Could not write {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    preview(parser.parse_args().output)
