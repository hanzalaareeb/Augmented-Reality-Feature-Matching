"""Frame simulation and feature-based target detection shared by the AR views."""

from dataclasses import dataclass
from math import cos, sin

import cv2
import numpy as np


def photo_corners(target):
    h, w = target.shape[:2]
    return np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])


def sample_scene(target, phase=0.0):
    """Simulate a slightly tilted print so the demo also works without a camera."""
    h, w = target.shape[:2]
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    tilted = np.float32([[60, 66], [490, 36], [512, 279], [83, 300]])
    tilted[:, 0] += 24 * sin(phase) + np.float32([-16, 16, 12, -12]) * sin(2 * phase)
    tilted[:, 1] += np.float32([16, -12, -16, 12]) * (1 - cos(phase))
    transform = cv2.getPerspectiveTransform(corners, tilted)
    frame = cv2.warpPerspective(target, transform, (560, 336), borderValue=(38, 34, 31))
    return frame, transform


def sample_frame(target, phase=0.0):
    return sample_scene(target, phase)[0]


@dataclass
class Detection:
    points: tuple
    matches: list
    inliers: list
    matrix: np.ndarray | None = None


def find_target(frame, detector, matcher, reference):
    points, descriptors = reference
    frame_points, frame_descriptors = detector.detectAndCompute(frame, None)
    detection = Detection(frame_points, [], [])
    if frame_descriptors is None or len(frame_descriptors) < 2:
        return detection
    pairs = matcher.knnMatch(descriptors, frame_descriptors, k=2)
    good = [a for a, b in pairs if a.distance < 0.75 * b.distance]
    detection.matches = good
    if len(good) < 20:
        return detection
    return fit_target(detection, points, cv2.RANSAC, 5)


def fit_target(detection, reference_points, method, tolerance):
    matches = detection.matches
    src = np.float32([reference_points[m.queryIdx].pt for m in matches])
    dst = np.float32([detection.points[m.trainIdx].pt for m in matches])
    matrix, inliers = cv2.findHomography(src, dst, method, tolerance)
    if matrix is not None:
        detection.inliers = [m for m, keep in zip(matches, inliers.ravel()) if keep]
        if len(detection.inliers) >= 12:
            detection.matrix = matrix
    return detection
