#pragma once
#include "native_tracker.hpp"
#include <opencv2/video/tracking.hpp>

// Maintain reference-image coordinates across frames so that we never compose
// a long chain of frame-to-frame homographies.
class HybridTracker {
    TargetDetector& detector;
    Size referenceSize;
    Mat previousGray;
    vector<Point2f> reference, previous;
    unsigned flowAge = 0;

    Mat follow(const Mat& gray) {
        vector<Point2f> next, back, src, dst;
        vector<uchar> forwardOk, backwardOk;
        vector<float> error, backError;
        calcOpticalFlowPyrLK(previousGray, gray, previous, next, forwardOk, error);
        calcOpticalFlowPyrLK(gray, previousGray, next, back, backwardOk, backError);
        for (size_t i = 0; i < previous.size(); ++i) {
            if (forwardOk[i] && backwardOk[i] && error[i] <= 18 &&
                norm(back[i] - previous[i]) <= 1.0 && Rect(0, 0, gray.cols, gray.rows).contains(next[i])) {
                src.push_back(reference[i]);
                dst.push_back(next[i]);
            }
        }
        if (src.size() < 12 || src.size() < previous.size() * 0.45) return {};
        Mat mask;
        Mat h = findHomography(src, dst, USAC_MAGSAC, 3, mask);
        if (h.empty() || countNonZero(mask) < 12 || countNonZero(mask) < 0.65 * src.size()) return {};
        vector<Point2f> keptRef, keptFrame, hull;
        for (size_t i = 0; i < src.size(); ++i) {
            if (mask.ptr<uchar>()[i]) {
                keptRef.push_back(src[i]);
                keptFrame.push_back(dst[i]);
            }
        }
        convexHull(keptRef, hull);
        if (contourArea(hull) < 0.06 * referenceSize.area()) return {};
        reference.swap(keptRef);
        previous.swap(keptFrame);
        return h;
    }

public:
    HybridTracker(TargetDetector& xfeat, Size size) : detector(xfeat), referenceSize(size) {}

    size_t inlierCount() const { return previous.size(); }

    Mat track(const Mat& frame, std::string& stage) {
        Mat gray, h;
        cvtColor(frame, gray, COLOR_BGR2GRAY);
        if (!previous.empty() && flowAge < 15 && gray.size() == previousGray.size()) {
            h = follow(gray);
        }
        if (!h.empty()) {
            ++flowAge;
            stage = "flow";
        } else {
            previous.clear();
            reference.clear();
            flowAge = 0;
            h = detector.track(frame, &reference, &previous);
            stage = h.empty() ? "lost" : "xfeat";
        }
        previousGray = gray;
        return h;
    }
};
