#pragma once
#include <opencv2/features.hpp>
#include <opencv2/geometry/2d.hpp>
#include <opencv2/geometry/3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

using namespace cv;
using std::vector;

static Mat enhance(const Mat& image, const Ptr<CLAHE>& clahe) {
    Mat gray, contrast, low, result;
    cvtColor(image, gray, COLOR_BGR2GRAY);
    clahe->apply(gray, contrast);
    GaussianBlur(contrast, low, Size(), 2);
    addWeighted(contrast, 2, low, -1, 0, result);
    return result;
}

struct EmptyReference : std::runtime_error {
    EmptyReference() : std::runtime_error("No reference features") {}
};

struct TargetDetector {
    bool tuned;
    Ptr<Feature2D> detector;
    Ptr<CLAHE> clahe;
    BFMatcher matcher;
    vector<KeyPoint> reference;
    Mat descriptors;
    int area;

    TargetDetector(const Mat& target, bool useXfeat, const vector<uchar>* model = nullptr)
        : tuned(useXfeat), matcher(tuned ? NORM_L2 : NORM_HAMMING, tuned), area(target.rows * target.cols) {
        if (tuned) {
            detector = model ? XFeat::create(*model, 1000, 0.03f) : XFeat::create("xfeat.onnx", 1000, 0.03f);
            clahe = createCLAHE(2.5, Size(6, 6));
        } else {
            detector = ORB::create(1000, 1.2f, 8, 15);
        }
        detector->detectAndCompute(tuned ? enhance(target, clahe) : target, noArray(), reference, descriptors);
        if (descriptors.empty()) throw EmptyReference();
    }

    Mat track(const Mat& image, vector<Point2f>* seedRef = nullptr, vector<Point2f>* seedFrame = nullptr) {
        vector<KeyPoint> points;
        Mat desc;
        detector->detectAndCompute(tuned ? enhance(image, clahe) : image, noArray(), points, desc);
        if (desc.rows < 2) return {};
        vector<DMatch> matches;
        if (tuned) {
            matcher.match(descriptors, desc, matches);
            std::stable_sort(matches.begin(), matches.end(),
                [](const DMatch& a, const DMatch& b) { return a.distance < b.distance; });
        } else {
            vector<vector<DMatch>> neighbors;
            matcher.knnMatch(descriptors, desc, neighbors, 2);
            for (const auto& pair : neighbors)
                if (pair.size() == 2 && pair[0].distance < 0.75 * pair[1].distance)
                    matches.push_back(pair[0]);
        }
        if (matches.size() < (tuned ? 12u : 20u)) return {};
        vector<Point2f> source, dest, support;
        for (const auto& m : matches) {
            source.push_back(reference[m.queryIdx].pt);
            dest.push_back(points[m.trainIdx].pt);
        }
        Mat mask;
        Mat h = findHomography(source, dest, tuned ? USAC_MAGSAC : RANSAC, tuned ? 4 : 5, mask);
        if (h.empty() || countNonZero(mask) < 12) return {};
        if (tuned) {
            for (size_t i = 0; i < matches.size(); ++i)
                if (mask.ptr<uchar>()[i]) support.push_back(source[i]);
            vector<Point2f> hull;
            convexHull(support, hull);
            if (support.size() < 0.25 * matches.size() || contourArea(hull) < 0.06 * area) return {};
        }
        if (seedRef && seedFrame) {
            seedRef->clear();
            seedFrame->clear();
            for (size_t i = 0; i < matches.size(); ++i) {
                if (mask.ptr<uchar>()[i]) {
                    seedRef->push_back(source[i]);
                    seedFrame->push_back(dest[i]);
                }
            }
        }
        return h;
    }
};
