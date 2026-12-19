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
    struct Reference {
        vector<KeyPoint> points;
        Mat descriptors;
    };
    vector<Reference> views;
    int area;

    TargetDetector(const Mat& target, bool useXfeat, const vector<uchar>* model = nullptr)
        : tuned(useXfeat), matcher(tuned ? NORM_L2 : NORM_HAMMING, tuned), area(target.rows * target.cols) {
        if (tuned) {
            detector = model ? XFeat::create(*model, 1000, 0.03f) : XFeat::create("xfeat.onnx", 1000, 0.03f);
            clahe = createCLAHE(2.5, Size(6, 6));
        } else {
            detector = ORB::create(1000, 1.2f, 8, 15);
        }
        Rect full(0, 0, target.cols, target.rows);
        addView(target, full, full);
        if (views.empty()) throw EmptyReference();
    }

    // Cache the alternative descriptors once. All seeds remain in the coordinates
    // of the original selection so optical flow and the avatar use the same pose.
    void prepareDistanceViews(const Mat& target, Size frameSize) {
        Rect full(0, 0, target.cols, target.rows);
        // XFeat fits each input to a fixed-size network. Preserve a distant
        // patch's footprint by placing it inside a camera-sized canvas.
        Mat distant(frameSize, target.type(), mean(target));
        Size reduced(target.cols / 2, target.rows / 2);
        Rect inset((distant.cols-reduced.width)/2, (distant.rows-reduced.height)/2,
                   reduced.width, reduced.height);
        resize(target, distant(inset), reduced, 0, 0, INTER_AREA);
        addView(distant, inset, full);

        // At close range only part of the selected surface may be visible.
        int x=target.cols/5, y=target.rows/5;
        Rect center(x, y, target.cols-2*x, target.rows-2*y);
        addView(target(center), Rect(Point(), center.size()), center);
    }

private:
    void addView(const Mat& image, Rect patch, Rect original) {
        Reference view;
        vector<KeyPoint> points;
        Mat descriptors;
        detector->detectAndCompute(tuned ? enhance(image, clahe) : image, noArray(), points, descriptors);
        for (int i=0; i<descriptors.rows; ++i) {
            auto key = points[i];
            if (!Rect2f(patch).contains(key.pt)) continue;
            key.pt.x = original.x + (key.pt.x-patch.x+.5f) * (float(original.width)/patch.width) - .5f;
            key.pt.y = original.y + (key.pt.y-patch.y+.5f) * (float(original.height)/patch.height) - .5f;
            view.points.push_back(key);
            view.descriptors.push_back(descriptors.row(i));
        }
        if (!view.points.empty()) views.push_back(std::move(view));
    }

public:
    Mat track(const Mat& image, vector<Point2f>* seedRef = nullptr, vector<Point2f>* seedFrame = nullptr) {
        vector<KeyPoint> points;
        Mat desc;
        detector->detectAndCompute(tuned ? enhance(image, clahe) : image, noArray(), points, desc);
        if (desc.rows < 2) return {};
        // Prefer the full selection, whose points constrain all four corners.
        for (const auto& view : views) {
            Mat pose = matchView(view, points, desc, seedRef, seedFrame);
            if (!pose.empty()) return pose;
        }
        return {};
    }

private:
    Mat matchView(const Reference& view, const vector<KeyPoint>& points, const Mat& desc,
                  vector<Point2f>* seedRef, vector<Point2f>* seedFrame) {
        vector<DMatch> matches;
        if (tuned) {
            matcher.match(view.descriptors, desc, matches);
            std::stable_sort(matches.begin(), matches.end(),
                [](const DMatch& a, const DMatch& b) { return a.distance < b.distance; });
        } else {
            vector<vector<DMatch>> neighbors;
            matcher.knnMatch(view.descriptors, desc, neighbors, 2);
            for (const auto& pair : neighbors)
                if (pair.size() == 2 && pair[0].distance < 0.75 * pair[1].distance)
                    matches.push_back(pair[0]);
        }
        if (matches.size() < (tuned ? 12u : 20u)) return {};
        vector<Point2f> source, dest, support;
        for (const auto& m : matches) {
            source.push_back(view.points[m.queryIdx].pt);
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
