// Native Android CPU probe. Run from the fixture directory (see README).
#include <opencv2/features.hpp>
#include <opencv2/geometry/2d.hpp>
#include <opencv2/geometry/3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <sys/resource.h>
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

struct Tracker {
    bool tuned;
    Ptr<Feature2D> detector;
    Ptr<CLAHE> clahe;
    BFMatcher matcher;
    vector<KeyPoint> reference;
    Mat descriptors;
    int area;

    Tracker(const Mat& target, bool useXfeat)
        : tuned(useXfeat), matcher(tuned ? NORM_L2 : NORM_HAMMING, tuned), area(target.rows * target.cols) {
        if (tuned) {
            detector = XFeat::create("xfeat.onnx", 1000, 0.03f);
            clahe = createCLAHE(2.5, Size(6, 6));
        } else {
            detector = ORB::create(1000, 1.2f, 8, 15);
        }
        detector->detectAndCompute(tuned ? enhance(target, clahe) : target, noArray(), reference, descriptors);
        if (descriptors.empty()) throw std::runtime_error("No reference features");
    }

    Mat track(const Mat& image) {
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
        return h;
    }
};

int main(int argc, char** argv) try {
    if (argc != 2 || (std::string(argv[1]) != "orb" && std::string(argv[1]) != "xfeat")) {
        std::cerr << "Usage: tracker_bench orb|xfeat < poses.txt\n";
        return 2;
    }
    setNumThreads(2);
    Mat target = imread("target.png");
    if (target.empty()) return 2;
    Tracker tracker(target, std::string(argv[1]) == "xfeat");
    float w = target.cols - 1, h = target.rows - 1;
    vector<Point2f> corners{{0,0}, {w,0}, {w,h}, {0,h}};
    std::string file;
    int pose = 0;
    std::cout << "pose,tracking_ms,corner_error_px\n";
    while (std::cin >> file) {
        vector<Point2f> truth(4);
        for (auto& point : truth)
            if (!(std::cin >> point.x >> point.y)) return 2;
        Mat frame = imread(file);
        if (frame.empty()) return 2;
        if (pose == 0) for (int i = 0; i < 4; ++i) tracker.track(frame);
        auto start = std::chrono::steady_clock::now();
        Mat matrix = tracker.track(frame);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count();
        std::cout << pose++ << ',' << ms << ',';
        if (!matrix.empty()) {
            vector<Point2f> predicted;
            perspectiveTransform(corners, predicted, matrix);
            double error = 0;
            for (size_t i = 0; i < corners.size(); ++i) error += norm(predicted[i] - truth[i]);
            std::cout << error / corners.size();
        }
        std::cout << '\n';
    }
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0)
        std::cerr << "peak RSS MiB: " << usage.ru_maxrss / 1024.0 << '\n';
    return pose ? 0 : 2;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
