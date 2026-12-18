// Native Android CPU probe. Run from the fixture directory (see README).
#include "native_tracker.hpp"
#include <sys/resource.h>

int main(int argc, char** argv) try {
    if (argc != 2 || (std::string(argv[1]) != "orb" && std::string(argv[1]) != "xfeat")) {
        std::cerr << "Usage: tracker_bench orb|xfeat < poses.txt\n";
        return 2;
    }
    setNumThreads(2);
    Mat target = imread("target.png");
    if (target.empty()) return 2;
    TargetDetector tracker(target, std::string(argv[1]) == "xfeat");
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
