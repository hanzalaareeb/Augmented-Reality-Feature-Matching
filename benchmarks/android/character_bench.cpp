#include "character_overlay.hpp"
#include "hybrid_tracker.hpp"
#include <sys/resource.h>

using Clock = std::chrono::steady_clock;
static double ms(Clock::duration time) {
    return std::chrono::duration<double, std::milli>(time).count();
}

int main(int argc, char** argv) try {
    if (argc < 2 || argc > 3 || (std::string(argv[1]) != "hybrid" && std::string(argv[1]) != "xfeat")) {
        std::cerr << "Usage: character_bench hybrid|xfeat [existing-output-dir] < sequence.txt\n";
        return 2;
    }
    setNumThreads(2);
    Mat target = imread("target.png");
    if (target.empty()) return 2;
    TargetDetector detector(target, true);
    HybridTracker hybrid(detector, target.size());
    CharacterOverlay renderer(target.size());
    bool useFlow = std::string(argv[1]) == "hybrid";
    float w = target.cols-1, h = target.rows-1;
    vector<Point2f> corners{{0,0},{w,0},{w,h},{0,h}}, priorResidual;
    int index = 0;
    std::string filename;
    std::cout << "frame,visible,stage,drawn,tracking_ms,overlay_ms,total_ms,corner_error_px,motion_error_px\n";
    while (std::cin >> filename) {
        int visible;
        vector<Point2f> truth(4);
        if (!(std::cin >> visible)) return 2;
        for (auto& p : truth) if (!(std::cin >> p.x >> p.y)) return 2;
        Mat frame = imread(filename);
        if (frame.empty()) return 2;
        if (index == 0) for (int i = 0; i < 4; ++i) detector.track(frame);
        std::string stage;
        auto start = Clock::now();
        Mat matrix = useFlow ? hybrid.track(frame, stage) : detector.track(frame);
        auto tracked = Clock::now();
        if (!useFlow) stage = matrix.empty() ? "lost" : "xfeat";
        Mat output = frame.clone();
        vector<Point2f> predicted;
        bool drawn = false;
        if (!matrix.empty()) {
            perspectiveTransform(corners, predicted, matrix);
            drawn = renderer.draw(output, predicted, .5 + .5 * std::sin(.44 * index));
        }
        auto rendered = Clock::now();
        std::cout << index << ',' << visible << ',' << stage << ',' << drawn << ','
                  << ms(tracked-start) << ',' << ms(rendered-tracked) << ',' << ms(rendered-start) << ',';
        vector<Point2f> residual;
        if (drawn && visible) {
            double error = 0;
            for (int i = 0; i < 4; ++i) {
                residual.push_back(predicted[i]-truth[i]);
                error += norm(residual.back());
            }
            std::cout << error/4;
        }
        std::cout << ',';
        if (!residual.empty() && !priorResidual.empty()) {
            double jitter = 0;
            for (int i=0; i<4; ++i) jitter += norm(residual[i]-priorResidual[i]);
            std::cout << jitter/4;
        }
        std::cout << '\n';
        priorResidual.swap(residual);
        if (argc == 3 && !imwrite(std::string(argv[2]) + "/" + std::to_string(index) + ".jpg", output)) return 2;
        ++index;
    }
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) != 0) return 1;
    std::cerr << "Peak RSS MiB: " << usage.ru_maxrss/1024.0 << '\n';
    return index ? 0 : 2;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
