#include "hybrid_tracker.hpp"
#include "character_overlay.hpp"
#include "android_frame.hpp"
#include <android/bitmap.h>
#include <jni.h>
#include <unistd.h>
#include <fstream>
#include <memory>

namespace {

struct Scene {
    Mat reference;
    TargetDetector detector;
    HybridTracker tracker;
    CharacterOverlay avatar;
    vector<Point2f> corners;
    vector<Point3f> plane;
    const Matx33d camera{640,0,280, 0,640,168, 0,0,1};
    Mat frame;
    int index = 0;

    Scene(Mat image, const vector<uchar>& weights)
        : reference(image), detector(image, true, &weights), tracker(detector, image.size()), avatar(image.size()) {
        if (image.empty()) throw std::runtime_error("Could not decode target");
        float w = image.cols-1, h = image.rows-1;
        corners = {{0,0},{w,0},{w,h},{0,h}};
        for (auto p : corners) plane.emplace_back((p.x-w/2)*.18f/w, (p.y-h/2)*.18f/w, 0);
    }

    void render(double* metrics) {
        double phase = index * (2 * CV_PI / 150.);
        Vec3d rotation(.18+.09*std::sin(phase), -.23+.16*std::sin(.8*phase), .09*std::sin(phase));
        Vec3d position(.014*std::sin(phase), .01*std::cos(phase), .30+.02*std::sin(.6*phase));
        vector<Point2f> truth;
        projectPoints(plane, rotation, position, camera, noArray(), truth);
        warpPerspective(reference, frame, getPerspectiveTransform(corners, truth),
                        Size(560,336), INTER_LINEAR, BORDER_CONSTANT, Scalar(36,32,30));
        double sigma = 2 + std::pow(std::sin(phase),2);
        GaussianBlur(frame, frame, Size(), sigma);
        std::string stage;
        Mat matrix = tracker.track(frame, stage);
        metrics[0] = -1;
        metrics[1] = 0;
        if (!matrix.empty()) {
            vector<Point2f> predicted;
            perspectiveTransform(corners, predicted, matrix);
            if (avatar.draw(frame, predicted, .5+.5*std::sin(.44*index))) {
                double error = 0;
                for (size_t i=0; i<corners.size(); ++i) error += norm(predicted[i]-truth[i]);
                metrics[0] = error/corners.size();
                metrics[1] = stage == "flow" ? 1 : 2;
            }
        }
        // The synthetic pose is used to generate and score the frame only.
        ++index;
        if (index == 1500) index = 0;
    }
};

void fail(JNIEnv* env, const std::exception& error) {
    env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), error.what());
}
}

extern "C" JNIEXPORT jlong JNICALL
Java_dev_artracker_demo_DemoActivity_openScene(JNIEnv* env, jclass, jobject manager, jint photo) try {
    auto* assets = AAssetManager_fromJava(env, manager);
    if (!assets) throw std::runtime_error("Assets unavailable");
    setNumThreads(2);
    auto image = imdecode(readAsset(assets, photo == 0 ? "chameleon.jpg" : "wave.jpg"), IMREAD_COLOR);
    if (image.empty()) throw std::runtime_error("Could not decode demo image");
    return reinterpret_cast<jlong>(new Scene(image, readAsset(assets,"xfeat.onnx")));
} catch (const std::exception& error) { fail(env,error); return 0; }

extern "C" JNIEXPORT void JNICALL
Java_dev_artracker_demo_DemoActivity_render(JNIEnv* env, jclass, jlong handle, jobject bitmap, jdoubleArray stats) try {
    auto& scene = *reinterpret_cast<Scene*>(handle);
    double values[2];
    scene.render(values);
    writeBitmap(env, bitmap, scene.frame);
    env->SetDoubleArrayRegion(stats,0,2,values);
} catch (const std::exception& error) { fail(env,error); }

extern "C" JNIEXPORT jdouble JNICALL
Java_dev_artracker_demo_DemoActivity_residentMiB(JNIEnv*, jclass) {
    return processRss();
}

extern "C" JNIEXPORT void JNICALL
Java_dev_artracker_demo_DemoActivity_closeScene(JNIEnv*, jclass, jlong handle) {
    delete reinterpret_cast<Scene*>(handle);
}
