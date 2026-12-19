#include "android_frame.hpp"
#include "hybrid_tracker.hpp"
#include "character_overlay.hpp"

namespace {
struct SurfaceTarget {
    TargetDetector detector;
    HybridTracker tracker;
    CharacterOverlay avatar;
    vector<Point2f> corners;

    SurfaceTarget(const Mat& patch, const vector<uchar>& model, Size view)
        : detector(patch, true, &model), tracker(detector, patch.size()),
          avatar(patch.size(), {double(std::max(view.width,view.height)),0,(view.width-1)*.5,
                    0,double(std::max(view.width,view.height)),(view.height-1)*.5,0,0,1}, SOLVEPNP_ITERATIVE) {
        float w = patch.cols-1, h = patch.rows-1;
        corners = {{0,0},{w,0},{w,h},{0,h}};
    }
};

struct CameraScene {
    vector<uchar> model;
    std::unique_ptr<SurfaceTarget> target;
    bool rejected = false;
    explicit CameraScene(vector<uchar> weights) : model(std::move(weights)) {}

    // State: 0 aiming, 1 weak patch, 2 detected, 3 optical flow, 4 searching.
    void process(Mat& frame, int action, double* stats, double seconds) {
        int w = frame.cols * 2/3, h = std::min(frame.rows / 2, w * 3/4);
        Rect guide((frame.cols-w)/2,(frame.rows-h)/2,w,h);
        if (action == 2) { target.reset(); rejected = false; }
        std::string stage;
        Mat matrix;
        if (action == 1 && !target) {
            // Verify that the newly captured patch actually matches its selected location.
            rejected = true;
            try {
                auto candidate = std::make_unique<SurfaceTarget>(frame(guide), model, frame.size());
                matrix = candidate->tracker.track(frame, stage);
                if (!matrix.empty()) {
                    vector<Point2f> predicted;
                    perspectiveTransform(candidate->corners, predicted, matrix);
                    double worst = 0;
                    for (size_t i=0; i<4; ++i)
                        worst = std::max(worst, norm(predicted[i] - (candidate->corners[i]+Point2f(guide.tl()))));
                    if (isContourConvex(predicted) && worst < .10 * std::min(w,h)) {
                        candidate->detector.prepareDistanceViews(frame(guide), frame.size());
                        target = std::move(candidate);
                        rejected = false;
                    }
                }
            } catch (const EmptyReference&) { /* Keep the guide available to try again. */ }
        } else if (target) {
            matrix = target->tracker.track(frame, stage);
        }
        stats[0] = 0;
        stats[1] = rejected ? 1 : 0;
        if (!target) {
            rectangle(frame, guide, Scalar(38,38,38), 4, LINE_AA);
            rectangle(frame, guide, Scalar(182,235,153), 2, LINE_AA);
        } else {
            stats[1] = 4;
            if (!matrix.empty()) {
                vector<Point2f> predicted;
                perspectiveTransform(target->corners, predicted, matrix);
                if (target->avatar.draw(frame, predicted, .5+.5*std::sin(5*seconds))) {
                    stats[0] = target->tracker.inlierCount();
                    stats[1] = stage == "flow" ? 3 : 2;
                }
            }
        }
    }
};
}

extern "C" JNIEXPORT jlong JNICALL
Java_dev_artracker_demo_CameraActivity_createLive(JNIEnv* env,jclass,jobject manager) try {
    setNumThreads(2);
    return reinterpret_cast<jlong>(new CameraScene(readAsset(AAssetManager_fromJava(env,manager),"xfeat.onnx")));
} catch (const std::exception& e) {
    env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),e.what()); return 0;
}

extern "C" JNIEXPORT void JNICALL
Java_dev_artracker_demo_CameraActivity_processLive(JNIEnv* env,jclass,jlong handle,jobject bytes,
        jint width,jint height,jint stride,jint rotation,jint outW,jint outH,jobject bitmap,
        jint action,jdouble seconds,jdoubleArray metrics) try {
    auto* data = env->GetDirectBufferAddress(bytes);
    if (!data || width<=0 || height<=0 || stride<width*4 ||
        env->GetDirectBufferCapacity(bytes)<jlong(height-1)*stride+width*4)
        throw std::runtime_error("Unreadable camera frame");
    Mat rgba(height,width,CV_8UC4,data,stride), small, frame;
    bool sideways = rotation==90 || rotation==270;
    resize(rgba,small,sideways ? Size(outH,outW) : Size(outW,outH),0,0,INTER_AREA);
    cvtColor(small,frame,COLOR_RGBA2BGR);
    if (rotation == 90) rotate(frame,frame,ROTATE_90_CLOCKWISE);
    if (rotation == 180) rotate(frame,frame,ROTATE_180);
    if (rotation == 270) rotate(frame,frame,ROTATE_90_COUNTERCLOCKWISE);
    double values[3];
    reinterpret_cast<CameraScene*>(handle)->process(frame,action,values,seconds);
    values[2] = processRss();
    writeBitmap(env,bitmap,frame);
    env->SetDoubleArrayRegion(metrics,0,3,values);
} catch (const std::exception& e) {
    env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),e.what());
}

extern "C" JNIEXPORT void JNICALL
Java_dev_artracker_demo_CameraActivity_releaseLive(JNIEnv*,jclass,jlong handle) {
    delete reinterpret_cast<CameraScene*>(handle);
}
