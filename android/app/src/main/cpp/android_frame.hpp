#pragma once
#include "native_tracker.hpp"
#include <android/asset_manager_jni.h>
#include <android/bitmap.h>
#include <memory>
#include <unistd.h>
#include <fstream>

inline vector<uchar> readAsset(AAssetManager* assets, const char* name) {
    std::unique_ptr<AAsset, decltype(&AAsset_close)> file(
        AAssetManager_open(assets, name, AASSET_MODE_BUFFER), AAsset_close);
    if (!file) throw std::runtime_error(std::string("Missing asset: ") + name);
    const auto* bytes = static_cast<const uchar*>(AAsset_getBuffer(file.get()));
    if (!bytes) throw std::runtime_error("Could not read bundled asset");
    return {bytes, bytes + AAsset_getLength(file.get())};
}

inline void writeBitmap(JNIEnv* env, jobject bitmap, const Mat& frame) {
    AndroidBitmapInfo info{};
    void* pixels = nullptr;
    if (AndroidBitmap_getInfo(env, bitmap, &info) != ANDROID_BITMAP_RESULT_SUCCESS ||
        info.format != ANDROID_BITMAP_FORMAT_RGBA_8888 || info.width != static_cast<uint32_t>(frame.cols) || info.height != static_cast<uint32_t>(frame.rows) ||
        AndroidBitmap_lockPixels(env, bitmap, &pixels) != ANDROID_BITMAP_RESULT_SUCCESS)
        throw std::runtime_error("Frame buffer unavailable");
    try {
        Mat rgba(frame.size(),CV_8UC4,pixels,info.stride);
        cvtColor(frame, rgba, COLOR_BGR2RGBA);
    } catch (...) {
        AndroidBitmap_unlockPixels(env,bitmap);
        throw;
    }
    AndroidBitmap_unlockPixels(env,bitmap);
}

inline double processRss() {
    long pages, resident;
    std::ifstream status("/proc/self/statm");
    return status >> pages >> resident ? resident * double(sysconf(_SC_PAGESIZE)) / 1048576. : -1.;
}
