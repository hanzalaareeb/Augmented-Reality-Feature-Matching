# Target Studio for Android

Build the v1.1 preview using the instructions below. Install the resulting APK with ADB, or copy it to your phone and open it. If Android prompts you, allow the file manager that opened the APK to install it. Requires Android 7.0 (API 24) or later on ARM64 or x86‑64.

## Select your own surface

1. Tap **Camera** and grant camera access. Aim the rear camera straight at a flat, detailed surface such as a book cover, label or wood grain. Fill the guide with details on a single plane.
2. Hold the phone steady and tap **Use surface**. When the character appears, move the phone slowly. A plain wall, glare, or a repeating pattern can make the selection ambiguous. If the app asks for more detail, reframe and tap again.
3. If tracking is lost, point back at the selected patch. Tap **Choose another** to replace the target, or **Demos** to return. Frames and the selected patch are processed in memory on the device. Leaving the camera or rotating the phone starts a fresh selection.

## Bundled demos

Select **Chameleon** or **Wave** to change the print. **Pause** freezes the scene and **Resume** continues. Both scenes are synthesized on the device and can run with camera permission denied.

| Readout | Meaning |
|---|---|
| Hybrid FPS | Rate of frames posted to the preview surface over the most recent 30 frame timestamps. Includes tracking, character rendering, presentation and the roughly 30 FPS cap. Pausing shows zero. |
| Process RSS | Current resident memory of the entire app process in MiB, including native allocations. |
| Corner error | Mean Euclidean distance between the estimated and known positions of the four photo corners, in pixels of the 560 × 336 input. A dash indicates no accepted overlay or no measurement yet. |
| Camera FPS and inliers | Camera mode reports the rate of processed preview frames and the number of geometrically consistent points supporting the overlay. A real surface has no ground-truth corners for an error measurement. |

The tracker runs on a dedicated thread. It seeds optical flow with verified XFeat matches and periodically refreshes the estimate. The native renderer uses the estimated pose to project the animated character. Only generation and scoring use the known pose. The stage label identifies acquisition, optical flow, or a lost target. The runtime suspends frame processing in the background.

## Build

Open this directory in Android Studio or use the included Gradle wrapper. The build uses OpenCV 5.1.0 from Maven Central, Android SDK 35, NDK 27.0.12077973, CMake 3.22.1, and a Gradle-compatible JDK (tested with JDK 21). Gradle copies only the two photos, ONNX weights and model license from the shared assets into the APK.

From this directory on Windows:

```powershell
.\gradlew.bat :app:assemblePreview
adb install -r app/build/outputs/apk/preview/app-preview.apk
```

On macOS or Linux, use `./gradlew :app:assemblePreview`. The preview build uses optimized native code and the machine's local Android debug signing key for sideloading. A build signed with another key requires uninstalling the existing preview before installation. Signing keys stay outside the repository.

The [native benchmark](../benchmarks/android/README.md) can replay the same tracker without the UI. Its processing-time measurements exclude display and frame pacing. [Hybrid benchmark results](../benchmarks/results/hybrid-android.md)
