# Target Studio for Android

Build the v1.2 preview using the instructions below. Install the resulting APK with ADB, or copy it to your phone and open it. If Android prompts you, allow the file manager that opened the APK to install it. Requires Android 7.0 (API 24) or later on ARM64 or x86‑64.

## Select your own surface

1. Tap **Camera** and grant camera access. Aim the rear camera straight at a flat, detailed surface such as a book cover, label or wood grain. Fill the guide with details on a single plane.
2. Hold the phone steady and tap **Use surface**. When the character appears, move the phone slowly. A plain wall, glare, or a repeating pattern can make the selection ambiguous. If the app asks for more detail, reframe and tap again.
3. If tracking is lost, point back at the selected patch. Tap **Choose another** to replace the target, or **Demos** to return. Frames and the selected patch are processed in memory on the device. Leaving the camera or rotating the phone starts a fresh selection.

The camera tracker saves XFeat descriptors at three sizes in memory when you select a patch. During reacquisition it extracts features once from the incoming frame and checks the cached sizes as needed. The character, tracking stage and inlier count are drawn together on each preview frame.

### Distance recovery test

On an API 36 x86‑64 emulator, the camera pipeline processed identical Chameleon and Wave frames on v1.1 and v1.2. Each trial showed a blank frame and an unrelated photo, then brought back the selected target at a new size. A pass required XFeat acquisition, a character near the known center and optical flow on the next translated frame.

| Apparent target width relative to selection | v1.1 passed | v1.2 passed |
|---|---:|---:|
| Farther, 0.36–0.8× | 4 / 8 | 8 / 8 |
| Closer, 1.25–4× | 9 / 12 | 12 / 12 |

These trials used synthetic zoom on the two bundled photos. Run `./gradlew :app:connectedPreviewAndroidTest` from this directory to repeat the test on a connected Android device.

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
