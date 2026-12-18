# Target Studio for Android

[Download the signed preview APK](https://raw.githubusercontent.com/hanzalaareeb/Augmented-Reality-Feature-Matching/main/downloads/target-studio-1.0.apk) and open it on your phone. If Android prompts you, allow the browser or file manager that opened the APK to install it. Requires Android 7.0 (API 24) or later on ARM64 or x86‑64. The same APK was installed and tested on the API 36 x86‑64 emulator. [Checksum](../downloads/SHA256SUMS)

Select **Chameleon** or **Wave** to change the print. **Pause** freezes the scene and **Resume** continues. Portrait and landscape layouts are supported. Both scenes are synthesized on the device with bundled photos and XFeat weights. The manifest requests zero permissions.

| Readout | Meaning |
|---|---|
| Hybrid FPS | Rate of frames posted to the preview surface over the most recent 30 frame timestamps. Includes tracking, character rendering, presentation and the roughly 30 FPS cap. Pausing shows zero. |
| Process RSS | Current resident memory of the entire app process in MiB, including native allocations. |
| Corner error | Mean Euclidean distance between the estimated and known positions of the four photo corners, in pixels of the 560 × 336 input. A dash indicates no accepted overlay or no measurement yet. |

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
