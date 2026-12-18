# Target Studio

**[Download the Android APK](https://raw.githubusercontent.com/hanzalaareeb/Augmented-Reality-Feature-Matching/main/downloads/target-studio-1.0.apk)** · [SHA-256 checksum](downloads/SHA256SUMS) · [Build and install](android/README.md)

Open the APK on a 64-bit Android 7.0+ phone and launch **Target Studio**. Choose **Chameleon** or **Wave** to watch XFeat acquire the moving print and optical flow keep a 3D character attached. The app shows live frame rate, process memory and mean corner error. Both demos run offline with bundled photos.

![Wave replay on the Android emulator with live tracker metrics](android/offline-demo.png)

| Directory | Contents |
|---|---|
| [android](android) | Android Studio project and install instructions |
| [native](native) | Shared C++ detection, optical flow and character rendering |
| [desktop](desktop) | Python demo, inspection views and fixture generation |
| [assets](assets) | Reference images, model weights, license and video clips |
| [benchmarks](benchmarks) | Android probes, accuracy reports, profiles and replay evidence |
| [downloads](downloads) | Signed phone preview and checksum |
| [archive](archive) | Original experiments and the Django scaffold |

## Desktop comparison

Run the camera-free ORB and XFeat comparison from the repository root:

```sh
uv run desktop/main.py --compare --blur 3
```

Press **Space** to hold a pose, **B** to compare original and tuned XFeat, and **N** to change photos. The panels show mean corner error against known geometry and tracking time per frame. [Demo guide](desktop/README.md)

## Why choose tuned XFeat?

At 3 px Gaussian blur, tuned XFeat placed the corners within 5 px mean error on **50 of 64 frames**, ORB on **8**, and original XFeat on **0**. The tuned model is our choice for accurately locating or reacquiring a blurred print. ORB costs substantially less time per frame. The original video-overlay demo still uses ORB.

![Accurate frames at every tested blur level on four images](benchmarks/results/xfeat-blur-accuracy.png)

The [benchmark evidence](benchmarks/results/README.md) includes the comparison images, per-frame measurements, and cases where tracking fails. The [native Android benchmark](benchmarks/android/README.md) includes build instructions, memory and speed measurements, and a camera-free talking-character feasibility demo.

The [Android character comparison](benchmarks/results/hybrid-android.md) measures tuned XFeat on every frame against XFeat acquisition followed by optical flow. Both modes render the same 3D character. [Watch the side-by-side replay](benchmarks/results/android-hybrid-overlay.gif).
