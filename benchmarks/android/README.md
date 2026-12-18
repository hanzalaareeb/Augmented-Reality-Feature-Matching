# Native Android tracking and talking characters

The native C++ probe runs both ORB and tuned XFeat from the OpenCV 5.1.0 Android library, including ONNX inference, matching, homography estimation and inlier checks. It builds for **x86_64 and arm64-v8a** with NDK 27.0.12077973. We ran the x86_64 binary on an Android API 36 emulator with two virtual CPU cores and 2 GiB RAM. No physical phone was connected. The deliverable is a command-line benchmark; a product app still needs an Android activity, camera lifecycle and renderer. [OpenCV Android release](https://opencv.org/releases/) · [NDK overview](https://developer.android.com/ndk/guides)

## Measured cost

| Runtime and tracker | Median ms/frame | p95 ms/frame | Peak resident MiB | Median corner error |
|---|---:|---:|---:|---:|
| Windows Python, ORB | 4.83 | 6.20 | 167.2 | 10.83 px |
| Windows Python, tuned XFeat | 66.82 | 78.04 | 102.9 | 1.75 px |
| Android x86_64 emulator, native ORB | 14.48 | 40.89 | 46.9 | 10.65 px |
| Android x86_64 emulator, native tuned XFeat | 301.79 | 763.47 | 106.5 | 1.75 px |

Each row used a fresh process on the same Ryzen 5 5600U laptop, two OpenCV threads, four warm-up calls, and 64 timed calls (16 distinct chameleon poses repeated four times at blur sigma 3). Both platforms decoded the same lossless 560 × 336 fixtures. All 64 calls per row returned an estimate. Timing covers detection through the checked homography and excludes decoding, rendering, speech, and scoring. p95 uses nearest rank. Memory measures the entire process lifetime, including model initialization, references and native libraries. Windows reports peak working set and Android reports peak RSS via `getrusage`. These totals include platform-specific runtime behavior. [Raw profile](../results/native-profile.csv)

The desktop comparison previously constructed both XFeat networks on startup. It now constructs ORB and the selected XFeat variant, replacing the latter on **B**. On a separate 16-frame Windows replay including panel composition, the peak working set fell from **275.8 to 228.9 MiB**. Switching variants now incurs model initialization on the keypress.

### What to improve next

1. The [hybrid character benchmark](../results/hybrid-android.md) now runs tuned XFeat for detection and optical flow between detections. For an interactive app, move that tracker to a worker and test on filmed motion with blur and occlusion.
2. Use a latest-frame queue of length one and timestamp each pose. Render animation on its own clock. Fade an expired anchor while speech continues. On this emulator XFeat exceeded a 33 ms render budget even at median latency.
3. Profile on a physical ARM64 phone with rendering and audio enabled. Capture p50/p95 tracking time, displayed pose age, missed render deadlines, process PSS, and audio underruns over a sustained session. Include warm-up and thermal behavior. The emulator numbers show functionality and relative cost on this host. [Android memory diagnostics](https://developer.android.com/tools/dumpsys)

## Live2D and 3D feasibility

![A 3D head anchored to a print with closed and open mouth states](../results/character-pose.jpg)

The silent [desktop proof](../../desktop/avatar_preview.py) recovers a pose from tuned XFeat's estimated corners, a known virtual camera, and an 18 cm simulated print. It projects a small 3D head onto the print. Two 20 ms PCM blocks, silence and a generated tone, drive the mouth aperture. Reproduce it with `uv run desktop/avatar_preview.py character.jpg`. This verifies the handoff from tracking to pose, rendering and an audio-driven mouth. Live2D, a rigged asset, and a live conversation service remain integration work.

| Character | How to anchor it | How to animate speech |
|---|---|---|
| Live2D | Render a rigged Cubism character to an RGBA texture, then composite the texture on a quad using the estimated print homography. The Cubism Native SDK supports Android OpenGL. | Feed the rig's mouth-open parameter from the outgoing reply audio's short-window RMS, with attack/release smoothing. Use the playback timestamp to keep the voice and mouth aligned. [Cubism platforms](https://docs.live2d.com/en/cubism-sdk-manual/platform/) · [Native lip-sync sample](https://docs.live2d.com/en/cubism-sdk-tutorials/native-lipsync-from-wav-native/) |
| Rigged 3D | Use known print dimensions, calibrated intrinsics, and the detected corners to recover a metric pose. Render a skinned GLB using Filament for Android. ARCore Augmented Images is another option for a world-space anchor with a tracked pose and physical extent. | Drive a jaw or mouth morph from the same playback clock, add timed visemes when the speech provider supplies them, and blend with idle animation. [Filament](https://github.com/google/filament) · [ARCore image pose](https://developers.google.com/ar/reference/java/com/google/ar/core/AugmentedImage) |

For a first conversational prototype, route microphone audio to a streaming voice service and play its reply through an audio queue. Sample that outgoing queue for lip sync. When the user interrupts, cancel the response, flush queued audio and reset the mouth together. Keep credentials server-side and obtain short-lived client sessions where supported. The avatar and tracker can stay on-device while the conversation service handles speech. End-to-end voice latency, mobile battery use and rig rendering cost still need measurement. [Example streaming voice API](https://ai.google.dev/gemini-api/docs/live)

## Reproduce the native probe

From the repository root, export fixtures once and measure each desktop tracker in its own process:

```powershell
uv run desktop/profile_tracker.py replay
uv run desktop/profile_tracker.py replay --tracker ORB
uv run desktop/profile_tracker.py replay --tracker "XFeat tuned"
```

Download the [OpenCV 5.1.0 Android AAR](https://repo.maven.apache.org/maven2/org/opencv/opencv/5.1.0/opencv-5.1.0.aar) and extract it as a ZIP archive. The example below uses the Windows SDK layout and builds for the emulator. Set `$abi` to `arm64-v8a` for a compatible physical phone. Use the serial returned by `adb devices` for the intended device.

```powershell
$sdk = "$env:LOCALAPPDATA/Android/Sdk"
$ndk = "$sdk/ndk/27.0.12077973"
$cm = "$sdk/cmake/3.22.1/bin"
$aar = (Resolve-Path ./opencv-aar).Path
$abi = "x86_64"
$serial = "emulator-5580"
$adb = "$sdk/platform-tools/adb.exe"
& "$cm/cmake.exe" -S benchmarks/android -B "build-$abi" -G Ninja `
  "-DCMAKE_MAKE_PROGRAM=$cm/ninja.exe" "-DCMAKE_TOOLCHAIN_FILE=$ndk/build/cmake/android.toolchain.cmake" `
  "-DANDROID_ABI=$abi" "-DANDROID_PLATFORM=android-24" "-DANDROID_STL=c++_shared" `
  "-DCMAKE_BUILD_TYPE=Release" "-DOPENCV_AAR=$aar"
& "$cm/cmake.exe" --build "build-$abi"
& $adb -s $serial shell mkdir -p /data/local/tmp/arbench
& $adb -s $serial push replay/. /data/local/tmp/arbench/
& $adb -s $serial push "build-$abi/tracker_bench" "$aar/jni/$abi/libopencv_java5.so" `
  "$aar/jni/$abi/libc++_shared.so" assets/models/xfeat.onnx /data/local/tmp/arbench/
& $adb -s $serial shell chmod 755 /data/local/tmp/arbench/tracker_bench
foreach ($kind in 'orb','xfeat') {
  & $adb -s $serial shell -T "cd /data/local/tmp/arbench && LD_LIBRARY_PATH=. ./tracker_bench $kind < poses.txt"
}
```

### Replay continuous motion with the animated character

The same CMake build also produces `character_bench`. It accepts `xfeat` (detect every frame) or `hybrid` (detect and then track the inliers with optical flow). Use the variables and shared libraries from the setup above. The optional output directory captures the actual rendered frames on Android. Rerun with `--sequence wave` to compare the other print.

```powershell
uv run desktop/profile_tracker.py motion --sequence chameleon
& $adb -s $serial push motion/. /data/local/tmp/arbench/
& $adb -s $serial push "build-$abi/character_bench" /data/local/tmp/arbench/
& $adb -s $serial shell chmod 755 /data/local/tmp/arbench/character_bench
foreach ($mode in 'xfeat','hybrid') {
  & $adb -s $serial shell -T "cd /data/local/tmp/arbench && mkdir -p $mode && LD_LIBRARY_PATH=. ./character_bench $mode $mode < sequence.txt" > "$mode.csv" 2> "$mode.log"
  & $adb -s $serial pull "/data/local/tmp/arbench/$mode" "./rendered-$mode"
}
```
