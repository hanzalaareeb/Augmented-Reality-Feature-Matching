# XFeat acquisition and optical flow with a 3D character

On the API 36 x86_64 Android emulator, hybrid tracking and character rendering averaged **51.2 ms/frame** across two sequences, compared with **250.4 ms/frame** for detecting with tuned XFeat every frame. The hybrid produced smoother motion with comparable median alignment and peak resident memory. It also drifted on three distinct chameleon frames before the next detection.

![Android-rendered characters on the moving wave print and chameleon](android-hybrid-overlay.gif)

Both sides replay at the same fixed speed so their poses can be compared. Frame labels show the measured processing time. The GIF samples every second frame from the first run. The character is an original CPU-rendered 3D head with a synthetic mouth animation. No audio, webcam, physical camera, or cloud service is used.

## Results

| Across both scenes and runs | XFeat every frame | XFeat + optical flow |
|---|---:|---:|
| Mean tracking + rendering time | 250.4 ms | 51.2 ms |
| Median tracking + rendering time | 241.6 ms | 16.2 ms |
| 95th percentile tracking + rendering time | 369.6 ms | 287.6 ms |
| Sequential processing rate from mean time | 4.0 frames/s | 19.5 frames/s |
| Median tracking time alone | 240.9 ms | 15.2 ms |
| Median pose + overlay time alone, including frame copy | 0.59 ms | 0.55 ms |
| Peak process RSS, range across four processes per method | 109.0–113.5 MiB | 109.2–113.3 MiB |
| Median visible-frame corner error | 1.90 px | 1.84 px |
| Median frame-to-frame motion error | 1.44 px | 0.11 px |
| Visible estimates with mean corner error ≤5 px | 296/296 | 290/296 |

Corner error is the mean distance between estimated and true print corners. Motion error measures jitter and drift per step by subtracting the true corner displacement from the estimated displacement at each corner, then averaging the four residual lengths. It is defined on consecutive visible frames with an overlay on both. The two repeated passes use identical input motion.

| Print | Method | Mean time with overlay | Median corner error | Median motion error |
|---|---|---:|---:|---:|
| Chameleon | XFeat | 248.6 ms | 1.88 px | 1.53 px |
| Chameleon | Hybrid | 40.7 ms | 1.86 px | 0.16 px |
| Wave | XFeat | 252.2 ms | 1.90 px | 1.24 px |
| Wave | Hybrid | 61.7 ms | 1.84 px | 0.10 px |

Both methods rendered on every visible frame, suppressed the character during all six absent frames per clip, and reacquired the target immediately on its return at frame 38. The hybrid used flow on 69 of 74 visible frames per clip. Its three chameleon estimates over 5 px reached 5.09–5.25 px late in a flow interval. Its median flow-frame processing time was 14.3 ms, while successful XFeat acquisition or refresh frames took 235.9 ms at the median. A renderer sharing this synchronous loop would still see interruptions.

![First-pass frame cost and corner error for both targets](android-hybrid-trace.png)

## Implementation and measurement

- Both methods use the same tuned XFeat and reference descriptors. The hybrid seeds pyramidal Lucas–Kanade flow from verified XFeat inliers. It checks forward/backward agreement within 1 px, discards out-of-bounds or high-residual points, and refits the homography directly from the retained **original reference coordinates**. It requires spatially distributed inliers and attempts fresh detection on the same frame when flow fails. After 15 successful flow steps it refreshes with XFeat.
- Both modes estimate 3D pose from their own four estimated corners, the 18 cm print width and virtual camera intrinsics. They project and rasterize the same animated mesh. Tracking reads the image before the character is drawn. Ground truth and visibility are used only for scoring.
- Each 80-frame sequence has a stationary opening with independent noise, smooth perspective motion, Gaussian blur of 2–3 px, six completely missing frames, and a shifted target on return. Two passes per print and method produced 640 measured frames. The second pass reversed method order. Each process used two OpenCV threads and four detector warm-ups. Hybrid state started empty at frame zero.
- Android API 36 x86_64 AVD, two virtual CPU cores, 2 GiB RAM, on a Windows Ryzen 5 5600U host. The Release executable also compiled for arm64-v8a. Physical phone performance, GPU rendering, display latency, thermal behavior, and the cost of a conversation service remain unmeasured.
- Timers include tracking, copying the frame, estimating pose, and drawing. PNG decoding, scoring, JPEG export and display are outside the timer. Peak RSS is the process lifetime high-water mark, including initialization and image I/O. Processing rates come from mean total time; they are not display FPS. P95 uses nearest rank.

[Raw frame timings, errors, tracking stages and RSS](android-hybrid-frames.csv) · [Build and replay commands](../android-bench/README.md#replay-continuous-motion-with-the-animated-character)
