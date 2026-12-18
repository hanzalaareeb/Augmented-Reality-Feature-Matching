# Augmented reality feature matching

Run the camera-free ORB and XFeat comparison from the repository root:

```sh
uv run AR-app/main.py --compare --blur 3
```

Press **Space** to hold a pose, **B** to compare original and tuned XFeat, and **N** to change photos. The panels show mean corner error against known geometry and tracking time per frame. [Demo guide](AR-app/README.md)

## Why choose tuned XFeat?

At 3 px Gaussian blur, tuned XFeat placed the corners within 5 px mean error on **50 of 64 frames**, ORB on **8**, and original XFeat on **0**. The tuned model is our choice for accurately locating or reacquiring a blurred print. ORB costs substantially less time per frame. The original video-overlay demo still uses ORB.

![Accurate frames at every tested blur level on four images](AR-app/evidence/xfeat-blur-accuracy.png)

The [benchmark evidence](AR-app/evidence/README.md) includes the comparison images, per-frame measurements, and cases where tracking fails. The [native Android benchmark](AR-app/android-bench/README.md) includes build instructions, memory and speed measurements, and a camera-free talking-character feasibility demo.

The [Android character comparison](AR-app/evidence/hybrid-android.md) measures tuned XFeat on every frame against XFeat acquisition followed by optical flow. Both modes render the same 3D character. [Watch the side-by-side replay](AR-app/evidence/android-hybrid-overlay.gif).
