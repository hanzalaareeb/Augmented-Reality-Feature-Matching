# AR feature matching

Run this command from the repository root with [uv](https://docs.astral.sh/uv/).
It reads the Python and package versions from `main.py` and sets up the demo automatically.

```sh
uv run desktop/main.py
```

The left pane shows a simulated camera view of a tilted chameleon picture.
The right pane shows the video projected onto the picture using ORB feature matching.
Press **Q** or **Esc** in the window to quit.

## Watch feature matching without a webcam

```sh
uv run desktop/main.py --inspect
```

The demo moves the bundled photo and estimates its position again on each frame.
The top left shows detected ORB keypoints. The top right connects corresponding
points on the original and moving images. It counts matches that pass the distance
ratio test and inliers that agree with the estimated perspective transform.
Up to 24 inliers are drawn to keep the lines readable. The bottom row shows the
estimated target boundary and the video fitted to it. Drag the window edge to
resize it or press **Space** to pause and resume. Playback is silent.

## Compare ORB and XFeat without a webcam

See the [accuracy and performance evidence](../benchmarks/results/README.md) and the [native Android and avatar investigation](../benchmarks/android/README.md).

```sh
uv run desktop/main.py --compare
```

Both panels track the same moving photo. Drag **Blur (sigma px)** from 0 to 12
to change the Gaussian blur applied to both inputs. Press **Space** to hold the
pose while adjusting blur, then **Space** again to resume. **Q** or **Esc** exits.
Press **N** to cycle through the chameleon, wave print, hillside train, and tunnel.
The last two photos are stills from the bundled `stock.mp4` and `stock2.mp4`.
Use **B** to toggle the right panel between tuned and original XFeat. When
paused, toggling preserves the exact pose and blur.

Tuned XFeat enhances local contrast and sharpens the reference and input before
extracting descriptors. It keeps mutual nearest-neighbor matches and fits the
outline with USAC/MAGSAC. The fit needs at least 12 inliers, an inlier fraction
of at least 25%, and inlier coverage of at least 6% of the reference area.
Only the scoring and display code see the known corners.

The blue crosses mark the four known corners. Each tracker draws its estimated
outline and marks the feature matches that agree with it in green. **Corner error**
is the mean distance in input pixels between the four estimated and true corners.
If a tracker loses the target, its panel shows **Tracking lost**. **ms/frame** measures
feature extraction, matching and homography estimation for that tracker. Reference
features are computed once. Frame generation, shared blur and display time are
outside the timer.

To save a comparison frame at a specific blur setting, run
`uv run desktop/main.py --compare --example wave --blur 3 --preview comparison.jpg`.
To repeat the accuracy benchmark, run
`uv run desktop/main.py --benchmark results.csv`. It measures ORB, original
XFeat, and tuned XFeat on the same 16 poses for every integer blur setting
from 0 through 12 on all four photos. A blank error in the CSV means tracking
was lost. Count those frames as failures when calculating accuracy rates.
The CPU model is bundled for offline use after the Python dependencies are installed.
The [XFeat authors](https://github.com/verlab/accelerated_features) provide the
trained network. The bundled ONNX export comes from
[OpenCV's 5.1.0 test data](https://github.com/opencv/opencv_extra/blob/5.1.0/testdata/dnn/onnx/models/xfeat.onnx).
See the [model license](../assets/models/XFeat-LICENSE).

## Use a webcam

Open [chameleon.jpg](../assets/images/chameleon.jpg) on another device or print it.
Run the following command, allow camera access if prompted, and hold the whole
picture in view. Try `--camera 1` if you have a second camera.

```sh
uv run desktop/main.py --camera 0
```

## Check one frame without a window

```sh
uv run desktop/main.py --preview preview.jpg
```

If your terminal is already in `desktop`, use `uv run main.py` with the same options.
Original experiments and the Django scaffold are in [archive](../archive). Shared demo media and model weights are in [assets](../assets).
