# Tracker selection evidence

The decision is to use tuned XFeat for acquiring a blurred image target when alignment accuracy matters. Keep ORB as a fast comparison. Both return unreliable results at sufficiently high blur.

## Accuracy on synthetic motion

Each tracker received identical 560 × 336 inputs. Each of the four photos underwent 16 perspective transforms at every integer Gaussian blur sigma from 0 to 12. The known transform was used only for evaluation. Each frame's score is the mean Euclidean distance between its four estimated corners and their true locations. A missing estimate counts as a failure in the chart. The trial covers these images, motions, and synthetic Gaussian blur. It does not establish accuracy under real motion blur, occlusion, or phone optics.

![Number of accurate poses by image, tracker, and blur](xfeat-blur-accuracy.png)

Across 832 inputs per tracker, tuned XFeat produced 287 frames at or below 5 px error, ORB 141, and original XFeat 82. The corresponding desktop median tracking times were 53.0, 3.1, and 47.8 ms. No tracker reached the accuracy threshold at sigma 7–12. [Per-frame measurements](xfeat-blur-results.csv)

### Corner error at sigma 3

Each entry gives the median error over accepted estimates and the number of those estimates out of 16. The last column counts tuned estimates within the 5 px accuracy criterion.

| Target | ORB | Original XFeat | Tuned XFeat | Tuned within 5 px |
|---|---:|---:|---:|---:|
| Chameleon | 10.83 px (16) | Lost all | 1.75 px (16) | 16 |
| Wave print | 6.50 px (16) | 7.81 px (1) | 1.71 px (16) | 16 |
| Hillside train | 14.74 px (16) | 59.19 px (10) | 2.34 px (16) | 15 |
| Tunnel | 66.64 px (16) | Lost all | 8.32 px (16) | 3 |

### What the estimates look like

Each preview shows ORB on the left and tuned XFeat on the right at sigma 3. The blue crosses are ground truth. Green outlines are estimates. These are individual frames at phase zero. The benchmark uses 16 offset phases and the image timings measure single calls.

![Chameleon tracking at sigma 3](chameleon-blur3.jpg)
![Wave print tracking at sigma 3](wave-blur3.jpg)
![Train tracking at sigma 3](train-blur3.jpg)
![Tunnel tracking at sigma 3](tunnel-blur3.jpg)

Run `uv run AR-app/main.py --benchmark results.csv` to repeat the sweep. To reproduce a preview, run `uv run AR-app/main.py --compare --example tunnel --blur 3 --preview tunnel.jpg`. See the [Android and desktop resource measurements](../android-bench/README.md) for the independent, fixed-workload profile.
