# Separating Objects with Thresholding and Morphology

Suppose you want to count dark components on a light tray. With consistent lighting, a binary mask can solve the problem using a grayscale image and a handful of operations.

## Create a mask you can inspect

Gaussian blur smooths noise before thresholding. Otsu's method selects a single threshold for the image from its grayscale distribution. `THRESH_BINARY_INV` makes dark components white so subsequent operations treat them as foreground. With strong shadows, try adaptive thresholding, which computes a threshold from each pixel's neighborhood. [OpenCV thresholding tutorial](https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html).

Opening applies erosion followed by dilation. A small kernel can remove white specks. Closing reverses the order and can fill narrow gaps. Choose a kernel smaller than the details you want to preserve. [OpenCV morphological transformations](https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html).

Install `opencv-python` with `python -m pip install opencv-python`. Put a photo named `parts.jpg` beside the script, then run it from that directory. The photo should show dark parts against a light background. For a controlled input, use the synthetic image in [the counting exercise](#separate-thresholding-errors-from-counting-errors).

```python
import cv2

gray = cv2.imread("parts.jpg", cv2.IMREAD_GRAYSCALE)
if gray is None:
    raise FileNotFoundError("Could not read parts.jpg")

blurred = cv2.GaussianBlur(gray, (5, 5), 0)
_, mask = cv2.threshold(
    blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
count, _, stats, _ = cv2.connectedComponentsWithStats(clean)
areas = stats[1:count, cv2.CC_STAT_AREA]  # Skip the background at index 0.

if not cv2.imwrite("parts-mask.png", clean):
    raise OSError("Could not save parts-mask.png")
print("Regions with at least 50 pixels:", int((areas >= 50).sum()))
```

## How Otsu's method scores a threshold

For each candidate threshold $t$, the histogram splits the pixels into two groups. Let $\omega_0,\omega_1$ be their weights and $\mu_0,\mu_1$ their mean gray levels. Otsu's method chooses the threshold that maximizes the variance between the two groups. A clearly dark foreground against a uniformly light background is a favorable case.

$$
\sigma_{\mathrm{between}}^2(t) = \omega_0(t)\omega_1(t)\bigl(\mu_0(t)-\mu_1(t)\bigr)^2
$$

Suppose the groups contain 25% and 75% of the pixels and have mean gray levels of 40 and 200. Their between-class variance is 4,800. A different threshold can bring the means closer together or make one group too small to score as well. If lighting changes across the image, save the masks from `adaptiveThreshold` and Otsu on the same image and compare the mistakes in dark regions. [Otsu and adaptive thresholding in OpenCV](https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html).

## Check the pipeline's assumptions

- **Capture conditions.** Try 3 × 3 and 5 × 5 kernels on the same original image. A larger kernel can remove small components or thin parts of an object.
- **Connectivity.** With 8-connectivity, pixels that touch at a corner can belong to the same region. Use 4-connectivity to connect adjacent pixels only when they share an edge. [OpenCV connected components](https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html).
- **Area units.** Halving both image dimensions reduces the area in pixels to roughly one quarter. With the same capture conditions, a 50-pixel threshold at the original resolution corresponds to about 12–13 pixels after resizing. Check small objects again because rounding and filtering can change the result.

## Diagnose an incorrect count

Compare `parts-mask.png` with the original image. Touching components can merge into one connected region. If an edge or thin feature disappears, try a smaller kernel or skip opening. The 50-pixel area threshold is a starting point for one resolution. Recheck it when you change the image size or camera distance.

## Separate thresholding errors from counting errors

Save the following as `make_parts.py` and run it to create an image with three circular components. Update both mentions of `parts.jpg` in the counting script to `parts-fixture.png`, then rerun it. The expected output is `Regions with at least 50 pixels: 3`.

```python
import cv2
import numpy as np

image = np.full((120, 220), 245, dtype=np.uint8)
for x in (40, 110, 180):
    cv2.circle(image, (x, 60), 16, 25, thickness=-1)
assert cv2.imwrite("parts-fixture.png", image)
```

| Test | Expected result | Step to inspect |
| --- | --- | --- |
| Three separated circles | Three regions | Thresholding and the area cutoff |
| Move the middle circle against the first | Two circles may form one region | Mask and connectivity |
| Add isolated dark pixels on the background | Small specks are removed | Opening and the area cutoff |
| Create uneven background lighting | Mask quality may drop | Compare Otsu with adaptive thresholding |

### Inspect mistakes on real images

Save the blurred image, the mask before opening, and the mask after opening. If an object disappears in the first mask, check the threshold direction and lighting. If it only disappears after opening, reduce the kernel size or filter noise by component area. If the mask still contains every object but the count is low, draw boxes from the connected-component statistics to see whether objects merged or fell below the area cutoff. [OpenCV image filters](https://docs.opencv.org/4.x/d4/d13/tutorial_py_filtering.html).

Both the area cutoff and region count depend on image size. Hold back a few difficult photographs while tuning. Once you settle on a configuration, measure counting errors on the held-out images to see how well it transfers to another capture session.

For a low count on the fixture, print `areas.tolist()` before applying the cutoff. If it shows three similarly sized areas but the final count is lower, the cutoff is the first thing to check. If it shows one large area where two parts meet, the merge happened before the cutoff. Lowering the cutoff cannot separate those parts. Use the foreground components' sizes and bounding boxes to distinguish those cases. [OpenCV connected-component statistics](https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html).

## Separate touching objects with watershed markers

For touching round objects, the distance transform is largest near each center because it measures distance to the nearest background pixel. Threshold the distance map to get one interior seed per object. A marker-based watershed grows regions from the seeds on the image, with an explicit background marker. In OpenCV the input markers are a signed 32-bit label image. Zero marks unknown pixels. The resulting label image uses −1 for watershed boundaries. [OpenCV watershed tutorial](https://docs.opencv.org/4.x/d3/db4/tutorial_py_watershed.html).

```python
import cv2
import numpy as np

mask = np.zeros((120, 164), dtype=np.uint8)
for x in (60, 103):
    cv2.circle(mask, (x, 60), 28, 255, thickness=-1)

distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
seeds = (distance > 0.8 * distance.max()).astype(np.uint8)
_, markers = cv2.connectedComponents(seeds)
markers += 1
support = cv2.dilate(mask, np.ones((3, 3), dtype=np.uint8))
markers[(support > 0) & (seeds == 0)] = 0
image = cv2.cvtColor(255 - mask, cv2.COLOR_GRAY2BGR)
labels = cv2.watershed(image, markers)

assert cv2.connectedComponents(mask)[0] - 1 == 1
assert np.count_nonzero(np.unique(labels) > 1) == 2
assert {labels[60, 60], labels[60, 103]} == {2, 3}
```

The binary mask has one connected region. The distance threshold produces two seeds, and their centers end up with different labels. Inspect the seed image before tuning watershed on real data. A high global threshold can erase the seed of a small object next to a large one. A low threshold can join neighboring seeds. An irregular object can produce several local peaks and be split into several regions. Check that the seed map assigns one marker to each object before interpreting the final boundaries.
