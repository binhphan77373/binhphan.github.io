# Reading, Converting, and Saving Images with OpenCV

A computer vision pipeline often starts with three questions. Can you read the image? Does the pixel array have the expected dimensions and channel order? Can you save the result for comparison? OpenCV lets you check all three before you pass an image to a model.

## From image files to pixel arrays

In color mode, `cv2.imread` returns an array in height, width, and channel order. Its default channel order is **BGR**. If a library or model expects RGB, convert the channels explicitly with `cv2.COLOR_BGR2RGB`. When calling `resize`, pass the target size as **width, height**. The first two entries in `shape` use the opposite order. [OpenCV image I/O tutorial](https://docs.opencv.org/4.x/db/deb/tutorial_display_image.html).

## Check channel order with a single pixel

Pure red is `[0, 0, 255]` in BGR. Interpreting those values as RGB produces blue. Array dimensions cannot reveal the mistake because both arrays have the same shape. When integrating OpenCV with another pipeline, try an image with distinct red and blue regions and inspect specific pixels before and after `cvtColor`.

When converting BGR to grayscale, OpenCV computes the weighted combination below and rounds the result for integer images. A pure red pixel yields roughly 76, while pure green yields roughly 150. Regions that look different in color can still have similar gray levels. Account for this if the next step thresholds pixels by brightness. [OpenCV color conversion formulas](https://docs.opencv.org/4.x/de/d25/imgproc_color_conversions.html).

$$
Y = 0.299R + 0.587G + 0.114B
$$

## Preserve the aspect ratio when resizing

Resizing a 1,000 × 500 image to 640 pixels wide gives a scale of 0.64 and a new height of 320. Stretching it to 640 × 640 applies a different scale on each axis and distorts objects. If a model requires a square frame, resize proportionally and pad the remaining area. Save the scale and padding offsets if you need to map predicted boxes back to the original image. For downsampling, `INTER_AREA` is a reasonable starting point. [OpenCV geometric transformations](https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html).

### Map detection boxes back after letterboxing

Letterboxing resizes an image proportionally and pads it to the target shape. For box coordinates measured along pixel edges, let $s_x=W_r/W$ and $s_y=H_r/H$ be the scales from the actual resized dimensions. Let $p_x,p_y$ be the left and top padding in pixels. Map each corner from model input coordinates back to the original image with

$$
x=\frac{x_{\mathrm{input}}-p_x}{s_x},\qquad y=\frac{y_{\mathrm{input}}-p_y}{s_y}
$$

A 640 × 426 image becomes 320 × 213 inside a 320 × 320 input. Centering it with integer padding can put 53 pixels above and 54 below. An input box with corners $(10,73)$ and $(60,123)$ maps to $(20,40)$ and $(120,140)$. Save the applied padding and both scales because rounding the resized dimensions can make the two effective scales slightly different. If the detector returns normalized coordinates, convert them to input pixels first. Clip recovered boxes to the original image bounds before drawing or cropping.

## Write a preview script

Install `opencv-python` with pip, save a color image as `input.jpg` beside your script, and run it from that directory. This example preserves the aspect ratio and only downsamples images wider than 640 pixels.

```python
import cv2

image = cv2.imread("input.jpg", cv2.IMREAD_COLOR)
if image is None:
    raise FileNotFoundError("Could not read input.jpg")

height, width = image.shape[:2]
if width > 640:
    height = max(1, round(height * 640 / width))
    image = cv2.resize(image, (640, height), interpolation=cv2.INTER_AREA)

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
if not cv2.imwrite("preview.png", gray):
    raise OSError("Could not save preview.png")

print(gray.shape, gray.dtype, gray.min(), gray.max())
```

The output is two-dimensional. A `uint8` array stores grayscale values from 0 to 255. If your model expects floating-point values between 0 and 1, check the range and convert the type during preprocessing.

## Try your own images

Run the script with a portrait image, a landscape image, and an incorrect path. Compare the output dimensions and error message. Then try a photo of a printed page for the [image processing tutorial](../image-processing/).

## Check an image with known pixel values

Phone cameras can apply compression and white balance, making their images unreliable for diagnosing swapped channels. Create a synthetic PNG with three bands of known colors. Save this script as `check_colors.py` and run it in the same OpenCV environment. PNG preserves the pixel values when you read it back.

```python
import cv2
import numpy as np

image = np.zeros((40, 90, 3), dtype=np.uint8)
image[:, :30] = (0, 0, 255)     # Red in BGR
image[:, 30:60] = (0, 255, 0)   # Green
image[:, 60:] = (255, 0, 0)     # Blue
assert cv2.imwrite("color-check.png", image)

loaded = cv2.imread("color-check.png", cv2.IMREAD_COLOR)
assert loaded is not None
rgb = cv2.cvtColor(loaded, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(loaded, cv2.COLOR_BGR2GRAY)

assert rgb[20, 15].tolist() == [255, 0, 0]
print(loaded.shape, gray.shape)
print([int(gray[20, x]) for x in (15, 45, 75)])
```

### Check the result

The first line should print `(40, 90, 3) (40, 90)`. The gray levels should be close to `[76, 150, 29]` for red, green, and blue. Try applying the incorrect `COLOR_RGB2GRAY` conversion to `loaded`. The values of the red and blue bands swap while the shape stays the same. This check catches a problem that printing `shape` misses.

### Validate a model's RGB input

OpenCV returns BGR in `H×W×3`. A model may expect a batch of RGB images in `N×3×H×W` with `float32` values. Append the following to `check_colors.py` to check one such input contract. Start with the already-converted `rgb` array.

```python
chw = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32)
batch = chw[None, ...] / np.float32(255.0)

assert batch.shape == (1, 3, 40, 90)
assert batch.dtype == np.float32
np.testing.assert_array_equal(batch[0, :, 20, 15], [1.0, 0.0, 0.0])
```

The last assertion checks the red band after applying channel conversion, axis reordering, and scaling. All three checks can pass without telling you whether the original capture is representative. For real inputs, document the expected resize and normalization as well. Apply extra normalization only when the model's input contract calls for it.
