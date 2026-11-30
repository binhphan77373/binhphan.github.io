# Working with Cameras and Sensors for Embedded Vision

A camera pipeline has a sensor, a capture interface, a buffer format, and preprocessing. The model may receive a square RGB tensor of floats even when the camera delivers a padded YUV frame. Treat these formats and their timestamps as part of the input contract.

## Choose a capture mode for the task

Resolution determines how many pixels represent the smallest object. Frame rate determines how frequently you can observe it. Exposure controls how long the sensor collects light. A long exposure can lighten a frame and blur moving objects. A rolling shutter exposes rows at different times, so fast motion can distort shape. Test the camera with representative motion and lighting before choosing a resolution or model.

Capture timestamps also matter when combining cameras with another sensor. Use the driver timestamp and its documented source, and verify the clock used by each input. Timestamps assigned after inference include processing delay and can misalign measurements. [V4L2 buffer timestamps](https://docs.kernel.org/userspace-api/media/v4l/buffer.html).

## Read the format and stride from the driver

Packed RGB8 uses three bytes per pixel. YUYV 4:2:2 shares chroma samples between pairs of pixels on the same row. NV12 stores a luma plane and an interleaved chroma plane subsampled in both dimensions. For even width and height, tightly packed NV12 uses 1.5 bytes per pixel. The driver can add row padding or expose multiple planes, so check the format, stride, and plane layout before reading bytes. [V4L2 packed YUV formats](https://docs.kernel.org/userspace-api/media/v4l/pixfmt-packed-yuv.html). [V4L2 planar YUV formats](https://docs.kernel.org/userspace-api/media/v4l/pixfmt-yuv-planar.html).

The toy luma plane below has four active pixels per row and a stride of six bytes. Ignore the last two bytes on each row when copying out active pixels.

```python
width, height, stride = 4, 2, 6
luma = bytes([1, 2, 3, 4, 99, 99, 5, 6, 7, 8, 99, 99])
pixels = b"".join(
    luma[row * stride:row * stride + width]
    for row in range(height)
)
assert pixels == bytes(range(1, 9))
print(list(pixels))
```

A tight reshape of the first eight bytes would incorrectly include padding and omit the last two pixels. Check your conversion with a known pattern before comparing predictions.

## Convert to the model's input contract

Confirm channel order, data type, normalization, resizing, and orientation. If the model expects RGB, use a conversion that matches the camera's YUV matrix and range. Limited-range and full-range inputs can give different brightness values. Use the same resize and padding policy as training, and carry its parameters along so detected boxes can map back to the image. [OpenCV color order and letterboxing](../opencv/).

## Hold buffers until downstream work completes

With streaming capture, the application receives a buffer and returns it when it is done. If an accelerator still reads the buffer asynchronously, wait for its completion signal before reusing it. If the pipeline copies the input, record the extra time and temporary memory. Keep timestamps and frame identifiers with the tensor so tracking and logging use the correct input. [V4L2 streaming buffers](https://docs.kernel.org/userspace-api/media/v4l/buffer.html). [Embedded real-time processing](../embedded-real-time/).
