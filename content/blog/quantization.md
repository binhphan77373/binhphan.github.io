# Quantizing a CNN from FP32 to INT8 with ONNX Runtime

Quantization maps real values to a finite set of integers. The loss of precision depends on the value ranges, layers, and data. Hardware and execution kernels determine whether INT8 reduces latency. [ONNX Runtime quantization documentation](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).

## Choose how to determine the scale

Dynamic quantization computes activation parameters at runtime and is worth trying for models with many matrix multiplications. Static quantization estimates activation ranges from a calibration dataset before deployment. If the error is too large, keep sensitive layers at higher precision or try quantization-aware training, which simulates quantization error during training.

## Calculate rounding and clipping error

Let $s>0$ be the scale, $z$ the zero point, and $q_{\min}$ and $q_{\max}$ the endpoints of the integer range. Encoding rounds the value and clips it to that range. Dequantization recovers an approximation $\hat{x}$.

$$
q = \operatorname{clip}\left(\operatorname{round}(x/s)+z,\ q_{\min},\ q_{\max}\right)
$$

$$
\hat{x}=s(q-z)
$$

Take signed INT8 with range −128 to 127, scale 0.02, and zero point 0. The value 0.137 rounds to 7, which dequantizes to 0.14. The value 3 lies outside the range and clips to 127, which dequantizes to 2.54. Calibration balances these errors. A narrow range clips more values, while a wide range increases the gap between integer levels.

## Choose representative calibration images

Reuse the FP32 preprocessing. Choose calibration images that reflect expected brightness, contrast, and content in production. Use separate images to evaluate the result. Per-channel quantization can help when some filters have much wider weight ranges than others. With individual channel scales, large values in one channel have less effect on resolution in another. Check operator and execution provider support on the target device. [ONNX Runtime quantization documentation](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).

## Create an INT8 artifact

Generate `fashion.onnx` using the [deployment tutorial](../deploy-model/). The example uses 128 validation images for calibration. The exported model has a fixed batch size of one, so the reader adds a batch dimension to each sample. Preprocess the graph to infer shapes and optimize it before quantization.

```python
from onnxruntime.quantization import (
    CalibrationDataReader, QuantFormat, QuantType, quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from data import make_loaders


class FashionCalibration(CalibrationDataReader):
    def __init__(self, images):
        self.samples = iter(images)

    def get_next(self):
        image = next(self.samples, None)
        return None if image is None else {"image": image[None].numpy()}


_, val_loader, _ = make_loaders()
images, _ = next(iter(val_loader))
quant_pre_process("fashion.onnx", "fashion-prepared.onnx")
quantize_static(
    "fashion-prepared.onnx",
    "fashion-int8.onnx",
    FashionCalibration(images),
    quant_format=QuantFormat.QDQ,
    activation_type=QuantType.QInt8,
    weight_type=QuantType.QInt8,
)
```

Load both artifacts with `InferenceSession` using the same provider. Measure macro-F1 on validation batches after the calibration batch, then measure p95 with batch size one after warm-up. Repeat quality and latency checks if the input data or hardware configuration changes.

In one CPU run, file size dropped from about 92 kB to 31 kB. On the 5,872 remaining validation images, macro-F1 went from 0.872 to 0.868. Compare this drop with the quality budget and measure latency separately on the device that will run the model.

## Compare FP32 and INT8 on the remaining validation images

After generating both files, save this script beside `data.py` and the ONNX artifacts. Keep the execution provider, preprocessing, and image set fixed. Skip the first validation batch because it was used for calibration. Each inference call still receives one image with the exported shape.

```python
from pathlib import Path

import onnxruntime as ort
from sklearn.metrics import f1_score

from data import make_loaders

names = ("fashion.onnx", "fashion-int8.onnx")
options = ort.SessionOptions()
options.intra_op_num_threads = 1
sessions = [
    ort.InferenceSession(name, sess_options=options, providers=["CPUExecutionProvider"])
    for name in names
]

_, validation, _ = make_loaders()
batches = iter(validation)
next(batches)
labels, predictions = [], [[], []]
for images, targets in batches:
    labels.extend(targets.tolist())
    for image in images.numpy():
        for session, values in zip(sessions, predictions):
            logits = session.run(["logits"], {"image": image[None]})[0]
            values.append(int(logits.argmax()))

for name, values in zip(names, predictions):
    score = f1_score(labels, values, labels=list(range(10)), average="macro", zero_division=0)
    print(name, Path(name).stat().st_size, round(score, 4))
```

### Check the result

Each model predicts on 5,872 images. Interpret the macro-F1 change alongside file size and per-class quality. If INT8 is smaller but loses too much accuracy, first check whether the calibration set is representative. For larger graphs, test keeping sensitive operators at FP32. Quantization can change which kernels are available, so measure p95 on the target device separately from the quality test. [Choosing and testing a calibration method](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).
