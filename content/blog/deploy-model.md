# Deploying a Deep Learning Model with ONNX Runtime

A PyTorch checkpoint stores weights for a model instantiated in Python. To run inference with another runtime, export the network to ONNX and compare its logits with PyTorch. The Fashion-MNIST CNN expects a `float32` tensor of shape `[1, 1, 28, 28]` with pixel values in [0, 1]. It returns ten logits in dataset class order.

## Export the model and check the output

Install `onnx`, `onnxscript`, and `onnxruntime` with pip. Use a version of PyTorch that supports `dynamo=True`, together with `data.py`, `train.py`, and `fashion-cnn.pt` from the [training tutorial](../build-train-model/). Save the example as `export.py`. [PyTorch ONNX exporter documentation](https://docs.pytorch.org/docs/stable/onnx_export.html).

```python
import numpy as np
import onnxruntime as ort
import torch

from data import make_loaders
from train import make_model

model = make_model()
model.load_state_dict(torch.load("fashion-cnn.pt", map_location="cpu", weights_only=True))
model.eval()

_, val_loader, _ = make_loaders()
image, _ = val_loader.dataset[0]
sample = image.unsqueeze(0)
torch.onnx.export(
    model, (sample,), "fashion.onnx",
    input_names=["image"], output_names=["logits"],
    opset_version=18, dynamo=True, external_data=False,
)

session = ort.InferenceSession("fashion.onnx", providers=["CPUExecutionProvider"])
actual = session.run(["logits"], {"image": sample.numpy()})[0]
with torch.inference_mode():
    expected = model(sample).numpy()
np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
classes = val_loader.dataset.dataset.classes
print("Predicted class:", classes[actual.argmax(axis=1)[0]])
```

## Test the deployment at several levels

- **Input contract.** Run the same image through preprocessing and compare the tensors. Check shape, dtype, value range, and channel order. A Fashion-MNIST grayscale value of 128 should become about 0.502, with the single channel dimension preserved.
- **Numerical equivalence.** Run a few dozen representative images through both PyTorch and ONNX Runtime. Compare logits within a tolerance and check the top prediction near decision boundaries. Nearly identical logits can swap order even when the numerical error is small.
- **Quality and latency.** Use a labeled dataset to compare metrics. After warm-up, measure both preprocessing and inference with the batch size and execution provider you will use in the application.

The example's `assert_allclose` checks each output element against a reference logit. For PyTorch logit $z_{\mathrm{ref}}$ and ONNX logit $z_{\mathrm{ort}}$, the tolerance has an absolute part and a part proportional to the reference magnitude. The absolute tolerance is particularly useful near zero. [NumPy assert_allclose documentation](https://numpy.org/doc/stable/reference/generated/numpy.testing.assert_allclose.html).

$$
|z_{\mathrm{ort}}-z_{\mathrm{ref}}| \le \mathrm{atol}+\mathrm{rtol}\,|z_{\mathrm{ref}}|
$$

## Try the batch sizes your application uses

The exported model accepts one image at a time. A two-image tensor violates that fixed input shape. If your application batches requests, export again with a dynamic batch dimension using `dynamic_shapes` in the Dynamo exporter, or choose a suitable fixed batch size. Test the intended sizes on the target device because batching affects waiting time and memory. [Configuring ONNX export shapes](https://docs.pytorch.org/docs/stable/onnx_export.html).

## Integrate inference into an application

Create one `InferenceSession` at application startup and reuse it across requests. Implement grayscale conversion, resizing, and pixel scaling to match the input contract. Test actual camera images because backgrounds, composition, and lighting can differ from Fashion-MNIST. Store class order, preprocessing, and the runtime version alongside the ONNX file. After a one-sample smoke test, compare results across more images and measure latency on the target hardware. [ONNX Runtime Python API](https://onnxruntime.ai/docs/api/python/api_summary.html).

## Compare inference across more images

The initial example checks one tensor. After running `export.py`, append the following code or run it in the same Python session. It measures the largest logit difference and counts changed top predictions over 32 validation images. This helps distinguish small numerical differences near decision boundaries from shape or preprocessing problems.

```python
largest_error = 0.0
different_labels = 0
for index in range(32):
    image, _ = val_loader.dataset[index]
    batch = image.unsqueeze(0)
    with torch.inference_mode():
        reference = model(batch).numpy()
    prediction = session.run(["logits"], {"image": batch.numpy()})[0]
    largest_error = max(largest_error, float(np.abs(prediction - reference).max()))
    different_labels += int(prediction.argmax() != reference.argmax())
    np.testing.assert_allclose(prediction, reference, rtol=1e-4, atol=1e-5)

print("Maximum absolute difference:", largest_error)
print("Samples with different predicted classes:", different_labels)
```

### Check the result

Each image should pass the comparison at the chosen tolerances. An FP32 export typically gives small differences. Report the observed values because execution providers and hardware can vary. If every image shows a similar discrepancy, inspect the checkpoint and preprocessing. If only a few images exceed the threshold, examine their reference logits, error magnitudes, and image features before relaxing the tolerance.

Package the ONNX file with the class order, input shape and dtype, scaling rule, tensor names, and tested execution provider. Keep the 28 × 28 input and ten-score output documented together. When releasing a different model, rerun a fixed set of reference images through the pipeline and record the results with the release. To reduce model size next, see [INT8 quantization](../quantization/).
