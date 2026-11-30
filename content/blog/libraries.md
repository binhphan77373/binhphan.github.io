# Choosing Libraries and Tools for a Deep Learning Project

A typical project needs tools for loading data, training a model, tracking experiments, and running inference where the predictions will be used. You can choose separate tools for these jobs and connect them through clear data formats.

## What do the tools handle?

- **PyTorch and torchvision** suit projects where you want to write the training loop and control the loss, optimizer, and batches. Torchvision provides datasets, image transforms, and pretrained vision models. [PyTorch Quickstart](https://docs.pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html).
- **Keras and TensorFlow** offer a high-level API such as `Model.fit`. Keras also supports several backends, including TensorFlow, JAX, and PyTorch. [Keras documentation](https://keras.io/getting_started/).
- **JAX** offers array operations and function transformations such as `grad`, `jit`, and `vmap`. Consider it when representing computations and transforming functions are central to the project. [JAX Quickstart](https://docs.jax.dev/en/latest/quickstart.html).
- **TensorBoard** visualizes sequences such as training and validation loss. **ONNX Runtime** runs ONNX models with an appropriate execution provider. [TensorBoard](https://www.tensorflow.org/tensorboard/get_started). [ONNX Runtime](https://onnxruntime.ai/docs/api/python/api_summary.html).

## Choose tools around what you need to control

If you need to understand why loss changes from batch to batch, a custom loop lets you inspect shapes, gradients, and learning rate during each update. A high-level training API can reduce boilerplate for a standard workflow. To locate a performance bottleneck, time the data loader, device transfers, and forward pass separately. Switching frameworks before locating the bottleneck can leave the same problem in place. [PyTorch performance tuning guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html).

Distinguish the **training environment** from the **inference environment**. In the Fashion-MNIST series, PyTorch trains the model and saves the checkpoint. ONNX Runtime runs the exported graph. Compare logits between the two environments before measuring speed. This can help detect reversed channels, incompatible batch sizes, or a missing division by 255. [ONNX deployment walkthrough](../deploy-model/).

## Isolate dependencies for repeatable experiments

From the exercise directory, run `python -m venv .venv` and activate the environment before installing packages. Use `python -m pip` inside that environment so the same interpreter runs your code and installs packages. Record your Python version, device, framework version, and backend installation. If an import or version looks wrong, print `sys.executable` to find the interpreter in use. [Python Packaging guide to virtual environments](https://packaging.python.org/en/latest/guides/installing-using-pip-and-virtual-environments/).

## Set up a local environment

Create a separate environment and install compatible versions of PyTorch and torchvision using the Quickstart. Before moving on, verify that Python is using the intended environment and check whether a GPU is available.

```python
import torch
import torchvision

print("torch", torch.__version__)
print("torchvision", torchvision.__version__)
print("Device", "cuda" if torch.cuda.is_available() else "cpu")
print(torch.zeros(2, 1, 28, 28).shape)
```

Save package versions alongside your checkpoint, seed, and preprocessing configuration. These details help another reader reproduce the inputs. Continue with [data preparation](../data-preparation/) to build a batch of real Fashion-MNIST images.

## Establish a benchmark before switching tools

Measure data loading separately from model computation. If the CPU is waiting for image reads, moving to a GPU can shorten the forward pass while barely changing end-to-end time. When the forward pass dominates p95, a smaller model or a different runtime may help. Keep the shape, dtype, thread count, and device constant while changing one variable.

The following CPU example uses preallocated tensors and times matrix multiplication on its own. Run it after confirming that PyTorch imports correctly. Changing the batch size lets you test its effect without including tensor allocation in the timing. [PyTorch benchmark tutorial](https://docs.pytorch.org/tutorials/recipes/recipes/benchmark.html).

```python
import torch
from torch.utils.benchmark import Timer

for batch_size in (1, 32):
    features = torch.ones(batch_size, 128)
    weights = torch.ones(128, 64)
    result = Timer(
        stmt="features @ weights",
        globals={"features": features, "weights": weights},
        num_threads=1,
    ).blocked_autorange(min_run_time=0.2)
    print(f"batch={batch_size}, median={result.median * 1000:.4f} ms")
```

### Check the result

The script reports two median timings under the same single-threaded conditions. Divide the batch time by its sample count for an average cost per sample. For user-facing request latency, include both the batch processing time and any wait to form the batch. Use the measurements to compare configurations on the same machine.

Record at least the command, Python and framework versions, device configuration, input shape, and measured result. For ONNX Runtime, also record the execution provider and thread settings. Benchmark before changing runtimes and check logits from the same checkpoint as shown in [deploying with ONNX](../deploy-model/). This lets you track both speed and prediction differences.

## Isolate what broke after an environment upgrade

Start in the same terminal and environment that runs your script. Compare the interpreter, pip, and installed framework versions before reinstalling anything.

```bash
python -c "import sys; print(sys.executable)"
python -m pip --version
python -m pip show torch torchvision
python -m pip check
```

If both packages are present but importing torchvision fails inside a compiled operator, compare their installation variants as well as their versions. A working import and a finite CPU result from the earlier smoke test give you a baseline before testing CUDA or a different runtime. `pip check` checks declared dependency requirements. Actual imports and a small forward pass test additional runtime behavior. [PyTorch installation selector](https://pytorch.org/get-started/locally/).

## Verify that the framework registers your layers

PyTorch recursively discovers registered child modules when it collects model parameters, builds a state dictionary, or moves a model to a device. A plain Python list of layers can run a forward loop, but layers kept only in that list are invisible to those operations. Use `ModuleList` when you need a list of registered layers and want to control how they are invoked. [PyTorch ModuleList](https://docs.pytorch.org/docs/stable/generated/torch.nn.ModuleList.html).

```python
import torch
from torch import nn


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 2)])

    def forward(self, value):
        for layer in self.layers:
            value = layer(value)
        return value


model = Encoder()
assert model(torch.zeros(3, 4)).shape == (3, 2)
assert sum(parameter.numel() for parameter in model.parameters()) == 30
assert "layers.1.weight" in model.state_dict()
```

The first layer has 20 parameters and the second has 10. Replacing `ModuleList` with a plain list preserves the output shape while the parameter check fails. Inspect `named_parameters()` and `state_dict()` when a new block produces outputs but its weights never update or appear in a checkpoint.
