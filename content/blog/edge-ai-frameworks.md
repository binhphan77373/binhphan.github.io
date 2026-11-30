# Choosing an Inference Framework for Edge AI

An edge inference stack converts a trained model into an artifact and executes it through a runtime. The best choice depends on the target operating system, supported operators, precision, memory, and accelerator. Test the exact exported artifact on the intended device.

## Match the runtime to the device

| Runtime | Where to consider it | What to verify first |
| --- | --- | --- |
| LiteRT | Mobile and other supported edge environments | Model conversion and the device's supported execution path |
| LiteRT for Microcontrollers | Devices with limited RAM and a small runtime | Operator list, fixed tensor arena size, and input precision |
| ONNX Runtime | Platforms that can run the ONNX model with a suitable execution provider | Operator partitioning, fallbacks, and available providers |
| TensorRT | Supported NVIDIA GPU deployments | Engine compatibility, optimization profiles, and supported precision |

Runtime capabilities can change with software and device versions. Check the exact versions you plan to ship. A TensorRT serialized engine also has compatibility constraints tied to how it was built. Record the conversion settings and retain the source model so you can rebuild for another target. [LiteRT documentation](https://developers.google.com/edge/litert). [LiteRT for Microcontrollers](https://developers.google.com/edge/litert/microcontrollers/overview). [ONNX Runtime execution providers](https://onnxruntime.ai/docs/execution-providers/). [TensorRT support matrix](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/support-matrix.html).

## Define a portable input and output contract

Record tensor names or positions, shape, layout, dtype, and label ordering. For INT8 inputs, also record scale and zero point. Include preprocessing details such as resize, channel order, and pixel value range. A runtime can accept a tensor with the correct dimensions even when it contains values in the wrong format. Store a small reference input and the expected output from the training runtime alongside the model version. [ONNX export and parity testing](../deploy-model/).

## Debug conversion in stages

1. Run the trained model on a fixed input in its reference framework.
2. Run the exported model through the target runtime's CPU path when supported.
3. Enable the desired accelerator and compare the outputs again.
4. Check quality on labeled data after quantization or other precision changes.

If step 2 fails, inspect export warnings, input metadata, and operator coverage. If step 3 fails, compare accelerator operator support and precision behavior. When outputs agree but latency is poor, profile which layers run on each backend and how often the runtime moves intermediate tensors. [ONNX Runtime profiling](https://onnxruntime.ai/docs/performance/tune-performance/profiling-tools.html).

## Benchmark the runtime with the surrounding pipeline

Use a warmed-up session, realistic inputs, and the same batch size. Measure model loading separately if startup time matters. Record peak memory, inference p95, and the time to process a complete frame with decoding and postprocessing. If two runtime versions show similar model time, differences in image conversion and input copies may decide which pipeline meets the budget. [Accelerators and memory bandwidth](../deep-learning-accelerators/). [Measuring latency and queueing](../model-optimization/).
