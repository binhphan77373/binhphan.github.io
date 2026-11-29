# Finding the Bottleneck Before Optimizing a Model

Suppose an application needs to classify 30 images per second on a CPU. A smaller model might help, but end-to-end speed also depends on decoding, preprocessing, and data copies. Measure each stage first, then compare optimization candidates on the same images.

## Establish a baseline on the target device

Record macro-F1, artifact size, peak memory, and p50 and p95 latency. About 95% of measurements fall at or below p95. Measure cold start separately, then warm up and benchmark with the same batch size, runtime, thread count, and input shape. On a GPU, synchronize the device when timing or use GPU timing events. State whether the measurement covers inference alone or the entire image-to-prediction pipeline. [ONNX Runtime performance tuning](https://onnxruntime.ai/docs/performance/tune-performance/).

## Distinguish latency from throughput

Latency measures how long one request takes. Throughput measures how many images or requests a system processes per unit of time. Sequential inference at 40 ms per image gives about 25 images per second. An eight-image batch in 160 ms gives about 50 images per second, but an individual image still waits for its batch to finish and may wait to form the batch. Match the benchmark to the way the application receives requests.

$$
\mathrm{Throughput} = \frac{N_{\mathrm{images}}}{\Delta t}
$$

Report the number of observations behind p95. For instance, the nearest-rank method takes the 95th value from 100 sorted latencies. For a continuous camera workload, measure long enough to include image loading and sustained load. Separate cold start to expose runtime initialization and model loading costs.

## Choose metrics for the observed bottleneck

If download size matters, measure the artifact that actually ships. If RAM is limited, measure peak memory on the same workload. A smaller file can use similar RAM when the runtime decompresses it or changes the weight dtype. If validation macro-F1 falls, inspect per-class scores to see whether the loss affects a critical class. Record hardware, batch size, thread count, and the image set so the experiment can be repeated.

## Choose a technique for your goal

- [Knowledge distillation](../knowledge-distillation/) trains a smaller student using signals from a teacher.
- [Quantization](../quantization/) uses lower-precision representations for operators supported by the runtime.
- [Pruning and sparsity](../pruning-sparsity/) remove weights or structures. Speed gains depend on storage and execution kernels.
- [Hyperparameter tuning](../hyperparameter-tuning/) searches for a better training or architecture configuration within a budget.
- [Weight sharing](../weight-sharing/) reuses parameters across positions or operations.

## Compare configurations under the same conditions

Set a p95 target below 35 ms and a maximum macro-F1 loss of 0.01. Measure the baseline, then test each variant with the same data and device. If INT8 speeds up inference while end-to-end time stays high, inspect decoding and resizing and measure again. Recording acceptance criteria and benchmark conditions lets you retest after a hardware or runtime change.

## Build an experiment table around one requirement

Suppose a product requires p95 below 35 ms, macro-F1 within 0.01 of FP32, and a download below 60 kB. The values below are hypothetical. Each entry uses the same images, CPU, batch size of one, and end-to-end timing method.

| Version | Macro-F1 | End-to-end p95 | File size |
| --- | --- | --- | --- |
| FP32 | 0.872 | 42 ms | 92 kB |
| INT8 | 0.868 | 31 ms | 31 kB |
| Small student | 0.852 | 24 ms | 25 kB |

INT8 meets all three requirements. The student has lower latency but loses 0.020 macro-F1, exceeding the quality budget. Review individual class scores before release because the INT8 drop of 0.004 could still be concentrated in a critical class.

## Practice isolating the bottleneck

1. Select a few hundred representative images and warm up before timing.
2. Measure each request from image read to prediction. In the same run, also record decoding, preprocessing, inference, and postprocessing.
3. Compare two versions under identical conditions. Compute p50 and p95 from the total latency of each request.
4. If inference improves while overall p95 misses the target, inspect the slowest requests and other stages before changing the model again.

### Check the result

Compute end-to-end p95 from total request times. The slowest measurements for individual stages can occur in different requests. Record how many images you timed and how you warmed up, and reject a candidate if it violates a hard requirement. Keep stage-level timings so you can tell whether an improvement comes from the runtime or image input pipeline. [PyTorch benchmark tutorial](https://docs.pytorch.org/tutorials/recipes/recipes/benchmark.html).
