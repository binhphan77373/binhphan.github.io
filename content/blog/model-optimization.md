# Finding the Bottleneck Before Optimizing a Model

Suppose an application needs to classify 30 images per second on a CPU. A smaller model might help, but end-to-end speed also depends on decoding, preprocessing, and data copies. Measure each stage first, then compare optimization candidates on the same images.

## Establish a baseline on the target device

Record macro-F1, artifact size, peak memory, and p50 and p95 latency. About 95% of measurements fall at or below p95. Measure cold start separately, then warm up and benchmark with the same batch size, runtime, thread count, and input shape. On a GPU, synchronize the device when timing or use GPU timing events. State whether the measurement covers inference alone or the entire image-to-prediction pipeline. [ONNX Runtime performance tuning](https://onnxruntime.ai/docs/performance/tune-performance/).

## Distinguish latency from throughput

Latency measures how long one request takes. Throughput measures how many images or requests a system processes per unit of time. Sequential inference at 40 ms per image gives about 25 images per second. An eight-image batch in 160 ms gives about 50 images per second, but an individual image still waits for its batch to finish and may wait to form the batch. Match the benchmark to the way the application receives requests.

$$
\mathrm{Throughput} = \frac{N_{\mathrm{images}}}{\Delta t}
$$

Report the number of observations behind p95. With the nearest-rank method, p95 is the value at position $\lceil 0.95n\rceil$ in the sorted list of $n$ measurements, counting from one. For latencies of 18, 19, 21, 25, and 40 ms, p50 is 21 ms and p95 is 40 ms. With five measurements, the single slowest request determines p95. For a continuous camera workload, collect enough requests to include image loading and sustained load. Separate cold start to expose runtime initialization and model loading costs.

### Include queueing at the offered request rate

A benchmark that waits for each response before sending the next request adapts its arrival rate to the service. A camera can keep sending frames regardless of how quickly inference finishes. A single worker taking 40 ms per frame can complete 25 frames per second. If 30 frames arrive every second and the system queues all of them, the backlog grows by about five frames per second and waiting time rises. Sending the next frame only after the previous one finishes leaves that backlog out of the measurement. [Schroeder and colleagues on open and closed workload models](https://www.usenix.org/legacy/events/nsdi06/tech/full_papers/schroeder/schroeder.pdf).

Test at an arrival rate and burst pattern that resemble the application. Measure latency from frame arrival to prediction, alongside throughput, queue depth, and dropped-frame rate. A bounded queue or a policy that discards stale frames can protect latency at the cost of coverage, so report both the latency of processed frames and the fraction that were processed.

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

Compute end-to-end p95 from total request times. For example, if one image takes 30 ms to decode and 8 ms to infer and another takes 5 ms to decode and 25 ms to infer, their totals for those two stages are 38 and 30 ms. Summing each stage's maximum gives 55 ms, a total neither request experienced. Keep stage-level timings paired by request so you can trace what happened near the end-to-end p95. [PyTorch benchmark tutorial](https://docs.pytorch.org/tutorials/recipes/recipes/benchmark.html).
