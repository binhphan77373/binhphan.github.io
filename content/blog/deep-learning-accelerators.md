# Understanding Accelerators for Deep Learning on Embedded Devices

An accelerator can perform repeated tensor operations with specialized arithmetic and memory. Embedded systems may expose a GPU, an NPU, or a dedicated inference block. Actual speed depends on which graph operations use it, how often tensors move, and how effectively the workload uses the hardware.

## Follow the data through an accelerator

A convolution reads weights and input tiles, accumulates products, and writes an output tile. A local buffer can reuse weights and activations before moving to the next tile. If tiles or intermediate outputs spill to external memory, traffic increases. Fusing successive operations can keep intermediate values on chip and reduce reads and writes. [NVDLA hardware architecture](https://nvdla.org/hw/v1/hwarch.html).

Check whether the accelerator accepts the camera format, tensor layout, and precision you plan to use. Two fast kernels separated by a costly format conversion can make the complete pipeline slow. Small layers and batch-one workloads may also have limited parallel work per kernel launch.

## Bound performance with arithmetic intensity

Let $P_{\mathrm{peak}}$ be peak arithmetic throughput and $B$ the bandwidth at the relevant memory boundary. If the workload performs $I$ operations per byte moved through that boundary, a simple roofline bound is

$$
P\leq\min(P_{\mathrm{peak}},B I)
$$

With a peak of 1 trillion operations per second, bandwidth of 5 GB/s, and intensity of 20 operations per byte, the bandwidth term is 100 billion operations per second. The example is bandwidth-limited under this estimate. State which memory boundary supplies the bandwidth and whether multiply-accumulates count as one or two operations. The bound says how fast the workload could run under the stated capacities. Measured performance can be lower. [The Roofline model](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html).

## Inspect fallback and transfer costs

Start with a known model that runs on the CPU. Use its outputs as a reference. For the accelerated version, inspect the provider or compiler logs for supported operations and CPU fallback. Record layout changes, quantization boundaries, and CPU-to-device transfers. In a partitioned graph, the expensive part may be an intermediate tensor crossing a boundary repeatedly. [ONNX Runtime execution providers](https://onnxruntime.ai/docs/execution-providers/).

## Design a comparison with the right workload

Use the same sample set, model resolution, batch size, and threading when comparing devices or runtimes. Time preprocessing, inference, transfers, and postprocessing separately, then measure total latency. Record precision and quality too, since a lower-precision version can change outputs. Run long enough to capture sustained behavior. If the accelerator is underused at batch one, compare batching only where extra waiting time is acceptable. [Measuring queueing and latency](../model-optimization/). [Embedded AI platforms](../embedded-ai-platforms/).
