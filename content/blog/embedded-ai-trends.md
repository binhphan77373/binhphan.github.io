# Evaluating Trends and Challenges in Embedded AI

Efficient arithmetic, new accelerators, and portable runtimes can all expand what a device can run. A capability claim becomes meaningful when it specifies the model, device, runtime, task, and operating conditions. Use those details to see whether the result applies to your application.

## Look at where model and runtime design meet

Work such as MCUNet explores designing models and execution together to fit limited flash and SRAM. A network with fewer parameters can still exceed the device's memory limit if early layers need large activations. Track peak activation memory and include capture buffers, stacks, and runtime scratch space. Use a task-oriented benchmark such as MLPerf Tiny to understand standardized measurement, then test your own inputs and quality target. [MCUNet](https://proceedings.neurips.cc/paper/2020/hash/86c51678350f656dcc7f490a43946ee5-Abstract.html). [MLPerf Tiny](https://mlcommons.org/benchmarks/inference-tiny/).

## Treat portability as a testable property

Edge runtimes can lower a model to different backends. A graph that exports successfully may use different kernels, precision, or fallback paths on another device. Track the operators delegated, the peak memory, and the error on fixed reference inputs for each board and software version. Use the same application pipeline when comparing performance. [ExecuTorch documentation](https://docs.pytorch.org/executorch/stable/index.html). [Edge frameworks and runtime trade-offs](../edge-ai-frameworks/).

## Design for updates and device variation

Treat the model, preprocessing, labels, and runtime requirements as one release. Stage the release on a small fleet or test set before expanding it. Define what happens when an update is interrupted or the new bundle fails its startup checks. Re-run the pixel and output contracts before accepting the update. Keep a versioned set of representative examples for devices with different cameras or hardware revisions.

Once deployed, track workload and outcome together. If a device slows down after warming up, inspect temperature and sustained throughput. If a new camera changes the input distribution, verify preprocessing before attributing a quality drop to model training. Log the affected version and capture conditions so the issue can be reproduced. [Monitoring ML in production](../ml-in-production/).

## Turn each trend into a comparison

| Claim to test | Experiment | Record |
| --- | --- | --- |
| A new accelerator runs inference faster | Run the same inputs after warm-up on both execution paths | Operator placement, p95, output differences, and transfers |
| Quantization saves battery energy | Replay the same arrival pattern and duty cycle | Energy per valid result, deadlines, and class-level scores |
| Local processing reduces dependence on a network | Replay a temporary network interruption | Local latency, buffered results, and recovery behavior |
| A single model works across boards | Validate on each board and input source | Peak RAM, sustained heat, and errors by group |

Pick a target, keep its acceptance criteria fixed, and keep enough information about the run to reproduce it after the next software update. [Energy measurement](../edge-power-efficiency/). [Choosing an embedded platform](../embedded-ai-platforms/).
