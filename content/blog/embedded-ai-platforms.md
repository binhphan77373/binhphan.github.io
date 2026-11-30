# Choosing an Embedded Computing Platform for AI

An AI platform needs to run the model and the surrounding application. A camera interface, preprocessing budget, software stack, power availability, and update mechanism can determine whether a board is suitable. Start with the target input format and a measured or estimated workload.

## Compare the kinds of systems you can deploy on

| Platform | Good starting workload | First constraint to check |
| --- | --- | --- |
| Microcontroller | Small sensor classifiers or wake-word detection | SRAM for tensors and flash for code and weights |
| Linux CPU board | Prototype with standard camera and runtime APIs | Sustained CPU load, RAM, and heat |
| System-on-chip with GPU or NPU | Higher-rate detection or multiple input streams | Supported models, drivers, operator placement, and memory movement |

A Raspberry Pi computer is an example of a Linux-capable board family. Jetson modules are examples that combine an embedded CPU and GPU. Check the specific module, software release, and interfaces you plan to use. An accelerator on a board may require a separate compilation step or an operator subset. [Raspberry Pi hardware documentation](https://www.raspberrypi.com/documentation/computers/raspberry-pi.html). [NVIDIA Jetson modules](https://developer.nvidia.com/embedded/jetson-modules).

## Estimate the buffer cost before benchmarking

A model can use compact inputs while the rest of the pipeline handles much larger buffers. Two 640 × 480 RGB8 frames require 1,843,200 bytes, about 1.76 MiB, before row padding or alignment. The same size of 8-bit NV12 data takes about 0.88 MiB for two tightly packed frames because its chroma planes are subsampled. You still need room for a resized inference tensor, model activations, and any conversion buffers. [Camera pixel formats](../vision-sensors/).

Draw a memory budget with a row for each simultaneous buffer. Write down whether the camera, CPU, and accelerator share memory or need copies. For a microcontroller with a fixed tensor arena, also allocate stacks, driver buffers, and task state before attempting inference.

## Check the software path on the target

Deploy a known small model as a smoke test. Confirm the input tensor layout and output labels using one reference image. Inspect which operations the accelerator executes and whether any fall back to the CPU. A model that loads successfully can still have expensive conversion or transfer steps. Compare end-to-end latency on the CPU and accelerator with the same inputs and deadline. [Edge inference frameworks](../edge-ai-frameworks/).

## Decide using sustained workload measurements

Run a fixed-duration test with the camera active and the enclosure closed if that reflects normal use. Record processed frames, missed frames, maximum memory use, device temperature, and energy per valid output. A short run can hide throttling or a buffer backlog. Choose the platform that satisfies the application's workload and leaves enough room for updates and other tasks. [Edge power measurement](../edge-power-efficiency/). [Designing an edge pipeline](../edge-deep-learning/).
