# Designing a Deep Learning Pipeline for Edge Devices

An edge device runs computation close to the camera, microphone, or sensor that generates the data. It can produce local results when a network is slow or unavailable. The device still needs enough time, memory, and energy to capture input, prepare tensors, run the model, and use the output.

## Decide where each stage runs

Start with a short pipeline from capture to decision. Keep low-latency steps near the input when a delayed response would be costly. For example, a camera can emit a lightweight count to a server after local detection and tracking. An offline workflow can store the count temporarily and synchronize it later. If the task changes frequently, plan how the local model and preprocessing will be updated together.

For a 640 × 480 RGB8 frame, the raw payload is 921,600 bytes. At 30 frames per second that is about 27.6 MB/s of image data before transport overhead. Compression can reduce traffic with additional encoding and decoding work. Compare the complete local and remote pipelines using their actual network and processing costs.

## Budget peak memory before choosing a model

Weights are only one memory cost. Include capture buffers, resized tensors, temporary activations, and runtime scratch space. A single full-resolution RGB frame can be larger than a small classifier. Higher layer widths or image resolutions can also increase activation memory even when a portable file looks small.

On a microcontroller, the model and tensor memory often need fixed budgets. TinyML systems such as MCUNet jointly design the network and runtime to work within limited SRAM and flash. On richer devices, check how many frames and inference requests can coexist under load. [MCUNet](https://proceedings.neurips.cc/paper/2020/hash/86c51678350f656dcc7f490a43946ee5-Abstract.html). [LiteRT for Microcontrollers](https://developers.google.com/edge/litert/microcontrollers/overview).

## Match inference cadence to what the task needs

Running a detector at 12 Hz on a 30 Hz camera is possible if the product tolerates gaps. A tracker can reuse detections between inference calls, and a classifier may only need a new frame when a trigger fires. Measure the accuracy of that policy as well as the speed. A dropped frame can hide a brief event or make a track jump.

Use a bounded queue and record frame age at the output. If inference falls behind, choose how the application handles stale frames. A monitor that displays the newest scene may favor the most recent frame. A counter that must see every object needs sufficient throughput or an input policy that preserves the relevant samples. [Real-time embedded processing](../embedded-real-time/).

## Validate on the whole device

Use labeled inputs drawn from the target sensors. Start with the same model on a reference runtime, then repeat preprocessing and evaluation on the device. Record total pipeline latency, sustainable throughput, peak RAM, and energy per useful prediction. Run long enough to observe load from capture and other tasks. Use the results to select a smaller model, a lower input resolution, or a more suitable runtime. [Embedded AI platforms](../embedded-ai-platforms/). [Power-efficient inference](../edge-power-efficiency/).
