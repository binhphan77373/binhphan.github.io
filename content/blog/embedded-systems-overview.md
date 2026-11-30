# Understanding Embedded Systems Through a Sensor Pipeline

An embedded system is a computer built into a larger product. It reads inputs, makes decisions, and controls outputs within limits on time, memory, and power. A small sensor node may use a microcontroller with on-chip flash and RAM. A camera product may run Linux on a system-on-chip with external memory and dedicated peripherals.

## Trace a reading from the peripheral to the application

Start with a sensor that reports one sample at regular intervals. A peripheral receives the bytes. An interrupt can notify software when the read finishes. Direct memory access (DMA) can move data between a peripheral and memory without the CPU copying each word. A short interrupt handler can record completion and notify a task that processes the sample.

Ownership matters when a capture task and inference task share memory. If the consumer still uses a buffer, the producer must wait, use another buffer, or apply an explicit drop policy. A queue can hold copied samples or references to a pool of buffers. When it holds a reference, the application still manages the referenced buffer's lifetime. [FreeRTOS queues](https://www.freertos.org/Documentation/02-Kernel/02-Kernel-features/02-Queues-mutexes-and-semaphores/01-Queues).

## Separate firmware resources

| Resource | Example use | What to measure |
| --- | --- | --- |
| Flash | Firmware and model weights | Code and artifact size, including space for updates |
| RAM | Stacks, capture buffers, and activations | Peak usage with capture and inference active |
| Peripheral | Timer, camera interface, and ADC | Supported rate, format, and event timing |
| Watchdog | Recovery when software stops progressing | Time to detect a stall and recovery behavior |

Leave room for tasks that run concurrently. For example, a model can fit in available RAM before the camera starts and exhaust it once the capture buffers and inference arena are allocated.

## Check elapsed time across a timer wrap

Embedded counters often store only a fixed number of bits. Use modular subtraction for elapsed time with an unsigned counter when the elapsed interval is shorter than one full wrap. The following test uses a simulated 32-bit tick value. Save it as `ticks.c` and run `cc -std=c11 ticks.c -o ticks` followed by `./ticks`.

```c
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>

static bool elapsed(uint32_t now, uint32_t start, uint32_t period) {
    return (uint32_t)(now - start) >= period;
}

int main(void) {
    uint32_t start = UINT32_MAX - 5u;
    assert(!elapsed(3u, start, 10u));
    assert(elapsed(4u, start, 10u));
}
```

The elapsed counts are 9 and 10 ticks. A check against an absolute deadline without wrap handling can treat the same timestamps incorrectly. Set the tick unit explicitly and test both normal and wraparound behavior.

## Measure the actual pipeline

Record when the sample was captured, passed to the task, processed, and used. Inject a delayed input or stall a consumer and see what the queue does. Check that the watchdog and fault handling recover to the expected state in a test setup. Then repeat with the intended sensors and concurrent tasks. [Real-time processing and queueing](../embedded-real-time/). [Camera buffers](../vision-sensors/).
