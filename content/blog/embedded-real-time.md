# Meeting Real-Time Deadlines in Embedded Inference

Real-time processing is about completing work by a deadline. A fast average can coexist with missed frames or late decisions. Start with a defined event, such as a camera exposure, and the time by which its result must be available.

## Define period, execution time, and deadline

The **period** is the time between recurring releases. **Execution time** is how long a task needs to run. The **relative deadline** is how long it has from release to completion. At 30 frames per second, frames arrive about every 33.3 ms. An application may allow 40 ms from capture to decision, so two frames can be in flight at the same time.

A hard deadline requires a bound because a miss is considered a failure. A soft deadline allows occasional late results at a specified cost. A p95 measurement describes the observed tail of a test workload. A hard real-time claim also needs bounds on execution, interrupt interference, scheduling, and blocking. [Linux deadline scheduling terminology](https://docs.kernel.org/scheduler/sched-deadline.html).

## Trace how one slow frame delays the next

This standard-library Python example simulates a first-in, first-out queue with one worker and no drops. The second frame takes 50 ms. Later frames wait if the worker remains busy.

```python
arrivals = [0, 33, 66, 99, 132]
service_times = [25, 50, 25, 25, 25]
finished = 0
latencies = []
for arrival, service in zip(arrivals, service_times):
    start = max(arrival, finished)
    finished = start + service
    latencies.append(finished - arrival)

deadline = 40
assert latencies == [25, 50, 42, 34, 26]
print("Deadline misses:", sum(value > deadline for value in latencies))
```

There are two misses. The third frame has normal service time and still misses its deadline because it waits behind the second. This is why end-to-end latency must include queueing.

## Give short, time-sensitive work a defined budget

Avoid putting long inference calls inside interrupt handlers. A short handler can notify a processing task while the scheduler allows other time-sensitive work to run. For a fixed-priority scheduler, choose priorities with the actual task timing and shared resources in mind. A task that holds a lock can delay another task. Review blocking, interrupt load, and any driver's non-preemptible work before claiming a deadline guarantee. [FreeRTOS scheduling](https://www.freertos.org/Documentation/02-Kernel/02-Kernel-features/01-Tasks-and-co-routines/04-Task-scheduling).

## Pick a queue policy and measure missed work

If recent results are more useful than old ones, replace a pending frame with a newer frame when the queue is full. Preserve a frame counter and report discarded or expired inputs. For applications that must process each sample, capacity must match the offered workload, including bursts. Use controlled load tests to measure deadline misses, input coverage, queue depth, and the age of each response. [End-to-end performance and offered load](../model-optimization/).
