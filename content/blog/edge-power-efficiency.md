# Measuring and Improving Energy Efficiency for Edge AI

An edge model can run quickly and still use too much energy. Measure power over the workload window and divide energy by the number of useful outputs. A battery-powered system can also spend most of its time idle, waiting for the next event.

## Distinguish power from energy

Power is measured in watts. Energy is the time integral of power, measured in joules. With regular sampling, use the sum of power times the sampling interval as an approximation.

$$
E\approx \sum_i P_i\Delta t,\qquad
E_{\mathrm{output}}=\frac{E}{N_{\mathrm{valid}}}
$$

In a hypothetical active-only comparison, one implementation uses 2 W for 10 seconds to make 100 valid predictions. That is 20 J total and 0.20 J per prediction. Another uses 2.8 W for 6 seconds, or 16.8 J total and 0.168 J per prediction. The second consumes more watts while active and less energy per valid result. For an application with idle periods, include idle energy over a common observation window.

## Measure at the boundary the battery sees

Decide whether you need accelerator energy or whole-board energy. A power meter upstream of the board includes peripherals and regulator losses downstream of the meter. Keep the camera, network, and other tasks in their expected modes. Record meter placement, sampling interval, warm-up, ambient conditions, and whether the run includes idle time. If you subtract an idle baseline, describe the resulting number as incremental energy. [MLPerf Tiny benchmark methodology and implementation](https://github.com/mlcommons/tiny).

Repeat each measurement and monitor temperature. A device may change its operating frequency after it warms up. Compare quality and processed sample counts at a steady operating point, including drops or timeout responses when the device falls behind.

## Reduce work across the pipeline

| Change to try | Energy effect to measure | Quality or timing check |
| --- | --- | --- |
| Lower input resolution | Less capture and tensor traffic | Recall for the smallest objects |
| Run inference on a trigger | Fewer inference calls during idle periods | Missed short events and wake-up delay |
| Use a supported INT8 model | Possible savings in arithmetic and memory | Equivalent preprocessing and class-level scores |
| Reuse compatible buffers | Fewer copies and conversions | Buffer ownership and frame age |

Use a repeated scenario with the same arrival pattern. Changing the camera rate can save energy by observing fewer inputs. Count the events detected so the energy result includes the quality cost. [On-device model optimization](../embedded-model-optimization/).

## Compare at the required response rate

Say an application must report detections within 80 ms. Measure energy per valid detection at that deadline and record the fraction of inputs served. If a low-power mode misses many deadlines, try a different cadence or model. For battery estimates, include the entire duty cycle and the battery and regulator assumptions. [Real-time deadlines](../embedded-real-time/).
