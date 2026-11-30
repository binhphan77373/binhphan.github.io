# Model Optimization for Embedded Inference

An embedded model must fit the deployment budget after conversion. Set limits for model storage, peak RAM, latency, and acceptable quality loss. Include sensor buffers and runtime workspaces in the memory limit. Then compare optimization techniques one change at a time.

## Quantize to a precision the device supports

INT8 can reduce weight storage from four bytes per FP32 value to one byte per quantized value, before accounting for scale parameters and metadata. Quantized activations can also reduce traffic if the runtime executes the graph at that precision. For static quantization, calibrate with representative inputs and keep a separate evaluation set. Compare the model's quality and operator placement on the device, since unsupported operators may be executed at higher precision. [INT8 quantization walkthrough](../quantization/).

## Prune channels the runtime can avoid computing

With unstructured pruning, many values can become zero while the dense tensor keeps the same shape. Channel pruning rebuilds the layer with fewer output channels and adjusts the next layer's input channels. That can reduce activation size and arithmetic even on a dense runtime. Check that the new channel widths use efficient kernels on the target. Compare against the unpruned model and fine-tune the smaller model before measuring final quality. [Structured pruning walkthrough](../pruning-sparsity/).

## Distill into a student designed for the target

Choose a student with suitable operators and memory use. During training, use the teacher's predictions alongside labels. At inference, the deployed artifact contains the student. Train a same-size student using labels alone as a control. A large teacher can still transfer its mistakes, so compare class-specific errors as well as the aggregate. [Knowledge distillation walkthrough](../knowledge-distillation/).

## Choose a model using the full budget

Suppose the model allocation is 500 KiB of flash and peak RAM must stay at or below 200 KiB. The latency budget is p95 of 33 ms and macro-F1 can drop by at most 0.010. The following numbers are illustrative and assume the same capture pipeline and device.

| Candidate | Model size | Peak RAM | p95 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| FP32 reference | 420 KiB | 240 KiB | 45 ms | 0.873 |
| INT8 | 118 KiB | 188 KiB | 28 ms | 0.867 |
| Channel-pruned INT8 | 100 KiB | 174 KiB | 25 ms | 0.852 |
| Distilled INT8 student | 95 KiB | 166 KiB | 23 ms | 0.866 |

INT8 and the distilled INT8 student satisfy all four limits. The channel-pruned version misses the quality target of 0.863. INT8 by itself needs less retraining. The distilled version gives more RAM and latency headroom. Run the same comparison under sustained capture, and repeat it for any later change to the preprocessing or compiler. [Measuring energy on the device](../edge-power-efficiency/). [Benchmarking model optimization](../model-optimization/).
