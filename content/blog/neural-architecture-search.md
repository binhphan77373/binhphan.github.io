# Searching for Neural Architectures That Fit a Device

Neural architecture search tries model structures inside a defined search space. It can vary layer widths, kernel sizes, block types, and input resolution. An embedded search can include measured latency and memory along with validation accuracy. The result depends on the search space, method, evaluation budget, and hardware. [MnasNet](https://arxiv.org/abs/1807.11626).

## Define a search space with constraints

Start with a baseline that already exports to the target runtime. Define choices such as 16, 24, or 32 channels for one block and 3 × 3 or 5 × 5 kernels for another. Check as you build candidates that adjacent tensor shapes match and the runtime supports each operator. Specify the allowed input sizes and the peak memory and latency limits.

Suppose the application requires p95 latency at or below 20 ms. The search can maximize validation macro-F1 over architectures $a$ that meet the limit.

$$
\max_a\ \mathrm{F1}_{\mathrm{validation}}(a)
\quad\text{such that}\quad
\mathrm{p95}_{\mathrm{device}}(a)\leq 20\ \mathrm{ms}
$$

| Candidate | Validation macro-F1 | Target p95 | Meets latency limit |
| --- | ---: | ---: | --- |
| Narrow baseline | 0.830 | 13 ms | Yes |
| Wide block | 0.861 | 26 ms | No |
| Medium block | 0.852 | 18 ms | Yes |

In this illustrative comparison, the medium block is the highest-scoring feasible candidate. Repeat its measurements if uncertainty in p95 could move it past the limit.

## Choose how to spend the search budget

Random search samples independent candidates and gives you a baseline for judging more complex search methods. A common way to make search cheaper is screening candidates after brief training. Another is training a supernet with weights shared across candidate paths. Either proxy can rank a model differently from full independent training. Retrain top candidates from scratch under a common recipe and measure again. [Random search and tuning](../hyperparameter-tuning/). [NAS-Bench-201](https://arxiv.org/abs/2001.00326).

## Measure the exported candidates

An architecture with fewer operations can run slower if the target uses an inefficient kernel for its dimensions or sends some layers back to the CPU. Measure candidate latency after export with the intended input, runtime, and thread settings. Record tail latency and peak memory under sustained requests. Limit screen tests to a consistent proxy budget, then use the full deployment benchmark for finalists. [Accelerators and memory traffic](../deep-learning-accelerators/).

## Separate search results from final evaluation

Reuse a fixed validation split during the search and retain an independent test set for the selected architecture. Compare against a hand-designed model and a random-search baseline with the same search budget. Count total training and device measurement cost, including candidates you reject. Report the accuracy, runtime, memory, and device configuration together so the reader can judge whether the result transfers to another board.
