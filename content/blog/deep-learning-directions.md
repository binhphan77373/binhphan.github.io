# Reading Deep Learning Progress and Open Research Questions

Deep learning systems combine training data, model architecture, and an inference environment. Progress on any one can change the cost or usefulness of the whole system. A strong research result describes which task improved, what resources it used, and what the evaluation covers.

## Put benchmark improvements in context

The 2026 AI Index reviews technical performance across different tasks and benchmarks. For one result, record the evaluation date, task, model version, input access, and scoring rule. An answer that uses tools or multiple attempts can use a different amount of compute from a single model response. Keep output budgets and tool access fixed when attributing a gain to the model. [Stanford HAI 2026 AI Index, Technical Performance](https://hai.stanford.edu/assets/files/ai_index_report_2026_chapter_2_technical.pdf).

Benchmarks can become saturated. When several models score highly, check more difficult inputs and domains with different capture conditions. For small differences, repeat evaluation and report variation across tasks or seeds. Choose a quality measure that matches the decision the system supports.

## Follow research on efficient inference

An improvement can come from an equivalent computation implemented more efficiently. FlashAttention-2 studies the work partitioning of exact attention and reports performance on tested hardware. SmoothQuant studies how to reduce the difficulty of quantizing both weights and activations in language models. Each result depends on its workload and target kernels. For long-context serving, also account for key–value cache size and report prefill and decoding separately. [FlashAttention-2](https://arxiv.org/abs/2307.08691). [SmoothQuant](https://arxiv.org/abs/2211.10438). [Attention inference and caching](../attention-transformers/).

## Connect open questions to a measurable experiment

| Research question | Comparison to run | Report with the headline score |
| --- | --- | --- |
| Do learned features transfer to a new sensor? | Compare frozen probes on held-out cameras | Labeled examples per camera and confidence intervals |
| Does a longer context help? | Keep questions fixed and vary useful and distracting context | Prompt length, time to first token, and error type |
| Can a compressed model serve locally? | Compare original and compressed artifacts on the target | Peak RAM, p95 latency, energy, and group-level errors |
| Does a multimodal system use the right input? | Pair images that differ in one relevant attribute | Predictions on both inputs with prompting held fixed |

These questions connect research to outcomes you can reproduce. For example, a long prompt can improve recall of an earlier detail while raising memory use and latency. Report the quality change and the cost in the same experiment.

## Read a future claim as a hypothesis

Write down the next observation that would change your view of a method. For a claim about generalization, select a new test population and fix its admission criteria before comparing models. For a claim about efficiency, measure wall-clock time and energy at a set quality target. Compare against a straightforward baseline such as transfer learning or a smaller model. Track coverage, error handling, and accessibility along with average performance when results guide a deployment. [Auditing bias](../ethics-bias/). [Practical edge inference](../edge-deep-learning/).
