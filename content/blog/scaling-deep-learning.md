# Scaling Deep Learning Under a Compute Budget

Scaling a model changes how much compute, data, and memory it needs. A larger network may learn more from the same task. With a fixed training budget, each update can also become more expensive, leaving fewer tokens or examples to train on. The relevant question is which combination delivers better validation performance for the cost.

## Define the budget and the unit of work

For a rough dense language-model estimate, let $N$ be parameter count and $D$ be the number of training tokens processed. A common approximation for forward and backward training compute is

$$
C\approx 6ND
$$

The estimate treats parameter multiplications as the main work. It ignores several costs, including parts of attention, embeddings, data input, and distributed communication. Effective throughput also depends on the hardware and runtime. Use measured accelerator hours and training throughput alongside the estimate. [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556).

## Compare runs with equal estimated compute

One billion parameters trained on 100 billion tokens and two billion parameters trained on 50 billion tokens both have an estimated cost of $6\times10^{20}$ FLOPs. The larger model processes half as many tokens in this example. To compare them, hold the tokenizer, data recipe, validation split, and evaluation definition fixed where possible. Count processed tokens separately from unique tokens when data repeats.

Chinchilla studied this trade-off for a particular family of language models and training data. The reported allocation depends on that setting. For a vision task, changes in resolution, augmentation, or patch size can alter the cost of each example, so measure throughput at each candidate setting.

## Estimate what can fit in memory

Weights, gradients, optimizer state, and activations all contribute to training memory. A billion parameters at two bytes each require about 2 GB for weights alone. During training, gradients and optimizer buffers increase the total. Even a fixed network can exceed memory when you increase batch size, input resolution, or sequence length.

Mixed precision, gradient accumulation, and activation checkpointing address different constraints. Accumulation uses several microbatches for one optimizer update. Checkpointing saves selected activations and recomputes others during backpropagation. Compare memory and examples per second after applying each change. [Activation memory](../architectures/).

## Run a small scaling experiment first

1. Choose several model sizes that can all finish on your hardware.
2. Record validation loss, throughput, memory, and examples or tokens processed at multiple checkpoints.
3. Plot validation loss against both processed examples and wall-clock time.
4. Set aside final test data and choose the model using validation results and a serving budget.

If a wider model gives slightly better validation loss but violates inference latency, measure model size and service cost alongside training compute. When training runs are noisy, repeat promising settings before extrapolating. [Designing a repeatable search](../hyperparameter-tuning/). [Benchmarking inference](../model-optimization/).
