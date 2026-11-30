# Sharing Weights in CNNs and Language Models

A CNN kernel uses the same weights as it slides across positions. This allows it to recognize a pattern at multiple locations with fewer parameters than learning a separate filter at every position. Language models can apply the same idea by tying the input embedding matrix to the output token projection. [LeCun et al. on CNNs](https://leon.bottou.org/papers/lecun-98h). [The paper on tying embeddings](https://arxiv.org/abs/1608.05859).

## Understand what shared filters imply about image shifts

With stride one on an infinite grid, shifting the input by $\Delta$ shifts the convolution output by the same amount. If $\tau_\Delta$ denotes the shift, the relation is $f(\tau_\Delta x)=\tau_\Delta f(x)$. This property is called translation equivariance. Translation invariance would require the output to stay the same when the input moves.

On finite images, padding can affect features at the border. Downsampling can also break equivariance to a one-pixel shift. For example, stride-two sampling selects values at indices 0 and 2 of $[0,1,0,0]$, yielding $[0,0]$. Move the impulse one position right to get $[0,0,1,0]$ and the sampled result becomes $[0,1]$. When the task requires stable predictions under small shifts, measure the effect of moving inputs by one or two pixels. [Zhang on downsampling and shift sensitivity in CNNs](https://proceedings.mlr.press/v97/zhang19a.html).

## Use one matrix for two operations

For a vocabulary of `V` tokens and hidden size `D`, the embeddings have shape `[V, D]`. The projection from hidden states to logits also needs weights of shape `[V, D]`. Using one tensor saves $V \times D$ parameters compared with using separate matrices. Both operations contribute gradients to the shared weight.

```python
import torch
from torch import nn
from torch.nn import functional as F

embedding = nn.Embedding(num_embeddings=1000, embedding_dim=64)
tokens = torch.tensor([[23, 42, 7]])
hidden = embedding(tokens)
logits = F.linear(hidden, embedding.weight)
print(logits.shape)  # [1, 3, 1000]
```

The example illustrates parameter sharing. A next-token model also needs layers that process context and a training objective with shifted targets. If hidden and embedding dimensions differ, add a projection to make them compatible.

## Follow the dimensions of the output projection

For a sequence of $L$ tokens, the hidden state has shape $L\times D$ when you omit the batch axis. The shared matrix $W$ has shape $V\times D$. Multiplying by its transpose produces one score for each vocabulary token at every position.

$$
Z = HW^\top, \qquad Z \in \mathbb{R}^{L\times V}
$$

Embedding looks up rows by token ID. The output projection uses every row to compute logits. Because both operations read one tensor, backpropagation adds the contributions to the shared parameter. Passing the embedding weights to `F.linear` ties the two uses. Copying those values into a separate parameter gives the matrices the same values at initialization only.

## When sharing becomes a constraint

Tying weights reduces the number of stored parameters and forces the input and output representations to use one matrix. If input and output vocabularies differ or need different features, use separate matrices or share only compatible parts. Compare the two designs with the same data, epochs, and hidden dimension to measure how the constraint affects validation loss. [The paper on tying embeddings](https://arxiv.org/abs/1608.05859).

## Measure the benefit of sharing

For the vocabulary and hidden size in the example, independent matrices need 128,000 parameters and shared weights need 64,000, before any bias. The output projection is still computed for every position, so its multiply count can stay the same. On a real model, compare parameter count, checkpoint size, validation loss, and speed.

## Estimate storage before benchmarking

Suppose a model has a vocabulary of 30,000 and a hidden size of 512. Each embedding matrix contains 15,360,000 elements. Removing one FP32 matrix saves around 61.44 MB of raw weights. Serialization and optimizer metadata can change the difference in checkpoint size. Computing all logits still depends on sequence length and vocabulary size.

$$
\Delta \mathrm{bytes}=V D b
$$

Here $b$ is the number of bytes per weight. This calculation assumes two matrices with the same shape and excludes bias, optimizer state, and compression. If the projection scores the entire vocabulary, measure logit memory separately. Weight sharing only removes duplicate parameter storage.

## Verify gradients from both uses

Append the following to the example defining `embedding` and `logits`. Compute the gradient of the shared parameter, then create separate copies with the same initial values and compare the sum of their gradients.

```python
shared_grad, = torch.autograd.grad(logits.sum(), embedding.weight)
input_weight = embedding.weight.detach().clone().requires_grad_()
output_weight = embedding.weight.detach().clone().requires_grad_()

separate_logits = F.linear(F.embedding(tokens, input_weight), output_weight)
input_grad, output_grad = torch.autograd.grad(
    separate_logits.sum(), (input_weight, output_weight)
)
torch.testing.assert_close(shared_grad, input_grad + output_grad)
```

### Check the result

The assertion should pass for the same inputs and objective. Change a few token IDs and rerun it. The lookup gradient directly affects the rows for IDs used in the sequence, while the output projection can affect many rows. If you want two modules to share weights, check that they reference the same parameter. Giving independent parameters identical starting values still lets updates change them separately.

## Check the padding row when tying embeddings

In PyTorch, `padding_idx` suppresses gradients for that row through the embedding lookup. A tied output projection still includes that row when computing logits. If padding is in the output vocabulary, it participates in softmax even when every target in a batch is a real token. [PyTorch Embedding](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html). [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html).

```python
import torch
from torch import nn
from torch.nn import functional as F

embedding = nn.Embedding(4, 3, padding_idx=0)
with torch.no_grad():
    embedding.weight.zero_()
    embedding.weight[1, 0] = 1
    embedding.weight[2, 1] = 1

tokens = torch.tensor([1, 2])
logits = F.linear(embedding(tokens), embedding.weight)
F.cross_entropy(logits, torch.tensor([2, 1]), ignore_index=0).backward()

print(embedding.weight.grad[0])
assert embedding.weight.grad[0].abs().sum().item() > 0
```

The padding row receives a gradient through the output projection. `ignore_index=0` skips positions where the target is padding. If your vocabulary prohibits emitting padding, exclude its logit from the softmax at valid positions and check that rule in generation, too.
