# Understanding Attention Masks and Transformer Inference

Attention lets a query gather information from several positions. It projects tokens into queries, keys, and values. Dot products between queries and keys decide how much of each value contributes to the output. A Transformer block also uses residual connections, normalization, and a feed-forward network. Positional information lets the model distinguish different token orders. [Attention Is All You Need](https://arxiv.org/html/1706.03762).

## Track the query and key axes

For one head, $Q$ has shape $L_q\times d_k$, $K$ has shape $L_k\times d_k$, and $V$ has shape $L_k\times d_v$. The score matrix has one row per query and one column per key. Apply softmax over the key dimension in each row.

$$
\operatorname{Attention}(Q,K,V)
=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V
$$

The factor $\sqrt{d_k}$ controls the scale of the scores as the head dimension grows. For an additive mask $M$, put zero where a query can read a key and negative infinity where it cannot. A causal mask blocks future tokens. A padding mask blocks positions representing padding. If the batch uses both, each valid query needs at least one allowed key. Outputs for padded queries can be excluded from the downstream loss.

## Verify causality with two tokens

Use PyTorch's scaled dot-product attention with zero queries and keys. The allowed scores are equal, so the output is the average of visible values. The first token only sees its own value, 1. The second token sees 1 and 3, giving 2.

```python
import torch
from torch.nn.functional import scaled_dot_product_attention

queries = torch.zeros(1, 1, 2, 1)
keys = torch.zeros_like(queries)
values = torch.tensor([[[[1.0], [3.0]]]])

output = scaled_dot_product_attention(
    queries, keys, values, is_causal=True, dropout_p=0.0,
)
torch.testing.assert_close(output.flatten(), torch.tensor([1.0, 2.0]))
```

Check the mask convention when switching APIs. A Boolean `attn_mask` for this function uses true for positions allowed to participate. `nn.MultiheadAttention` uses true in its `key_padding_mask` to mark keys to ignore. Also pass a dropout probability of zero for inference when invoking the functional API. [PyTorch scaled dot-product attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html). [PyTorch MultiheadAttention](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html).

## Distinguish processing the prompt from generating tokens

During autoregressive generation, the prompt is processed first. Then new tokens are generated one step at a time. A key–value cache stores previous keys and values so the model can reuse them at the next step. Attention still reads the visible prefix, so longer context can raise memory traffic. [KV caching](https://huggingface.co/docs/transformers/en/cache_explanation).

For a single sequence, one layer with eight key–value heads, a head dimension of 64, and a context of 2,048 tokens stores about 4 MiB in FP16 for keys and values together. Multiply token count by heads, values per head, bytes per value, and two for keys plus values. Across 24 such layers, this is 96 MiB before weights, runtime buffers, and batching.

## Measure the stages separately

Record prompt length, output length, time to first token, and time per output token. A throughput result averaged over prompts can conceal the cost of serving long contexts. Repeat the test with the same batch size and masks, then compare peak memory with your cache estimate. [Activation and attention memory](../architectures/). [Latency measurement](../model-optimization/).
