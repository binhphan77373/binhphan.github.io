# Choosing Between CNNs, RNNs, Transformers, and Vision Transformers

An architecture determines how different parts of the input exchange information. Adjacent pixels often matter to one another. A word may depend on context from earlier in a sentence. Sensor readings can arrive one step at a time. Each input structure suggests a different baseline.

## Four ways to process structured inputs

- **CNNs** slide filters across an image and reuse their weights at different positions. Early layers often capture local features. Later layers combine information over larger regions. ResNet adds shortcuts between blocks. [The ResNet paper](https://arxiv.org/abs/1512.03385).
- **RNNs** update a hidden state at each time step. LSTMs and GRUs use gates to control which information is retained. Sequential processing fits streaming inputs but limits parallelism across time steps. [PyTorch RNN API](https://docs.pytorch.org/docs/stable/generated/torch.nn.RNN.html).
- **Transformers** mix information across tokens using self-attention, positional information, and masks. Full attention considers every pair of positions, so sequence length strongly affects memory use. [The Transformer paper](https://arxiv.org/abs/1706.03762).
- **Vision Transformers (ViTs)** split an image into patches and run a Transformer on the resulting tokens. A 224 × 224 image with 16 × 16 patches yields 196 patch tokens before optional special tokens. Reducing patches to 8 × 8 yields 784 tokens and increases the cost of attention. [The Vision Transformer paper](https://arxiv.org/abs/2010.11929).

## Calculate the output shape of a CNN layer

For dilation 1, the formula below gives the output height for an input of height $H$, kernel size $K$, padding $P$ on each side, and stride $S$. The same reasoning applies to width. A kernel of 3 with padding 1 and stride 1 preserves a height of 28 pixels. A subsequent 2 × 2 max-pool with stride 2 reduces it to 14.

$$
H_{\mathrm{out}} = \left\lfloor \frac{H+2P-K}{S} \right\rfloor + 1
$$

A 3 × 3 convolution with 16 input channels and 32 output channels has $32(16\cdot 3\cdot 3+1)=4640$ parameters with a bias and no grouping. Increasing the image resolution leaves the parameter count unchanged while applying the same filters at more positions. [Conv2d output dimensions and weights](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html).

### Trace which input pixels a feature can see

Output shape tells you how many features are produced. The theoretical receptive field tells you how much of the input could affect one output position. Track the receptive-field size $r_\ell$ and the spacing $j_\ell$ between neighboring output positions measured in input pixels. Start with $r_0=j_0=1$. A layer with kernel $K_\ell$, stride $S_\ell$, and dilation $D_\ell$ updates them as follows. [Computing receptive fields in CNNs](https://distill.pub/2019/computing-receptive-fields/).

$$
r_\ell=r_{\ell-1}+(K_\ell-1)D_\ell j_{\ell-1},\qquad
j_\ell=j_{\ell-1} S_\ell
$$

For the tutorial CNN's convolution, pool, convolution, and pool, the receptive-field widths are 3, 4, 8, and 10 pixels. The final feature map has positions spaced four input pixels apart. Near the padded border, part of the 10 × 10 field falls outside the real image. The final classifier reads all positions after flattening and can therefore combine evidence across the full image. [The tutorial CNN's layer order](../build-train-model/).

## Read attention through its tensor dimensions

Within one attention head, each token has a query and key of length $d_k$. The product $QK^\top$ scores each query against each key. After scaling by $\sqrt{d_k}$, softmax over the key dimension turns the scores into weights used to aggregate $V$. Masks can exclude padding or block future positions in an autoregressive model.

$$
\operatorname{Attention}(Q,K,V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

With 196 image tokens, a head computes 38,416 pairwise scores. With 784 tokens, it computes 614,656, a sixteenfold increase. This count describes full attention before factoring in optimized kernels, batch size, or head count. Consider input resolution alongside parameter count when explaining speed differences between a CNN and a ViT. [The Transformer paper](https://arxiv.org/abs/1706.03762). [The Vision Transformer paper](https://arxiv.org/abs/2010.11929).

## Practice selecting a baseline

On a small image dataset, start with a pretrained CNN and compare it with a pretrained ViT on the same split. For streaming sensor sequences, try a GRU and time each state update. Record macro-F1, parameter count, and latency on the same device. Together, these measurements show whether any quality improvement is worth the extra compute.

## Match the baseline to the data

| Task | Baseline to try | What to check |
| --- | --- | --- |
| Product recognition in still images | Pretrained CNN | Keep resizing consistent and measure errors by product group |
| Streaming sensor prediction | GRU | Time each update and measure the hidden state's memory |
| Linking distant tokens | Transformer | Measure actual sequence lengths and the cost of keeping the full context |
| Image classification at several resolutions | Pretrained CNN or ViT | Check patch size, resolution, and downsampling cost |

CNNs are a good fit when local patterns matter. RNNs pass a state from one step to the next, so the number of sequential updates rises with sequence length. Full attention can connect two positions in one layer, with a number of pairwise scores that grows quadratically. For video, distinguish the cost of encoding each frame from the cost of modeling time before you switch architectures.

## Predict tensor shapes before running the model

Use `make_model` from the [CNN training tutorial](../build-train-model/). Calculate each layer's output shape for a 28 × 28 image, then loop through the `nn.Sequential` layers to check your calculation.

```python
import torch

from train import make_model

value = torch.zeros(2, 1, 28, 28)
with torch.inference_mode():
    for block in make_model().eval():
        value = block(value)
        print(type(block).__name__, tuple(value.shape))
```

### Check the result

After two pooling layers, the shape should be `(2, 32, 7, 7)`. Flattening gives `(2, 1568)`. The final layer returns `(2, 10)`. Try 32 × 32 inputs. The feature map becomes 8 × 8 before flattening and the linear layer reports a size mismatch. You can enforce 28 × 28 at preprocessing or replace the last pooling operation with one that produces a fixed output size and evaluate the model again. Save the chosen input convention with your checkpoint.

## Estimate activation memory separately from weights

The same parameter count can serve very different input sizes. A 32-channel feature map at 14 × 14 contains 6,272 values per image. At 28 × 28, it contains 25,088 values even when the convolution's parameters stay the same. At FP32, that is about 25 kB versus 100 kB for that activation alone.

For full attention on 196 tokens, an explicitly materialized score matrix contains 38,416 entries per head and image, or roughly 150 KiB at FP32. With 784 tokens it contains 614,656 entries, or about 2.34 MiB. These are sizes of one dense intermediate. Actual peak memory also depends on heads, batches, other activations, and the selected kernel. Some attention implementations avoid materializing the entire matrix. Record input resolution and batch size when comparing peak memory. [PyTorch scaled dot-product attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).
