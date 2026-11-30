# When Pruning and Sparsity Make a Model Smaller

Pruning creates sparsity by setting individual weights to zero or removing groups of parameters. A simple approach ranks weights by absolute value and removes the smallest. Use validation data to learn how much sparsity the model can tolerate before quality drops significantly.

## Compare unstructured and structured pruning

Unstructured pruning can zero out individual tensor elements. The tensor keeps its dimensions and a dense kernel may still execute every operation. Structured pruning removes whole channels or filters. To reduce computation with dense kernels, rebuild the tensors and dependent layers with smaller shapes. [The Deep Compression paper](https://arxiv.org/abs/1510.00149).

## Measure sparsity for the right set of weights

If a layer has $N$ weights and $N_{\mathrm{zero}}$ zero values, its sparsity is their ratio. Measure layers separately to see whether a few layers account for most zeros even when the network-wide average is high.

$$
\mathrm{Sparsity} = \frac{N_{\mathrm{zero}}}{N}
$$

A dense tensor with one million FP32 entries uses about 4 MB for its values. At 70% sparsity, a format that stores one FP32 value and a 32-bit index per retained entry uses about 2.4 MB for values and indices, before metadata. The dense file still stores one million entries. Actual savings depend on storage format and how the runtime loads it. [PyTorch sparse tensor formats](https://docs.pytorch.org/docs/stable/sparse.html).

## Trace the effect of removing a channel

Suppose the first Fashion-MNIST convolution shrinks from 16 output channels to 12. The second convolution must then accept 12 input channels, so remove the corresponding weight slices. If batch normalization sits between them, update its parameters and statistics for the retained channels. In a residual block, preserve compatible shapes where tensors are added. Validate shapes and evaluate the rebuilt model before claiming savings.

## Measure sparsity in a PyTorch layer

The example uses a newly initialized layer to illustrate the mask. For a real model, clone a trained layer and evaluate on validation after each level of pruning.

```python
from torch import nn
from torch.nn.utils import prune

layer = nn.Linear(32, 16, bias=False)
prune.l1_unstructured(layer, name="weight", amount=0.30)
print("Sparsity:", (layer.weight == 0).float().mean().item())
prune.remove(layer, "weight")
print("Shape after pruning:", tuple(layer.weight.shape))
```

`prune.remove` folds the mask into the weights and keeps the zeros it created. If you fine-tune while preserving the pruned positions, keep the mask through the end of training. [PyTorch pruning tutorial](https://docs.pytorch.org/tutorials/intermediate/pruning_tutorial.html).

Try 10%, 30%, and 50% sparsity starting from the same checkpoint. Measure macro-F1, file size, and p95. For unstructured pruning, check whether the runtime actually uses sparse storage and kernels before attributing a speed change to the zeros.

## Inspect the mask and saved weights

During pruning, PyTorch reparameterizes `weight` and stores `weight_orig` and `weight_mask` in `state_dict()`. After `prune.remove`, the state dict contains a single `weight` tensor with zeros in the pruned positions. Its element count is unchanged. Inspecting the checkpoint helps distinguish the number of zeros from the size of the stored model. [PyTorch pruning tutorial](https://docs.pytorch.org/tutorials/intermediate/pruning_tutorial.html).

```python
from torch import nn
from torch.nn.utils import prune

layer = nn.Linear(32, 16, bias=False)
prune.l1_unstructured(layer, "weight", amount=0.30)
print(list(layer.state_dict()))

prune.remove(layer, "weight")
print(list(layer.state_dict()), layer.weight.numel())
```

### Check the result

The first output contains entries for the original weights and their mask. The second contains `weight` with 512 elements. Repeat with 70% pruning and compare the number of zeros before and after folding the mask. The zero fraction rises while the dense tensor still contains 512 values.

## Evaluate three pruning levels

Start each pruning level from the same checkpoint and keep a fourth, unmodified copy as the baseline. Compare per-class F1, zero count, and actual file size on the validation experiment. If you need faster inference with dense kernels, try channel pruning and rebuild the affected layers with matching shapes. Rerun inference checks and measure on the same device. A sparse model without suitable kernels can still execute every multiply.

## Rebuild two convolutions with fewer channels

Save this example beside `train.py` and `fashion-cnn.pt` from the [CNN training tutorial](../build-train-model/). Rank the first layer's filters by the sum of their absolute weights. Keep 12 channels and copy the same indices along the input dimension of the second convolution. The later layers still receive 32 channels. [PyTorch Conv2d weight layout](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html).

```python
from copy import deepcopy

import torch
from torch import nn

from train import make_model

dense = make_model()
dense.load_state_dict(torch.load("fashion-cnn.pt", map_location="cpu", weights_only=True))
dense.eval()
scores = dense[0].weight.detach().abs().sum(dim=(1, 2, 3))
keep = scores.topk(12).indices.sort().values
removed = torch.ones(16, dtype=torch.bool)
removed[keep] = False

smaller = deepcopy(dense)
smaller[0] = nn.Conv2d(1, 12, 3, padding=1)
smaller[3] = nn.Conv2d(12, 32, 3, padding=1)
smaller.eval()

with torch.no_grad():
    smaller[0].weight.copy_(dense[0].weight.index_select(0, keep))
    smaller[0].bias.copy_(dense[0].bias.index_select(0, keep))
    smaller[3].weight.copy_(dense[3].weight.index_select(1, keep))
    smaller[3].bias.copy_(dense[3].bias)

    batch = torch.rand(2, 1, 28, 28)
    masked_features = dense[:3](batch)
    masked_features[:, removed] = 0
    torch.testing.assert_close(smaller(batch), dense[3:](masked_features))

for network in (dense, smaller):
    print(sum(parameter.numel() for parameter in network.parameters()))
```

The parameter count falls from 20,490 to 19,298. The assertion compares the rebuilt CNN with a reference that zeros the same channels before the second convolution. After verifying that the slices match, compare quality against the original dense CNN on validation data. The final linear layer still accounts for most parameters in this example.

### Count the work saved by pruning a channel

For an ungrouped convolution, count one multiply-accumulate (MAC) for each weight used at each output position. With output dimensions $H_o,W_o$, channel counts $C_i,C_o$, and kernel dimensions $K_h,K_w$, the dense estimate per image is

$$
\mathrm{MACs}=H_o W_o C_o C_i K_h K_w
$$

| Layer | Original MACs | MACs after channel pruning |
| --- | ---: | ---: |
| First convolution, 28 × 28 output | 112,896 | 84,672 |
| Second convolution, 14 × 14 output | 903,168 | 677,376 |
| Linear classifier | 15,680 | 15,680 |
| Total | 1,031,744 | 777,728 |

This estimate leaves out bias, activations, and pooling. The rebuilt model removes about 5.8% of parameters and 24.6% of the listed MACs because each convolution weight is used at many spatial positions. Compare measured latency as well. Channel widths can affect which kernel the runtime selects, so latency can change by a different proportion. [Measuring end-to-end latency](../model-optimization/).
