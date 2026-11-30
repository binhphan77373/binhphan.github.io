# Following a Batch Through a Deep Learning Training Loop

Suppose a batch contains 32 grayscale images, each 28 × 28 pixels. PyTorch can represent this as a tensor with shape `[32, 1, 28, 28]`. For a ten-class problem, the model returns 32 rows with ten **logits** per row. Each logit is a raw class score. The labels form a `[32]` tensor of integer class indices from 0 to 9.

## Forward pass, loss, backward pass, and update

The forward pass computes predictions using the inputs and current weights. The loss summarizes the prediction error as a scalar. Backpropagation uses the chain rule to compute gradients of the loss with respect to the weights. The optimizer uses those gradients to update the parameters, with the learning rate controlling the step size. PyTorch's `backward()` accumulates gradients, so clear them before computing the next update. [PyTorch training loop](https://docs.pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html).

```python
import torch
from torch import nn

torch.manual_seed(7)
images = torch.randn(32, 1, 28, 28)
labels = torch.randint(0, 10, (32,))
model = nn.Sequential(nn.Flatten(), nn.Linear(28 * 28, 10))
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

optimizer.zero_grad()
logits = model(images)
loss = nn.CrossEntropyLoss()(logits, labels)
loss.backward()
optimizer.step()
print(logits.shape, loss.item())
```

Pass logits directly to `CrossEntropyLoss`. Apply `softmax` after the forward pass at inference time if you need class probabilities for display. For the highest-scoring class, `argmax` on the logits is sufficient. [CrossEntropyLoss documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html).

## From logits to cross-entropy

For a sample with $C$ classes, softmax converts the logit vector $z$ into probabilities. With integer target $y$, cross-entropy is the negative log probability of the correct class. A probability of 0.8 gives a loss of about 0.223. At 0.2, the loss rises to about 1.609.

$$
p_k = \frac{\exp(z_k)}{\sum_{j=1}^{C}\exp(z_j)}, \qquad \ell(z,y) = -\log p_y
$$

You can also write the loss as log-sum-exp minus the target logit. Subtracting the maximum logit before exponentiating keeps the calculation stable for large values. `CrossEntropyLoss` takes logits and is equivalent to log-softmax followed by negative log-likelihood. Applying softmax first changes both the loss and its gradient. [PyTorch's cross-entropy definition](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html).

### Calculate cross-entropy without overflowing

Let $m=\max_j z_j$. Factoring $\exp(m)$ out of the softmax denominator gives

$$
\ell(z,y) = (m-z_y)+\log\sum_{j=1}^{C}\exp(z_j-m)
$$

For logits $[1000,999,998]$ with the first class as the target, the naive denominator contains $\exp(1000)$, which overflows ordinary floating-point arithmetic. The shifted expression becomes $\log(1+e^{-1}+e^{-2})\approx 0.408$. Adding the same constant to every logit leaves the loss and probabilities unchanged. This is also why a numerically stable implementation can shift each row by its maximum before computing the sum. [PyTorch logsumexp](https://docs.pytorch.org/docs/stable/generated/torch.logsumexp.html).

## What happens to a weight in one update?

Given the mini-batch gradient with respect to $\theta_t$, ordinary SGD takes a step in the opposite direction. A weight of 0.30 with gradient 0.40 and learning rate 0.05 becomes 0.28. A high learning rate can cause the loss to oscillate. A very low learning rate can take many epochs to show progress.

$$
\theta_{t+1} = \theta_t - \eta\,\nabla_\theta \mathcal{L}_{\mathrm{batch}}(\theta_t)
$$

The gradient depends on the current batch, so different batches can push the weights in different directions. Track average loss over several steps alongside the validation trend. The example uses a single linear layer after flattening to give you a baseline for checking the pipeline before adding convolutions. [PyTorch SGD documentation](https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html).

## Recognize when a model memorizes data

The example uses random labels to demonstrate the update. Repeat it on the same batch to see whether the loss falls. With real data, compare training and validation loss across epochs. If training loss keeps falling while validation loss rises, investigate overfitting, the data split, and label quality.

## Calculate a single sample's gradient by hand

Take logits $z=[2,1,0]$ and use class index 1 as the target. Softmax gives approximately $[0.665,0.245,0.090]$. The loss is about 1.408 because the target class has a probability of 0.245. For a single-label sample, the derivative with respect to logit $z_k$ is the predicted probability minus an indicator for the correct class.

$$
\frac{\partial \ell}{\partial z_k}
  = p_k - \mathbf{1}_{k=y}
$$

The gradient for the target logit is about −0.755. A step in the negative gradient direction would increase that logit if you optimized the logits directly. The other two gradients are positive, so their logits would decrease. In a network, the optimizer updates **weights**, and the logits change indirectly through the next forward pass. [Cross-entropy on logits](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html).

### Verify it with PyTorch

```python
import torch
import torch.nn.functional as F

logits = torch.tensor([[2.0, 1.0, 0.0]], requires_grad=True)
loss = F.cross_entropy(logits, torch.tensor([1]))
loss.backward()

expected = logits.detach().softmax(dim=1)
expected[0, 1] -= 1
torch.testing.assert_close(logits.grad, expected)
print(round(loss.item(), 3), logits.grad.round(decimals=3).tolist())
```

The output shows a loss of `1.408` and a gradient close to `[0.665, -0.755, 0.090]`. Change the target to class 0 and compare the loss and gradient. Since it has the highest logit, the loss drops and its gradient becomes negative. If loss stalls in your real model, inspect the data, check that logits and loss are finite, and then inspect the gradients and optimizer. That order helps you identify the first failing step.

### Locate the first failing training step

In the first example, replace the two lines from `loss = ...` through `loss.backward()` with this block. It checks the model output and targets before computing the loss, then checks the gradients before the optimizer step.

```python
assert labels.dtype == torch.long
assert labels.shape == (images.shape[0],)
assert logits.shape == (images.shape[0], 10)
assert torch.isfinite(logits).all()
loss = nn.CrossEntropyLoss()(logits, labels)
assert torch.isfinite(loss)
loss.backward()
for name, parameter in model.named_parameters():
    if parameter.requires_grad:
        assert parameter.grad is not None, f"No gradient for {name}"
        assert torch.isfinite(parameter.grad).all(), f"Invalid gradient for {name}"
```

A missing gradient points you toward the computation graph or a parameter that did not participate in the forward pass. A finite gradient without a parameter update points you toward the optimizer, such as the wrong parameter list or a zero learning rate. Run these checks on a small batch first because inspecting every gradient adds work to each update. [PyTorch autograd tutorial](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html).
