# Building and Training Your First CNN with PyTorch

We will train a small CNN to classify Fashion-MNIST images. Two convolutional layers extract features, and two max-pooling layers reduce each spatial dimension from 28 to 7. The final layer turns 32 × 7 × 7 features into ten logits. Save `train.py` alongside `data.py` from the [data preparation tutorial](../data-preparation/).

## Walk through each model block

Ignore the batch axis to track shapes. Padding of 1 in the first convolution produces 16 × 28 × 28, followed by 16 × 14 × 14 after pooling. The next convolution and pool produce 32 × 7 × 7. `Flatten` keeps the batch axis and yields 1,568 features per image. The model has 20,490 parameters, with 160 and 4,640 in the convolutions and 15,690 in the linear layer. You can verify this with `sum(p.numel() for p in make_model().parameters())`. [How to calculate convolution output shapes](../architectures/).

## Average the loss per sample

The final batch can contain fewer images. With 54,000 images and a batch size of 128, there are 421 full batches and a final batch of 112. An unweighted mean of batch losses would give each sample in the last batch more influence. Since `CrossEntropyLoss` returns a mean here, multiply it by the sample count $n_b$ in each batch $b$ before averaging.

$$
\mathcal{L}_{\mathrm{epoch}} = \frac{\sum_b n_b\,\mathcal{L}_b}{\sum_b n_b}
$$

Validation loss determines which checkpoint to keep. Two epochs can have the same accuracy even when one makes some incorrect predictions with much higher confidence. Cross-entropy reflects that change. To **resume training** from a particular epoch, save the optimizer state and epoch number along with weights. This example saves only what you need to restore the model for evaluation or inference. [Saving and loading PyTorch checkpoints](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html).

### Use the loss's denominator when aggregating batches

The sample-count formula above assumes unweighted cross-entropy with one class index per sample. With class weights and no label smoothing, the sample loss is weighted by the target class and the mean is divided by the sum of those weights. If you also set `ignore_index`, exclude ignored targets from both sums. For unweighted loss $\ell_i=-\log p_{i,y_i}$ and nonnegative target class weight $w_{y_i}$, the epoch loss is

$$
\mathcal{L}_{\mathrm{weighted}}
=\frac{\sum_{i\in V}w_{y_i}\ell_i}{\sum_{i\in V}w_{y_i}}
$$

Here $V$ is the set of valid targets. If two valid samples have losses 0.2 and 0.9 with weights 1 and 3, their weighted mean is 0.725. Accumulate the weighted numerator and weight sum across batches to reproduce that result even when the samples land in separate batches. A batch with zero total valid weight contributes zero to both sums. Compute the final mean only when the total weight is positive. [PyTorch class-index cross-entropy reduction](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html).

## Save a checkpoint when validation loss improves

Training computes gradients and updates the weights. For evaluation, `eval()` changes behavior in layers such as dropout and batch normalization, while `inference_mode()` turns off gradient tracking. Saving only when validation loss improves lets you restore the chosen weights later. [PyTorch training guide](https://docs.pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html).

```python
import torch
from torch import nn

from data import make_loaders


def make_model():
    return nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(32 * 7 * 7, 10),
    )


def main():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, _ = make_loaders()
    model = make_model().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_val_loss = float("inf")

    for epoch in range(1, 4):
        model.train()
        train_loss_sum = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * labels.numel()

        model.eval()
        val_loss_sum = 0.0
        with torch.inference_mode():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                loss = loss_fn(model(images), labels)
                val_loss_sum += loss.item() * labels.numel()

        train_loss = train_loss_sum / len(train_loader.dataset)
        val_loss = val_loss_sum / len(val_loader.dataset)
        print(f"Epoch {epoch} | train={train_loss:.4f} | val={val_loss:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "fashion-cnn.pt")


if __name__ == "__main__":
    main()
```

Run `python train.py`. One CPU run produced these logs.

```text
Epoch 1 | train=0.6850 | val=0.4658
Epoch 2 | train=0.4196 | val=0.4220
Epoch 3 | train=0.3703 | val=0.3692
```

The script wrote `fashion-cnn.pt` to the working directory at each improvement, so this run kept epoch 3. The exact losses can vary with the device and library versions. Check which epoch you saved before comparing runs. If both losses stay near the initial value, run the fixed-batch check below. If training loss falls but validation loss rises, check for overfitting and verify that both splits map each label to the same class. Evaluate the selected checkpoint on the original test split in the [evaluation tutorial](../evaluation-metrics/).

## Try fitting one fixed batch

Before running three epochs, save the following as `check_batch.py` beside `train.py` and run `python check_batch.py`. It verifies the path from data to optimizer using a fixed batch. If loss fails to fall on a handful of repeated samples, inspect the labels, final activation, gradients, and learning rate.

```python
import torch
from torch import nn

from data import make_loaders
from train import make_model

torch.manual_seed(42)
train_loader, _, _ = make_loaders(batch_size=64)
images, labels = next(iter(train_loader))
model = make_model()
optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
criterion = nn.CrossEntropyLoss()

for step in range(81):
    optimizer.zero_grad()
    logits = model(images)
    loss = criterion(logits, labels)
    if step in (0, 20, 40, 80):
        accuracy = (logits.argmax(dim=1) == labels).float().mean().item()
        print(step, round(loss.item(), 3), round(accuracy, 3))
    loss.backward()
    optimizer.step()
```

### Check the result

Initial loss is often near 2.3 because the model has yet to learn to distinguish ten classes. Uniform class probabilities give a loss of exactly $\log(10)$. Over repeated steps, loss on the fixed batch should drop and accuracy should rise. The values depend on the data and random initialization. Fitting a batch only demonstrates that the model can learn those particular images. The independent validation split helps you choose a checkpoint that applies to new images.

If loss becomes nonfinite during this check, inspect the input range and logits at step 0. Finite inputs and logits followed by a nonfinite loss after the first update point to the update for further investigation. The [gradient checks](../basics/#locate-the-first-failing-training-step) show where to inspect that step.
