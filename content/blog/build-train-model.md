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

Run `python train.py`. Compare training and validation loss in the logs. If loss barely changes from the start, inspect labels and pixel values and test whether the model can learn a small batch. After choosing the checkpoint, use the original test split in the [evaluation tutorial](../evaluation-metrics/).

## Try fitting one fixed batch

Before running three epochs, take a small batch and verify that the path from data to optimizer works. If loss fails to fall on a handful of repeated samples, inspect the labels, final activation, gradients, and learning rate. Keep the batch fixed and omit validation for this diagnostic.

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

Back in the main loop, record training loss, validation loss, and the saved epoch. If validation loss drops from 0.47 to 0.42 and then rises to 0.45, keep the second epoch under this rule. To resume training, also store the optimizer state, epoch number, seed, and data configuration. The example's `fashion-cnn.pt` contains weights for [evaluation](../evaluation-metrics/) and [ONNX export](../deploy-model/).
