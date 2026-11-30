# Splitting Fashion-MNIST and Checking Your Batches

Your data determines what an evaluation measures. Fashion-MNIST contains 60,000 training images and 10,000 test images. All are 28 × 28 grayscale images drawn from ten clothing classes. We keep the original test set and set aside 6,000 of the training images for validation. [The Fashion-MNIST dataset](https://github.com/zalandoresearch/fashion-mnist).

## Split before augmenting the data

Use training data to update weights, validation data to choose a checkpoint, and test data to report the final result. In a dataset you collect yourself, consecutive frames or different photos of the same product can look almost identical. Split by video ID or product ID so each group stays in one set. Compute any dataset-derived mean and standard deviation on the training set alone. [GroupShuffleSplit documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html).

## Choose a split that matches the real task

A random image split works for this Fashion-MNIST exercise, but it can bias an evaluation if images are nearly duplicated. If you take 20 consecutive frames of each product, splitting by frame can spread almost identical views across training and test. To evaluate recognition of new products, group by product ID. To predict next month's data, prefer a chronological split. Check label counts after splitting because keeping groups together can still leave too few validation samples from a rare class. [Group-based splitting](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html). [Time-based splitting](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html).

## Distinguish pixel scaling from standardization

The validation and test transforms in this example only scale pixels from [0, 255] to [0, 1]. A pixel value of 128 becomes approximately 0.502. If a model also requires standardization, use mean $\mu_c$ and standard deviation $\sigma_c$ for each channel $c$. When you estimate these statistics yourself, compute them on training data and reuse the same values for validation, test, and inference. For a pretrained backbone, follow the input conventions shipped with its weights.

$$
x_{[0,1]} = \frac{x_{\mathrm{uint8}}}{255}, \qquad x'_c = \frac{x_c-\mu_c}{\sigma_c}
$$

Choose augmentations that preserve the label. Flipping a shoe image horizontally leaves the class intact, while flipping text can alter what the model needs to recognize. For detection or segmentation, transform bounding boxes or masks together with the image. Save the index lists or split version when the dataset can change. The example seed reproduces the index order for the same source dataset, but training results can still vary across devices and software versions. [PyTorch reproducibility notes](https://docs.pytorch.org/docs/stable/notes/randomness.html).

### Estimate channel statistics across pixels

To fit one mean and standard deviation per channel, use the training split with the deterministic resize and scaling that precede standardization. For one channel, let $N$ count all resulting training pixels in that channel. The population statistics are

$$
\mu=\frac{1}{N}\sum_{i=1}^{N}x_i,\qquad
\sigma^2=\frac{1}{N}\sum_{i=1}^{N}(x_i-\mu)^2
$$

Two equal-sized images with constant values 0.2 and 0.8 each have standard deviation zero. Across both, the mean is 0.5 and the standard deviation is 0.3 because pixel values differ between images. Averaging per-image standard deviations misses that variation. When computing statistics in batches, weight by pixel count and combine the moments across batches. Handle a constant channel explicitly because dividing by its standard deviation is undefined. [PyTorch channel-wise normalization](https://docs.pytorch.org/vision/stable/generated/torchvision.transforms.Normalize.html).

## Create `data.py`

Install `torch` and `torchvision` using the [PyTorch installation guide](https://pytorch.org/get-started/locally/). Load the original training set twice so random horizontal flips apply only to the training subset. `ToTensor` converts grayscale `uint8` images to `float32` tensors in [0, 1]. Use the same convention in the training and deployment articles.

```python
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def make_loaders(root="./data", batch_size=128):
    to_tensor = transforms.ToTensor()
    augmentation = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        to_tensor,
    ])
    train_source = datasets.FashionMNIST(
        root, train=True, download=True, transform=augmentation
    )
    val_source = datasets.FashionMNIST(
        root, train=True, download=True, transform=to_tensor
    )
    test_set = datasets.FashionMNIST(
        root, train=False, download=True, transform=to_tensor
    )

    generator = torch.Generator().manual_seed(42)
    indices = torch.randperm(len(train_source), generator=generator).tolist()
    val_set = Subset(val_source, indices[:6000])
    train_set = Subset(train_source, indices[6000:])

    return (
        DataLoader(train_set, batch_size=batch_size, shuffle=True),
        DataLoader(val_set, batch_size=batch_size),
        DataLoader(test_set, batch_size=batch_size),
    )


if __name__ == "__main__":
    train_loader, val_loader, test_loader = make_loaders()
    images, labels = next(iter(train_loader))
    print(len(train_loader.dataset), len(val_loader.dataset), len(test_loader.dataset))
    print(images.shape, images.dtype, labels.shape, labels.dtype)
```

Run `python data.py`. The split sizes are 54,000, 6,000, and 10,000. A full batch has shape `[128, 1, 28, 28]` and the labels have shape `[128]`. Reuse `make_loaders` when you [train the CNN](../build-train-model/).

## Verify the split before training

A seed recreates the sampling order, but you still need to check the split. Mixing up the two `Subset` objects could make both training and validation consume the same indices. Save the following as `check_data.py` beside `data.py`. Compare indices from the two subsets of the original training data. The original test set is a different source, so index 0 in the training set and index 0 in the test set refer to different images.

```python
import torch

from data import make_loaders

train, validation, test = make_loaders()
train_split, val_split = train.dataset, validation.dataset
assert len(train_split) == 54_000
assert len(val_split) == 6_000
assert len(test.dataset) == 10_000
train_indices, val_indices = set(train_split.indices), set(val_split.indices)
assert len(train_indices) == len(train_split)
assert len(val_indices) == len(val_split)
assert train_indices.isdisjoint(val_indices)
assert train_indices | val_indices == set(range(len(train_split.dataset)))

images, labels = next(iter(validation))
assert images.shape == (128, 1, 28, 28) and images.dtype == torch.float32
assert labels.shape == (128,) and labels.dtype == torch.int64
assert images.min().item() >= 0 and images.max().item() <= 1
assert labels.min().item() >= 0 and labels.max().item() < 10

image, label = val_split[0]
repeated_image, repeated_label = val_split[0]
assert label == repeated_label and torch.equal(image, repeated_image)

for split in (train_split, val_split):
    labels = split.dataset.targets[split.indices]
    print(torch.bincount(labels, minlength=10).tolist())
```

### Check the result

Run `python check_data.py`. The two output lists should each have ten entries and total 54,000 and 6,000, respectively. Validation should contain roughly 600 images per class because this example splits randomly by index. If the index assertions fail, check how you sliced the permutation before looking at the transforms. If the pixel range fails, check how the loader converts raw bytes to tensors. For a model meant to recognize unseen objects, perform the overlap check on object or video IDs.

Alongside counts and shapes, inspect a few images with their class names. Save the dataset's `classes` list with the scaling configuration so you can reproduce class order when loading the model. The training transform can flip the same image on one read and leave it alone on another. Repeated validation reads should yield identical tensors because they use only `ToTensor()`. This separation keeps augmentation out of the data you use to select a checkpoint.
