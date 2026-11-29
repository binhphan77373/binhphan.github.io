# Using a Pretrained ResNet for a Small Image Dataset

With only a few hundred labeled images, training an entire network from scratch can lead it to memorize the training set. Transfer learning starts with weights learned from a large dataset and adapts them to a new task. This example uses a pretrained ResNet-18 to classify groups of RGB images you provide. [PyTorch transfer learning tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html).

## Freeze the backbone and train the head

Organize your images as `images/train/<class-name>/image.jpg`, with one directory per class. Use the same directory names in validation and test to keep the class mapping consistent. The example uses the resize, crop, and normalization transforms shipped with the weights. The first run downloads the pretrained weights. [ResNet-18 weights and transforms](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).

```python
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision.models import ResNet18_Weights, resnet18

weights = ResNet18_Weights.DEFAULT
dataset = ImageFolder("images/train", transform=weights.transforms())
loader = DataLoader(dataset, batch_size=16, shuffle=True)

model = resnet18(weights=weights)
model.requires_grad_(False)
model.fc = nn.Linear(model.fc.in_features, len(dataset.classes))
model.eval()  # Keep the backbone's BatchNorm statistics fixed.
model.fc.train()

optimizer = torch.optim.AdamW(model.fc.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()
for images, labels in loader:
    optimizer.zero_grad()
    loss = loss_fn(model(images), labels)
    loss.backward()
    optimizer.step()
```

## Separate parameter freezing from layer mode

`requires_grad_(False)` prevents gradients from accumulating in the backbone parameters. BatchNorm also tracks running statistics such as mean and variance. They can still change in training mode after the parameters are frozen. The example keeps the backbone in `eval()` to preserve pretrained statistics. If you add a loop that calls `model.train()` each epoch, explicitly set the BatchNorm blocks you want to freeze back to evaluation mode. [PyTorch BatchNorm2d documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html).

`weights.transforms()` resizes and center-crops the input. If objects tend to sit near the edge, inspect the crops before training. You can choose a crop that fits your task while keeping the backbone's channel, scaling, and normalization conventions. Save `dataset.class_to_idx` with the model so a class index has the same meaning during training and inference.

## Interpret results in light of the domain shift

Training only the head is a quick way to see whether pretrained features separate the new classes. Inspect both training and validation performance. If both are low, the features may miss task-specific information or preprocessing may have removed important detail. If training scores are high and validation scores are low, check the split, diversity, and labels before unfreezing more blocks. To try fine-tuning, start with learning rates such as $10^{-4}$ for `layer4` and $10^{-3}$ for the head, then compare on the same validation set. Balance the results against compute costs when deciding how much to unfreeze, especially with little data.

## Decide when to unfreeze more layers

Train the head for a few epochs and evaluate on validation. If your images differ significantly from ImageNet, try fine-tuning `layer4` at a lower learning rate than the head. Include the newly unfrozen parameters in the optimizer and decide whether to update BatchNorm statistics, especially with small batches. Compare head-only training, partial fine-tuning, and training from scratch on the same split. If you add training augmentation, preserve the pretrained normalization and keep validation transforms consistent across runs.

## Compare three levels of adaptation

| Setup | Parameters updated | What to measure |
| --- | --- | --- |
| Head only | Final linear layer | A fast baseline using pretrained features |
| Partial fine-tuning | Head and `layer4` | Macro-F1 gain relative to training cost |
| Training from scratch | Entire model, with random initialization | A control for quantifying the benefit of pretraining |

Split data in line with how the model will be used. For example, keep all photos of a product in one split. When classes contain few images, track validation support and variation across seeds or group-based splits. When unfreezing layers, compare frozen and updated BatchNorm statistics under the same data split, preprocessing, and evaluation budget. [Research on the transferability of learned features](https://arxiv.org/abs/1411.1792).

## Verify labels and validation accuracy

Append the following to the head-only example after the training loop. Create `images/val/<class-name>/` directories matching the training classes. Use deterministic validation transforms and check the class mapping before evaluation.

```python
validation = ImageFolder("images/val", transform=weights.transforms())
if validation.class_to_idx != dataset.class_to_idx:
    raise ValueError("Training and validation use different class mappings")

model.eval()
correct = 0
with torch.inference_mode():
    for images, labels in DataLoader(validation, batch_size=16):
        predictions = model(images).argmax(dim=1)
        correct += int((predictions == labels).sum())

print("Validation accuracy:", correct / len(validation))
```

### Check the result

The reported accuracy falls between 0 and 1. Train the head for a few more epochs and record accuracy and macro-F1 before fine-tuning. For small validation classes, inspect their individual F1 scores because overall accuracy can hide errors. Try renaming a class directory in a copy of the validation set and confirm the class-mapping check catches the mismatch. [Classifier evaluation](../evaluation-metrics/).
