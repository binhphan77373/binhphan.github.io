# Evaluating a Classifier with Accuracy, F1, and Confusion Matrices

Suppose 95 out of 100 images belong to the same class. Predicting only that class yields 95% accuracy. When each class matters, inspect per-class precision, recall, and F1 to see how the classifier treats rare classes.

## Match the metric to the cost of a mistake

Precision asks how many predictions of class A actually belong to class A. Recall asks how many of the actual class A samples the model found. F1 is the harmonic mean of precision and recall. **Macro-F1** computes one F1 score per class and takes their unweighted mean. Check support, the actual sample count for each class, when interpreting these scores. [Scikit-learn F1 documentation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html).

## Calculate metrics from a row and column

Consider one class. Let $TP$ count the correctly predicted samples, $FP$ count other samples predicted as that class, and $FN$ count its missed samples. In the confusion matrix, $TP$ is on the diagonal, $FP$ comes from the remainder of the predicted column, and $FN$ comes from the remainder of the true-label row.

$$
\mathrm{Precision} = \frac{TP}{TP+FP}, \qquad \mathrm{Recall} = \frac{TP}{TP+FN}
$$

$$
F_1 = \frac{2TP}{2TP+FP+FN}, \qquad F_{1,\mathrm{macro}} = \frac{1}{C}\sum_{k=1}^{C} F_{1,k}
$$

Suppose a class contains 100 images. The model finds 80 and incorrectly assigns 20 images from other classes to it. Both precision and recall are 0.80. If another 20 images are wrongly assigned while the 80 correct predictions stay the same, recall holds steady and precision drops to about 0.67. Macro-F1 averages individual class scores. If a class is absent from the evaluation set or a model never predicts it, document how you handle zero denominators. The example uses `zero_division=0`. [Scikit-learn F1 options and conventions](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html).

Choose metrics that reflect how the model will be used. In automated image review, higher precision reduces false flags. In a defect-screening system, recall for defects can matter more because missed defects proceed to the next stage. If you need a decision threshold, use the validation precision–recall curve to select it before running the test evaluation. [Precision–recall curve documentation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_curve.html).

### Account for prevalence when interpreting precision

Suppose a binary defect detector has true-positive rate $\mathrm{TPR}$ and false-positive rate $\mathrm{FPR}$ at a fixed threshold. If $\pi$ is the fraction of actual defects, the probability that a flag is correct is

$$
\mathrm{Precision}=\frac{\pi\,\mathrm{TPR}}
{\pi\,\mathrm{TPR}+(1-\pi)\,\mathrm{FPR}}
$$

With $\mathrm{TPR}=0.90$ and $\mathrm{FPR}=0.05$, precision is 66.7% when defects make up 10% of inputs. At 1% prevalence, it drops to about 15.4% if both rates stay the same. Per 10,000 items at the lower prevalence, that means 90 correct flags and 495 false flags. Use this calculation to interpret a benchmark whose class mix differs from deployment. Re-estimate both rates if the kinds of images also change. [Measuring class-level changes in production](../ml-in-production/).

## Evaluate the CNN on the test set

Install `scikit-learn` with pip. Save the following as `evaluate.py` beside `data.py`, `train.py`, and `fashion-cnn.pt` from the [training tutorial](../build-train-model/).

```python
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from data import make_loaders
from train import make_model

_, _, test_loader = make_loaders()
model = make_model()
model.load_state_dict(torch.load("fashion-cnn.pt", map_location="cpu", weights_only=True))
model.eval()

truth, predictions = [], []
with torch.inference_mode():
    for images, labels in test_loader:
        truth.extend(labels.tolist())
        predictions.extend(model(images).argmax(dim=1).tolist())

class_names = test_loader.dataset.classes
classes = list(range(len(class_names)))
print("Accuracy:", accuracy_score(truth, predictions))
print("Macro-F1:", f1_score(
    truth, predictions, labels=classes, average="macro", zero_division=0
))
matrix = confusion_matrix(truth, predictions, labels=classes)
assert matrix.sum() == len(test_loader.dataset)
print(matrix)
print(classification_report(
    truth, predictions, labels=classes, target_names=class_names,
    digits=3, zero_division=0,
))
```

Run `python evaluate.py` to see accuracy, macro-F1, the count matrix, and a named report with support for each class. The numeric label indices and names come from the same dataset order, so the report labels each matrix row consistently. [Scikit-learn classification report](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html).

## Go from the matrix to individual errors

Rows correspond to true labels and columns to predictions. The diagonal counts correct predictions. Find a large off-diagonal entry and inspect a few corresponding images. Look for similar shapes, ambiguous labels, or unusual capture conditions. Read class names from `test_loader.dataset.classes`. Use validation to choose a model or threshold, then report the result on a separate test set. [Confusion matrix documentation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html).

In an example CPU run with three training epochs, accuracy reached 86.84% and macro-F1 was 0.866. The matrix shows 221 `Shirt` images predicted as `T-shirt/top`. Examine some of those images to see which features might help distinguish the two classes.

## Analyze confusion by class

In that run, 551 of the 1,000 `Shirt` images were correctly predicted. The `Shirt` column contains 759 predictions, including 208 images from other classes. Recall for `Shirt` is $551/1000=0.551$, precision is approximately $551/759=0.726$, and F1 is about 0.626. This is lower than the overall macro-F1 of 0.866. Per-class scores tell you where to investigate first.

The matrix records 221 errors from `Shirt` to `T-shirt/top`, compared with 48 in the other direction. Inspect both directions to see whether errors are symmetric or lean toward predicting T-shirts. For imbalanced data, a row-normalized matrix converts counts into proportions within each true class. [Normalizing a confusion matrix](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html).

## Investigate a pair of classes

Run the same prediction loop with the unshuffled validation loader during development. With `_, val_loader, _ = make_loaders()`, a prediction's position in the list corresponds to its position in `val_loader.dataset`.

1. Select a large off-diagonal entry in the validation matrix and collect the positions with that pair of true and predicted labels.
2. Compare those images with a similar number of correct predictions from the two classes. Form a hypothesis, such as missing collar detail or a background that obscures the outline.
3. Check whether the feature also appears in correctly predicted validation images before changing augmentations, the model, or the dataset. Report how many samples you inspected and include cases that run against your hypothesis.

### Check your interpretation

Tie each observation to a class pair, sample count, and follow-up check. For example, if obscured collars appear in 12 of 20 validation errors, record the same count for 20 correct predictions from that class before changing the preprocessing. Reserve the test set for a final comparison once the changes are settled.
