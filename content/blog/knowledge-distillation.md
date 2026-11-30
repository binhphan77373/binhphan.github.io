# Training a Student Model with Knowledge Distillation

A “shirt” label identifies the correct class. A teacher model can also assign a fairly high score to “T-shirt” and a low one to “shoe.” Those relative scores give the student more information about similar classes. In distillation, the teacher usually starts from a trained checkpoint and runs only during student training. [Hinton et al. on knowledge distillation](https://arxiv.org/abs/1503.02531).

## Combine hard labels and soft targets

Divide both models' logits by temperature `T` before softmax. This softens the distributions when $T > 1$. The objective combines cross-entropy on the true labels with KL divergence between teacher and student distributions. The factor $T^2$ compensates for the gradient scale of the soft loss. Both models must use the same class order. [PyTorch knowledge distillation tutorial](https://docs.pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html).

```python
import torch
import torch.nn.functional as F


def distillation_loss(student_logits, teacher_logits, labels, temperature=3.0,
                      soft_weight=0.4):
    with torch.no_grad():
        teacher_probs = F.softmax(teacher_logits / temperature, dim=1)
    student_log_probs = F.log_softmax(student_logits / temperature, dim=1)
    soft_loss = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")
    hard_loss = F.cross_entropy(student_logits, labels)
    return (
        (1 - soft_weight) * hard_loss
        + soft_weight * temperature ** 2 * soft_loss
    )
```

## Write the objective in terms of probabilities

Let $z_t$ and $z_s$ be the teacher and student logits, $T$ the temperature, and $\alpha$ the weight on the soft loss. Multiply the KL term by the squared temperature. Cross-entropy on the true labels still uses unscaled student logits.

$$
p_t = \operatorname{softmax}(z_t/T), \qquad p_s = \operatorname{softmax}(z_s/T)
$$

$$
\mathcal{L} = (1-\alpha)\operatorname{CE}(z_s,y) + \alpha T^2 D_{\mathrm{KL}}(p_t\Vert p_s)
$$

For teacher logits $[4,2,0]$, temperature 1 gives approximately $[0.867,0.117,0.016]$. Temperature 2 gives approximately $[0.67,0.24,0.09]$, making differences among lower-scoring classes more visible to the student. PyTorch's `kl_div` takes student log-probabilities first and teacher probabilities second. With `batchmean`, it sums the terms and divides by the batch size. [PyTorch KL divergence documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.kl_div.html).

If the teacher often misclassifies a rare class, putting more weight on its soft targets can pass that weakness to the student. Evaluate the teacher on the same split and inspect class-level scores. Keep a student trained only on hard labels as a control. If latency is the goal, use the same student architecture in both experiments so any quality difference comes from training.

## Compare students with the same architecture

On Fashion-MNIST, use the CNN from the [training tutorial](../build-train-model/) as the teacher and a narrower CNN as the student. Load the teacher checkpoint, call `teacher.eval()` once, and run `teacher(images)` under `torch.no_grad()` on each batch. Give the optimizer only the student's parameters. Train two students with the same architecture and budget, one with ordinary cross-entropy and one with the distillation objective. Compare macro-F1 and confusion matrices to see which class pairs improve. Deploy the student alone.

## Read the KL contribution from each class

With $C$ classes, the term for class $k$ is weighted by the teacher's probability for that class. If the teacher assigns substantial probability to a class while the student assigns very little, the ratio $p_{t,k}/p_{s,k}$ is large. Individual terms can be negative, but the total KL divergence between valid distributions is nonnegative.

$$
D_{\mathrm{KL}}(p_t\Vert p_s)
  = \sum_{k=1}^{C} p_{t,k}\log\frac{p_{t,k}}{p_{s,k}}
$$

KL divergence is directional. The function uses student log-probabilities and teacher probabilities to measure how well the student approximates the teacher. Use the same temperature for both distributions, align the output class indices, and preprocess images the way the teacher expects. [Using KL divergence in PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.kl_div.html).

### See how temperature changes the student gradient

For one example and a fixed teacher, differentiating the scaled KL term with respect to the student's original logit gives

$$
\frac{\partial}{\partial z_{s,k}}
\left[T^2 D_{\mathrm{KL}}(p_t\Vert p_s)\right]
=T(p_{s,k}-p_{t,k})
$$

The softmax uses $z_s/T$, so its derivative introduces a factor $1/T$. At high temperature, the probability difference also shrinks roughly in proportion to $1/T$ for fixed logits. Multiplying by $T^2$ compensates for both effects. In that limit, the soft-loss gradient approaches the difference between the student and teacher logits after subtracting each model's mean logit, divided by the number of classes. The hard-label term still uses the original student logits. The temperature therefore affects which differences the student learns, even after gradient scaling. [Hinton et al., section 2](https://arxiv.org/pdf/1503.02531).

## Test the loss and set up a control

Append this snippet to the `distillation_loss` example before running a longer experiment. It creates a small batch, checks that the loss is finite, and verifies that gradients flow to the student.

```python
student_logits = torch.tensor([[0.5, -0.2, 0.1]], requires_grad=True)
teacher_logits = torch.tensor([[2.0, 0.5, -1.0]], requires_grad=True)
loss = distillation_loss(student_logits, teacher_logits, torch.tensor([0]))
loss.backward()

assert torch.isfinite(loss)
assert student_logits.grad is not None
assert teacher_logits.grad is None
```

### Check the result

Once the loss passes the test, run three configurations with the same student architecture, data split, and optimizer step count. Set `soft_weight=0` for the control. For the other two runs, fix a positive `soft_weight` and try two temperatures. Compare macro-F1 and mistakes on classes the teacher often confuses. With the same inference architecture, any quality difference reflects a training change.

## Run a short controlled comparison

Save the loss function and the code below together in `distill.py` next to `data.py`, `train.py`, and the trained `fashion-cnn.pt`. This CPU check trains each student for 40 batches and scores it on all 6,000 validation images. Resetting the seed before each run gives both students the same initialization and training batch order in this example.

```python
from itertools import islice

from torch import nn

from data import make_loaders
from train import make_model

teacher = make_model()
teacher.load_state_dict(torch.load("fashion-cnn.pt", map_location="cpu", weights_only=True))
teacher.eval()

for soft_weight in (0.0, 0.4):
    torch.manual_seed(42)
    train_loader, val_loader, _ = make_loaders()
    student = nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(16 * 7 * 7, 10),
    )
    optimizer = torch.optim.Adam(student.parameters(), lr=1e-3)
    for images, labels in islice(train_loader, 40):
        logits = student(images)
        if soft_weight:
            with torch.no_grad():
                teacher_logits = teacher(images)
            loss = distillation_loss(logits, teacher_logits, labels, soft_weight=soft_weight)
        else:
            loss = F.cross_entropy(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    student.eval()
    correct = 0
    with torch.inference_mode():
        for images, labels in val_loader:
            correct += (student(images).argmax(dim=1) == labels).sum().item()
    print(f"soft_weight={soft_weight:.1f} | val_accuracy={correct / len(val_loader.dataset):.3f}")
```

In one CPU run, validation accuracy after 40 batches was 62.2% for the hard-label control and 57.9% with distillation. Both scores come from the same validation images. Use this short run to verify the training paths. Before choosing a model, train for a full budget with several seeds and compare class-level scores using the [evaluation tutorial](../evaluation-metrics/).
