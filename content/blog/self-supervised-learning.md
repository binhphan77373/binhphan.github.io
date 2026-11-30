# Learning Image Representations Without Manual Labels

Self-supervised learning derives training targets from the inputs. A vision encoder can learn by matching two views of the same image or by reconstructing parts that were hidden. After pretraining, attach a classifier or detector and evaluate the representation on a labeled task.

## Define what two views should share

In SimCLR, apply two random augmentations to an image, encode both, and map the features through a projection head. The projected vectors are used in the contrastive loss. For each anchor view, the other view of the same image is positive and the remaining views in the batch are negatives. The encoder features are available for downstream evaluation after pretraining. [SimCLR](https://proceedings.mlr.press/v119/chen20j.html).

Augmentations determine which changes the model learns to tolerate. Color jitter can help when lighting changes, but color may carry the label in an inspection task. Two aggressive crops can also show different objects from the same image. In that case the positive pair teaches an invariance that conflicts with the downstream task.

## Read the contrastive loss one row at a time

For anchor $i$, let $s_{ik}$ be its cosine similarity to candidate $k$, and let $j$ be the positive view. The anchor itself is excluded from the denominator.

$$
\ell_{i,j}=-\log\frac{\exp(s_{ij}/\tau)}{\sum_{k\ne i}\exp(s_{ik}/\tau)}
$$

Temperature $\tau$ changes how much the loss emphasizes close competitors. The code computes one row with a positive similarity of 0.8 and two other similarities of 0.1 and −0.1. Shifting by the largest logit keeps the exponentials bounded.

```python
from math import exp, log

similarities = [0.8, 0.1, -0.1]
for temperature in (0.2, 1.0):
    logits = [value / temperature for value in similarities]
    maximum = max(logits)
    loss = maximum - logits[0] + log(sum(exp(z - maximum) for z in logits))
    print(f"temperature={temperature:.1f} loss={loss:.3f}")
```

The losses are about 0.040 and 0.644. Try raising the second similarity to 0.79. The two candidates now compete even at the lower temperature. Repeated images or near-duplicate products can create this situation when the batch labels them as negatives.

## Compare contrastive learning with masked reconstruction

A masked autoencoder hides image patches and teaches the model to reconstruct them from the visible patches. In MAE, the encoder processes visible patches, while a lightweight decoder receives the encoded features and mask tokens for reconstruction. Reconstruction uses a target from the image itself and needs no explicit negative pairs. [Masked Autoencoders Are Scalable Vision Learners](https://arxiv.org/abs/2111.06377).

| Method or check | Signal to inspect | Failure to investigate |
| --- | --- | --- |
| Contrastive | Similarities for positive pairs and hard competitors | Views disagree on the object or duplicates are treated as negatives |
| Masked reconstruction | Error on held-out patches | Low reconstruction loss with weak features for the labeled task |
| Downstream linear probe | Validation score with the encoder frozen | A feature useful for reconstruction may separate classes poorly |

## Test whether the representation transfers

Freeze the encoder and train a linear head on a fixed labeled subset. Compare it with a simple baseline under the same split and label budget. Next, fine-tune the encoder and report the extra accuracy and training cost. Split by object, patient, or source video when near-duplicate samples would make the probe overly optimistic. If the evaluation assumes unseen test images, keep them out of pretraining as well. [Transfer learning](../transfer-learning/). [Data splitting](../data-preparation/).
