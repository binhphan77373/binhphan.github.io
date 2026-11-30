# Comparing Few-Shot and Zero-Shot Image Classification

Few-shot evaluation gives a model a small labeled support set for each new class. Zero-shot evaluation predicts among new classes using other information, such as text describing the labels. Both require a careful split between what the model can use to adapt and what the evaluator holds back for scoring.

## Define an episode with support and query sets

In a 5-way 2-shot episode, choose five classes and two labeled support examples per class. **Way** counts the classes and **shot** counts labeled examples per class. Use different images from the same classes as queries. A prototypical classifier averages support embeddings for each class and assigns each query to the closest class mean. [Prototypical Networks](https://arxiv.org/abs/1703.05175).

Let $S_c$ be the support set for class $c$ and $f$ be the encoder. The prototype is

$$
p_c=\frac{1}{|S_c|}\sum_{x\in S_c}f(x)
$$

## Classify a query with two shots per class

This toy example uses squared Euclidean distance on two-dimensional embeddings. Run it with standard Python.

```python
from statistics import mean

supports = {
    "A": [(1.0, 0.0), (3.0, 0.0)],
    "B": [(0.0, 2.0), (0.0, 4.0)],
}
prototypes = {
    label: tuple(mean(axis) for axis in zip(*points))
    for label, points in supports.items()
}
query = (1.0, 1.0)
distances = {
    label: sum((a - b) ** 2 for a, b in zip(query, prototype))
    for label, prototype in prototypes.items()
}
assert distances == {"A": 2.0, "B": 5.0}
print(min(distances, key=distances.get))
```

The prediction is A. Change one of its support points and observe how the class mean moves. Repeat full episodes with different support examples so the reported result reflects the sensitivity to which examples were selected.

## Use text to define a zero-shot classifier

With an image–text encoder such as CLIP, encode a description of each class. Rank the descriptions by their similarity to the image embedding. A phrase such as “a close-up photo of a screw head” can be more specific than the single word “screw.” Compare prompt choices on validation data and keep the final test queries separate. The scores rank a set of prompts and may need calibration if used to accept or reject a prediction. [CLIP zero-shot transfer](https://arxiv.org/abs/2103.00020). [Cosine similarity](../multimodal/).

## Make the comparison fair

Use the same query examples and encoder where possible. Record class names, prompts, support selection, distance, and random seeds. Keep all views of the same object together if the use case requires recognition of unseen objects. If you claim transfer to unseen classes, hold those classes out of task-specific training or adaptation and document pretraining overlap where known. Report both mean accuracy across episodes and the range or spread, especially if labels are scarce. [Preparing independent splits](../data-preparation/).
