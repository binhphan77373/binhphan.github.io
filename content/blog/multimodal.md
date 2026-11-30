# Combining Text, Images, and Video with Multimodal Deep Learning

A text-to-image search system has to connect a query such as “white sneakers” with pixels. In video search, a query like “someone opening a door” can also depend on what happens across frames. Start by choosing the right unit of data and defining what counts as a matching pair.

## Combine embeddings or let tokens interact

A **dual encoder** processes images and text separately and maps both to one embedding space. You can precompute image embeddings and rank them by similarity to the query. CLIP learns to make matching image–text pairs closer than other pairs in a batch. For questions that require aligning specific image regions with words, **cross-attention** allows more detailed interactions at the cost of computing them for each pair. [The CLIP paper](https://arxiv.org/abs/2103.00020). [Attention in the Transformer paper](https://arxiv.org/abs/1706.03762).

## Understand image–text similarity

Cosine similarity measures the alignment between two nonzero vectors. For an image vector $v$ and a query vector $u$, normalizing both to unit length turns cosine similarity into a dot product. This lets you score many queries and images with one matrix multiplication.

$$
s(u,v)=\frac{u^\top v}{\lVert u\rVert_2\,\lVert v\rVert_2}
$$

A cosine score of 0.8 means two embeddings point in relatively similar directions. Calibrate it if you want to interpret it as the probability of a match. In the three-image example, a query near the horizontal axis ranks the first image ahead of the one at 45 degrees. In a real application, test both the image encoder and the query language. Try the same queries in Vietnamese and English to see whether the encoder understands Vietnamese descriptions beyond a few keywords.

## Build batches with clearly defined matching pairs

For a batch of $B$ image–caption pairs, a dual encoder produces a $B\times B$ score matrix. If each image has exactly one correct caption in the batch, the diagonal contains matching pairs. Cross-entropy over rows and columns rewards retrieving the right text for an image and the right image for text. If several captions describe the same image, treating every off-diagonal pair as negative introduces noise. Check duplicates and define valid pairs before batching. [CLIP's symmetric training objective](https://arxiv.org/abs/2103.00020).

### Give credit to several valid captions

For one image $i$, let $P_i$ be the set of caption indices that count as matches and let $s_{ij}$ be the logit for caption $j$. One objective rewards total softmax probability assigned to the positive set.

$$
\ell_i=-\log
\frac{\sum_{j\in P_i}\exp(s_{ij})}
{\sum_j\exp(s_{ij})}
$$

With scores $[3,2,0]$ and the first two captions valid, the loss is about 0.036. Using only the first caption as positive gives about 0.349 because the second caption then competes with it. Compute the numerator and denominator in log space as two log-sum-exp terms. Each scored row needs at least one positive. This objective rewards mass on the set, so it can give a low loss even when one valid caption dominates. Check retrieval recall when returning several distinct matches matters. [A positive-set objective in MIL-NCE](https://arxiv.org/abs/1912.06430).

## Rank candidates by cosine similarity

This example uses synthetic embeddings to illustrate the interface. Replace them with outputs from two encoders aligned to the same space. Their feature dimensions must agree.

```python
import torch
from torch.nn.functional import normalize

images = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
queries = torch.tensor([[0.8, 0.2], [0.1, 0.9]])
similarities = normalize(queries, dim=1) @ normalize(images, dim=1).T
print(similarities.argsort(dim=1, descending=True))
```

## Extend the baseline to video

Sample frames over time, encode each frame, and average the embeddings as a baseline for static scenes. For actions that depend on order, preserve timestamps or positions and use a sequence model. When padding short clips, mask the padded frames during aggregation. Split by source video to keep nearby clips from leaking across training and test.

To evaluate video retrieval, select queries with known relevant videos and calculate the fraction with at least one match in the top five. Track object queries and action queries separately to see how frame sampling affects each group.

### Pool frame embeddings with a padding mask

In a batch of clips, use a Boolean mask alongside the frame embeddings. The mask has one entry per frame. Divide each clip's feature sum by its number of valid frames, then normalize the resulting clip embedding before ranking by cosine similarity.

```python
import torch

frames = torch.tensor([
    [[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]],
    [[0.0, 2.0], [100.0, 100.0], [100.0, 100.0]],
])
valid = torch.tensor([[True, True, False], [True, False, False]])
counts = valid.sum(dim=1, keepdim=True)
if (counts == 0).any():
    raise ValueError("Every clip needs at least one valid frame")

pooled = frames.masked_fill(~valid.unsqueeze(-1), 0).sum(dim=1) / counts
torch.testing.assert_close(pooled, torch.tensor([[2.0, 3.0], [0.0, 2.0]]))
```

The first clip averages two frames and the second keeps its only valid frame. The large padding values make an unmasked average easy to detect. Try reversing the two valid frames in the first clip. Its average stays the same, which explains why this baseline loses frame order.

## Choose a metric based on the number of relevant results

For a query with several relevant images or clips, distinguish **Hit@K** from **Recall@K**. Hit@K checks whether at least one relevant item appears in the top K. Recall@K divides the number of retrieved relevant items by the total labeled relevant items for that query. If a query has four relevant clips and retrieves two in the top five, Hit@5 is 1 and Recall@5 is 0.5. Average across queries and document how you handle those with no labeled relevant items.

$$
\mathrm{Recall@K}
  = \frac{\lvert R \cap \mathrm{TopK}\rvert}{\lvert R\rvert}
$$

Here $R$ is the set of relevant items for one query. When every query has exactly one relevant item, hit rate and recall agree at each K. In video evaluation, multiple cuts from the same source can crowd the top results with near-duplicates. Choose whether to score clips or source videos, then use that unit consistently.

## Score a small ranked list

Reuse `similarities` from the previous example. Add relevance labels for each query and read them at the indices of the two highest-scoring images.

```python
relevant = torch.tensor([
    [True, False, True],
    [False, True, False],
])
top_two = similarities.topk(k=2, dim=1).indices
matches = relevant.gather(dim=1, index=top_two)

print("Hit@2:", matches.any(dim=1).float().mean().item())
print("Recall@2:", (matches.sum(dim=1) / relevant.sum(dim=1)).mean().item())
```

### Check the result

With the example embeddings and labels, both metrics equal 1. Change the first query so all three images are relevant. Hit@2 stays at 1 while average recall falls to about 0.833 because two of the first query's three relevant images are retrieved. With real embeddings, keep error reports by query type and language. Action queries may need temporal information that frame averaging loses.
