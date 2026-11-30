# Training Across Devices with Federated Learning

Federated learning trains a shared model using data stored with separate clients. In a round of cross-device training, a server sends the current model to selected clients. Each client performs local optimization and returns an update. The server combines updates and starts a new round. [Communication-Efficient Learning of Deep Networks from Decentralized Data](https://proceedings.mlr.press/v54/mcmahan17a.html).

## Follow one round of federated averaging

Let $w_t$ be the shared model at round $t$. A participating client $k$ starts from $w_t$ and computes an update $\Delta_k$ using $n_k$ training examples. If the server weights updates by example count, the next model is

$$
w_{t+1}=w_t+\sum_{k\in S_t}
\frac{n_k}{\sum_{j\in S_t}n_j}\Delta_k
$$

Here $S_t$ contains the clients whose updates were accepted for this round. A scalar example makes the weighting visible. One client reports an update of 0.2 from 100 examples and another reports −0.1 from 300 examples. Their weighted update is −0.025.

```python
import math

updates = [(100, 0.2), (300, -0.1)]
example_count = sum(count for count, _ in updates)
delta = sum(count * value for count, value in updates) / example_count
assert math.isclose(delta, -0.025)
print(f"Round update {delta:.3f}")
```

Try averaging the two updates equally. That gives 0.05 because it treats the clients as equally important. The aggregation weights depend on whether your objective represents the average example, client, or another defined population.

## Evaluate where clients differ

One phone might collect mostly indoor images and another mostly outdoor images. When clients train on different distributions, local updates can push their models in different directions. More local training saves some communication rounds but can increase those differences. Use validation to compare rounds, work per client, and bytes transferred under several participation patterns.

Hold out entire clients when the goal is generalization to new devices or organizations. Report the example-weighted score and the distribution of per-client scores. A few large clients can dominate the aggregate. Include client coverage and track which kinds of devices regularly miss the participation window. [Evaluation metrics](../evaluation-metrics/).

## Decide what information the server may see

Keeping raw records on each client reduces data transfer. Individual model updates can still contain information about local records. In secure aggregation, the server learns an aggregate under the protocol's assumptions while individual updates remain hidden from it. Document who participates, what is logged, and which trust and dropout assumptions apply. Treat secure aggregation and the privacy of the released model as distinct parts of the design. [Practical Secure Aggregation](https://research.google/pubs/practical-secure-aggregation-for-privacy-preserving-machine-learning/).

## Make rounds comparable and recoverable

Attach a round and model version to each update, and count each selected client once. For synchronous averaging, accept updates computed from the intended starting model. Set a completion rule before the round, and record how often it expires or is skipped. In an offline simulation, group a dataset by camera and compare how the validation scores change when one group starts appearing less often.
