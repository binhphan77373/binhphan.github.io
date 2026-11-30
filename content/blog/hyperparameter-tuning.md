# Tuning Hyperparameters Within a Fixed Budget

Backpropagation helps update the weights during training. Hyperparameters such as learning rate, weight decay, batch size, and channel count are set outside those updates. Start a search by stating which metric to optimize, how much time you can spend, and how the data is split.

## Prioritize parameters that can affect results

For a small CNN, sample learning rate on a logarithmic scale. The range from `1e-4` to `1e-3` can be as important to inspect as `1e-3` to `1e-2`. Random search is a good baseline when only a few dimensions matter strongly. Grid search can help when comparing one or two parameters at fixed points. [Random Search for Hyper-Parameter Optimization](https://jmlr.org/papers/v13/bergstra12a.html).

```python
import random

rng = random.Random(42)
for trial in range(8):
    config = {
        "lr": 10 ** rng.uniform(-4, -2),
        "weight_decay": 10 ** rng.uniform(-6, -3),
    }
    print(trial, config)
```

This produces eight configurations to try. In the [Fashion-MNIST CNN](../build-train-model/), pass both values into the optimizer and initialize a fresh model for each trial. Use the same training and validation split, epoch count, and metric definition. Save each trial's settings, seed, time, validation loss, and checkpoint separately. [MLflow tracking documentation](https://mlflow.org/docs/latest/ml/tracking/).

## Budget the search and make fair comparisons

Log-uniform sampling draws an exponent $u$ uniformly, then converts it to learning rate $\eta$. Across the range from $10^{-4}$ to $10^{-2}$, the interval from $10^{-4}$ to $10^{-3}$ is as likely as the interval from $10^{-3}$ to $10^{-2}$. Sampling learning rates uniformly on the linear scale would spend most trials at the high end.

$$
u \sim \mathrm{Uniform}(-4,-2), \qquad \eta = 10^{u}
$$

With a budget of 30 epoch runs, give eight configurations three epochs each, spending 24. Continue the three with the best validation loss for two more epochs each. Compare those finalists at epoch five. This schedule can discard slow-starting configurations, so consider fewer, longer trials if loss curves usually separate late.

### Relate the trial budget to search coverage

Suppose configurations that meet your validation target occupy a fraction $q$ of the probability mass under your sampling distribution. For $n$ independent draws, the probability of sampling at least one such configuration is

$$
\Pr(\text{at least one hit})=1-(1-q)^n
$$

If $q=0.10$, eight draws give about a 57% chance and sixteen give about an 81% chance. The value of $q$ is hypothetical because the useful range is unknown at the start. These probabilities describe sampling a configuration at the intended training budget. A short screening run can still eliminate one that improves late. Track which finalists improve after promotion to judge whether your screening budget was long enough. [Bergstra and Bengio on random search](https://jmlr.org/papers/v13/bergstra12a.html).

### Resume a promoted trial from the correct epoch

Suppose a trial's best validation loss was 0.42 at epoch 2 and its loss was 0.43 at epoch 3. Keep epoch 2 as the best checkpoint so far and save a separate training checkpoint at epoch 3. The promoted trial resumes the epoch 3 model, optimizer, and scheduler, if used, and starts at epoch 4. Loading epoch 2 would give the trial only four effective epochs by the end of its extra two-epoch allocation. For an exact replay, save the random state and any explicit data loader generator state as well. [Saving general checkpoints in PyTorch](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html).

## Record what you need to repeat a trial

Save optimizer settings, seed, data split, epoch count, per-epoch metrics, and data or code versions. When changing batch size as well as learning rate, record optimizer steps. An epoch at batch size 64 makes almost twice as many updates as one at batch size 128 on the same images. Decide whether to compare at equal passes through the data or equal update counts. To compare runtime, also record the environment and device load.

## Select the final configuration on validation

Keep a few strong trials, repeat them with several seeds, and inspect how much performance varies. Use test data for the final evaluation after choosing a configuration. Repeatedly selecting settings against one validation set can make its score optimistic. Use an independent test set when you need a more reliable estimate.

## Check whether the winner is stable

Two configurations may differ by less than the variation across seeds. This hypothetical table uses three runs on the same validation split. A scores highest on one seed, while B has the higher mean and smaller spread.

| Configuration | Seed 1 | Seed 2 | Seed 3 | Mean |
| --- | --- | --- | --- | --- |
| A | 0.876 | 0.859 | 0.866 | 0.867 |
| B | 0.873 | 0.871 | 0.870 | 0.871 |

Read these scores alongside compute costs. If B takes twice as long, the choice depends on the project goal. With a small dataset, keep related samples in the same split for every trial. Changing the split per trial changes both the evaluation problem and training conditions, making results harder to compare.

## Design a repeatable tuning run

1. Choose a baseline and record macro-F1, validation loss, and time per epoch.
2. Use the learning rate and weight decay values from the example. Save each checkpoint separately and hold the initialization seed constant for the first comparison.
3. Rerun a few promising candidates with predefined seeds. Compare the mean, spread, and cost.
4. Select one configuration and report its test performance as described in the [evaluation tutorial](../evaluation-metrics/).

### Check the result

Another person should have enough information about the configuration, seed, dataset, and schedule to reproduce the table. For trials stopped early, record the stopping epoch and reason. Use the same epoch budget or stopping rule when making direct comparisons. [MLflow experiment tracking](https://mlflow.org/docs/latest/ml/tracking/).
