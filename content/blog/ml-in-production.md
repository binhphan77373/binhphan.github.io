# Monitoring Machine Learning Models in Production

A CNN that performs well on laboratory images can fail after a store changes cameras. To distinguish model problems from data or pipeline failures, monitor system health and prediction quality after every release.

## Attach version information to each prediction

Record the model and preprocessing versions along with timestamps, device groups, latency, and processing status. Track error rates, throughput, and p95 to catch operational problems. Monitor image size, invalid-image rates, and predicted class distributions for changes in inputs or outputs. A distribution change signals something to investigate. To see whether prediction quality dropped, label a fresh sample and compute macro-F1 by camera or capture conditions. [Google's Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml).

## Release a new model in stages

In a **shadow deployment**, the candidate processes copies of requests while the current model still serves users. After checking compatibility and resource use, try a **canary** that serves a small fraction of traffic. Set promotion and rollback criteria in advance, such as error rate and p95 limits. Keep the old model and preprocessing configuration available for a coordinated rollback.

## Distinguish changes in data from changes in the pipeline

**Data drift** occurs when the input distribution changes, for example when a new camera produces darker images. **Training-serving skew** can appear on the same image if training and serving produce different tensors. Start by running one image through both pipelines. Compare dtype, shape, min and max values, and a few pixels. If the tensors match, inspect new inputs by camera group, brightness, and configuration version. [Guidance on training-serving skew](https://developers.google.com/machine-learning/guides/rules-of-ml#training-serving_skew).

A shift in predicted class distribution can reflect changing product demand or a model failure. Check a fresh labeled sample to distinguish those cases. If labels arrive late, display when quality scores were last updated and how many samples were labeled. Report group support so readers can tell whether a score represents 20 images or 2,000.

### Estimate quality when review oversamples one group

Suppose 90% of requests come from newer cameras and 10% from older cameras. You label 100 randomly chosen images in each group. Review finds two errors in the first group and ten in the second. The reviewed sample has 6% errors because the groups are equally represented. Reweight each group's error rate by its share of production traffic to estimate the production error rate.

$$
\widehat{\mathrm{Error}}
=0.90(0.02)+0.10(0.10)=0.028
$$

This 2.8% estimate assumes random review within each group and traffic shares from the same time window. Report the 10% error rate for older cameras alongside the aggregate so the cohort issue stays visible. If reviewers choose mostly uncertain images within a group, add a random audit sample to estimate quality for that group. For macro-F1 on the production mixture, weight samples in the confusion matrix and compute F1 from its weighted counts. F1 is nonlinear, so an average of group F1 scores can answer a different question. [Scikit-learn's weighted confusion matrix](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html). [Class prevalence and precision](../evaluation-metrics/).

## Read a rollout example by camera group

Suppose a rollout requires p95 at or below 60 ms for each camera group. The candidate reports 48 ms overall. For older cameras in the same 30-minute window, the current version had a p95 of 42 ms over 3,100 requests and the candidate had a p95 of 71 ms over 500 requests. The candidate exceeds the group limit even though its overall latency passes. These counts and times are illustrative. [Google SRE guidance on comparing canary and control traffic](https://sre.google/workbook/canarying-releases/).

Pause the rollout and inspect requests around the 95th percentile within that group. If the decode stage accounts for most of the extra time on those requests, compare input sizes and decoder versions. If inference slowed, check runtime and thread settings for the two versions. Record detection time, the affected camera group, the model and preprocessing versions, and p95 after rollback. Before expanding a future canary, set a minimum request count for each group and wait until its measurements meet that minimum.

## Rehearse a camera-change incident

Run original photos and darkened copies through the same model. Compare macro-F1 by group, inspect misclassifications, and read the before-and-after logs. If errors started after a resize change, test whether training and serving create the same tensor for an identical image. If they match but quality still falls on the new camera, collect and label representative samples. Use them to evaluate a fix before releasing it.

## Define signals, thresholds, and responses

Suppose an image classifier receives inputs from several cameras and labels arrive a day later. The table illustrates a monitoring plan. Set thresholds from production data, minimum sample counts, and product requirements.

| Signal | What to record | What to do when it crosses the threshold |
| --- | --- | --- |
| Processing error rate | Error code, pipeline version, and camera group | Inspect examples to isolate read, decode, and inference failures |
| P95 latency | End-to-end and per-stage latency | Examine slow requests by release and camera |
| Share of dark images | Pixel statistics, camera group, and time window | Select a sample, check lighting, and collect labels |
| Macro-F1 after labels arrive | Model version, labels, predictions, and per-class support | Inspect the confusion matrix and verify with the same evaluation procedure |

Data, preprocessing, and model changes can affect both system behavior and measurement. Version the preprocessing configuration alongside the artifact. When fixing an issue, retain the images and conditions that reproduce it so later releases can rerun the check. [Hidden Technical Debt in Machine Learning Systems](https://proceedings.neurips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html).

## Practice making a canary decision

1. Keep a labeled image sample from two camera groups and run both the current model and the candidate.
2. Create a scenario where the candidate exceeds the p95 limit for one group while aggregate latency still passes. Record when it happened, which inputs were involved, and which version produced it.
3. Pause the rollout, restore the previous version, and check whether latency returns near its baseline.
4. Once labels arrive, compare F1 and support by group. Use the same images before and after to separate traffic changes from model changes.

### Check the result

Your incident record should explain why the old version was kept, when to try again, and which measurement confirms the fix. When samples are scarce, report support with each score and gather more labels before drawing conclusions about prediction quality. Latency and processing failures can be investigated immediately. Quality decisions depend on ground-truth labels.
