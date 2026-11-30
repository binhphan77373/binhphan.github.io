# Auditing Bias in Deep Learning Systems

A model can score well on average while making costly errors in one setting. An audit starts with the decision the model supports, the people affected, and the kinds of error they experience. For a visual review system, a false positive can send someone to manual review, while a false negative can miss a case that needed attention. [NIST AI Risk Management Framework](https://www.nist.gov/itl/ai-risk-management-framework).

## Trace how the dataset represents the task

Record how examples were selected, how each label was defined, and what cases were excluded. A proxy label can encode a difference in access to a service. Images from one camera type may dominate a dataset. A hidden correlation between location and class can disappear when the model moves to another place.

Check the train, validation, and test sets separately. Look at class counts, capture conditions, and group sizes. Use group attributes only when they have a defined role in the audit and an appropriate collection policy. Inspect mistakes at intersections where you have enough data, such as a specific lighting condition and camera type.

## Choose a metric that reflects the harm

If a flag causes additional review, compare the false-positive rate among actual negatives. If missing a case is the main cost, compare recall among actual positives. At the same model threshold, suppose group A has 8 false flags among 400 negatives and group B has 20 among 200. Their false-positive rates are 2% and 10%.

$$
\mathrm{FPR}=\frac{\mathrm{FP}}{\mathrm{FP}+\mathrm{TN}}
$$

The gap is eight percentage points. Report the rates, denominators, and how the groups were sampled. A group with only twenty negatives gives a much less stable estimate. Multiple observations of the same person or object may be dependent. When estimating uncertainty with resampling, sample independent groups at the level used to split the data.

## Check whether a mitigation changes other outcomes

Review the examples that drive the gap. Check class labels, image quality, and operating conditions. Collect representative examples, measure effects on the full population, and re-evaluate on a held-out set. A threshold adjustment can reduce one error rate and increase another. Select settings on validation using a stated decision cost and inspect its impact by group on the test set. [Thresholds and evaluation metrics](../evaluation-metrics/).

Precision also depends on prevalence. A lower precision score in one group can arise even when true-positive and false-positive rates match. Compare multiple metrics and state which definition of fairness the evaluation addresses. Include a process for reviewing flagged cases and investigating failure reports.

## Record the decision in a model card

Document intended use, out-of-scope uses, evaluation thresholds, data sources, and known limits. Include group-level measurements with sample counts and examples of uncertainty. Record whether users can request review or correct a bad output. Repeat the audit when input sources, thresholds, or the population change. [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993). [Monitoring ML in production](../ml-in-production/).
