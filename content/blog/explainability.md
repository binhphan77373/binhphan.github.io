# Testing Explanations for Deep Learning Predictions

A heat map can help investigate what influenced a model score. Its usefulness depends on the score being explained, the explanation method, and validation against meaningful changes in the input. Start with a question such as whether a classifier relies on the shape of an object or the background around it.

## Specify the output and the reference

To explain an image classifier, choose the logit for one class. Explaining its softmax probability can also capture changes in competing logits. Set the preprocessing and keep it identical for all comparisons. Record the input, target class, model version, and method parameters so another person can reproduce the map.

Integrated Gradients compares an input $x$ to a baseline $x'$ by averaging gradients along the straight path between them. For feature $i$, the attribution is

$$
\operatorname{IG}_i(x)=(x_i-x'_i)
\int_0^1\frac{\partial F(x'+\alpha(x-x'))}{\partial x_i}\,d\alpha
$$

Under the method's assumptions, the sum of attributions equals $F(x)-F(x')$. The baseline matters. A zero tensor may correspond to mean color after normalization, while a black image in pixel space may map to negative normalized values. Compare several baselines with a recorded rationale. [Integrated Gradients](https://arxiv.org/abs/1703.01365).

## Work out a small attribution by hand

Let $F(x)=x_1^2+3x_2$, use baseline $(0,0)$, and explain input $(2,1)$. Along the path, the first gradient is $4\alpha$ and the second is 3. Multiplying the integrated gradients by input differences gives 4 and 3. The attributions sum to 7, which equals the score change from 0 to 7. A numerical approximation should approach that result as the integration grid is refined.

For an image, inspect both signs before choosing a color map. Taking the absolute value can combine supporting and opposing pixels into one bright region. If the attributions sum far from the score difference, check the integration steps and preprocessing before interpreting colors.

## Test whether the map depends on learned weights

Compare a trained model's map to one produced by a model with randomly initialized weights. Keep the input, output index, normalization, and visualization scale fixed. If the maps look very similar, investigate whether the method mostly responds to edges already visible in the input. Run the same check on multiple images because one example can be misleading. [Sanity Checks for Saliency Maps](https://proceedings.neurips.cc/paper/2018/hash/294a8ed24b1ad22ec2e7efea049b8737-Abstract.html).

## Check a hypothesis with paired inputs

If a map highlights a logo in the background, capture or construct paired images where the object stays fixed and the logo varies. Track the target logit, prediction, and change in attribution. Apply the same editing process to a comparable control region so editing artifacts are easier to spot. Blacking out a patch can make inputs unlike anything in training, so compare with plausible background changes as well. Report the cases where the predicted class remains stable and where it flips. [Analyzing classifier errors](../evaluation-metrics/).
