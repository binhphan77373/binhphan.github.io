# Generative Models for Images with GANs and VAEs

A classifier estimates a label from an input image. A generative model learns to produce samples that resemble the training distribution. GANs learn through a discriminator that scores real and generated examples. Variational autoencoders learn an encoder, a latent distribution, and a decoder.

## Follow one GAN update

Draw random vectors $z$ from a chosen prior and pass them to the generator $G$. The discriminator $D$ sees both real images and $G(z)$. During its update, keep the generator fixed. During a generator update, use the discriminator's output on generated images to send a gradient through the generator.

The non-saturating generator objective minimizes $-\log D(G(z))$, encouraging the discriminator to assign a high real-image probability to generated samples. When working with logits, use a numerically stable binary cross-entropy implementation. Keep gradient flow through the discriminator's operations during the generator update so that $G$ receives a signal. [Generative Adversarial Networks](https://arxiv.org/abs/1406.2661).

## Learn a latent distribution with a VAE

A VAE encoder outputs a mean $\mu$ and a log-variance $v$ for each latent coordinate. Sample independent standard-normal noise $\epsilon$ and form $z=\mu+\exp(v/2)\epsilon$. This reparameterization lets gradients reach the encoder through the sampled value. The decoder models the image distribution given $z$. [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114).

For a standard normal prior and a diagonal Gaussian approximate posterior, the training loss to minimize can be written as

$$
\mathcal{L}
=-\mathbb{E}_{q(z|x)}[\log p(x|z)]
+\frac{1}{2}\sum_j\left(\mu_j^2+\exp(v_j)-1-v_j\right)
$$

The first term measures how well the decoder accounts for the input. The second is the KL divergence to the prior. For one coordinate with $\mu=0.5$ and $v=0$, the KL contribution is 0.125 nats. With $\mu=0$ and $v=0$, it is zero. When logging the two terms, state whether the image loss is summed or averaged over pixels. That choice changes the relative scale.

### Check a diagonal Gaussian KL by hand and in Python

The first latent coordinate below has unit variance and a shifted mean. The second already matches the prior. `expm1(v)` computes $\exp(v)-1$ accurately when $v$ is close to zero.

```python
from math import expm1, isclose

mean = [0.5, 0.0]
log_variance = [0.0, 0.0]
kl = 0.5 * sum(
    mu ** 2 + expm1(v) - v
    for mu, v in zip(mean, log_variance)
)
assert isclose(kl, 0.125)
print(f"KL to the prior: {kl:.3f} nats")
```

Set both means to zero and the KL becomes zero. Increase a log-variance from zero and it becomes positive even with a zero mean. In a VAE batch, sum this formula over latent coordinates for each example before averaging per-example losses.

## Keep reconstruction and sampling separate

For reconstruction, infer $q(z|x)$ from a held-out image and decode a sampled latent vector or its mean. For unconditional generation, draw $z$ from the prior and decode it without an input image. Test both behaviors. A model can reconstruct accurately and still produce poor prior samples if the encoded latent distribution differs substantially from the prior.

For a first experiment, use the grayscale images from the [Fashion-MNIST data article](../data-preparation/). Build grids from the same random latent vectors at each checkpoint. Inspect sleeves, shoes, and other class shapes. If GAN outputs repeatedly show only a few shapes, inspect sample diversity alongside visual quality. If VAE outputs all look alike, log the KL term per coordinate and check whether the decoder uses the latent code.

## Compare models on a fixed evaluation setup

Use the same output resolution, train split, number of generated samples, and evaluation procedure. Review both realism and coverage. A cherry-picked grid can hide repeated or unrealistic samples. Include a random grid and show failure cases. If you use a feature-based distribution metric, document its encoder and sample count. A feature space trained for natural images may represent grayscale clothing differently from the distinctions that matter in the experiment.
