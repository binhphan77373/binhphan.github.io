# Five Milestones in the History of Deep Learning

Deep learning advanced as architectures, data, and computing capacity improved together. These milestones show how ideas that worked for handwritten digits developed into large-scale image recognition and image–text models.

## From digit recognition to ImageNet

- **1998 — LeNet-5.** LeCun and colleagues demonstrated that convolutional networks could learn features directly from digit images for document recognition. Local connections and shared weights let a filter recognize a stroke in multiple positions. [The LeNet paper](https://leon.bottou.org/papers/lecun-98h).
- **2012 — AlexNet.** The ImageNet paper combined a large CNN with GPU training and several regularization techniques. Its results showed what larger datasets and greater computing capacity made possible together. [The AlexNet paper at NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html).
- **2015 — ResNet.** A shortcut connection lets a block learn a residual, often written as $y = F(x) + x$ when the two terms have matching shapes. The design made deeper networks easier to optimize in the reported experiments. [The ResNet paper](https://arxiv.org/abs/1512.03385).

## From text sequences to multimodal models

- **2017 — Transformer.** The architecture uses attention to model relationships between tokens and can process sequence positions in parallel during training. [The Transformer paper](https://arxiv.org/abs/1706.03762).
- **2021 — CLIP.** Training on image–text pairs maps the two modalities into a shared representation space. Written class names can then serve as inputs to zero-shot classification. [The CLIP paper](https://arxiv.org/abs/2103.00020).

### How Transformers changed the computation schedule

In the original Transformer decoder, training starts with a start token followed by the known previous target tokens. Feeding those targets is called **teacher forcing**. A causal mask prevents each position from reading future targets, so the model can compute losses for all positions in one forward pass. In autoregressive generation, each new token must be generated before it can become input to the next step. Caching the previous keys and values avoids recomputing them as the prefix grows. A training-speed result and a generation-latency result therefore measure different computation schedules. [The Transformer decoder and masking](https://arxiv.org/html/1706.03762#S3.SS1). [Hugging Face's explanation of KV caching](https://huggingface.co/docs/transformers/en/cache_explanation).

## What made larger models possible?

Backpropagation uses derivatives of the loss to determine how to update intermediate layers. The 1986 work by Rumelhart, Hinton, and Williams demonstrated how hidden layers could learn useful representations from output errors. Image recognition still depended on diverse labeled data, efficient convolution, and reliable ways to optimize deeper networks. [The 1986 paper on backpropagation](https://www.nature.com/articles/323533a0).

LeNet and AlexNet show how an idea can carry over to a different experimental setting. Both learn filters shared across positions. AlexNet applied weight sharing to a much larger problem and trained the network on GPUs. ResNet addressed a related question about depth and optimization. Its residual-block experiments let readers compare deeper networks while examining the effect of shortcut connections. [The LeNet paper](https://leon.bottou.org/papers/lecun-98h). [The AlexNet paper](https://proceedings.neurips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html). [The ResNet paper](https://arxiv.org/abs/1512.03385).

Transformers and CLIP also illustrate the role of the **training objective**. A Transformer architecture can serve many sequence tasks. CLIP uses a contrastive objective to align image and text encoders so written descriptions can define the classes at inference. When reading about a new model, record its architecture and objective separately to identify what each contributes. [The Transformer paper](https://arxiv.org/abs/1706.03762). [The CLIP paper](https://arxiv.org/abs/2103.00020).

## Read two papers with the same questions

For AlexNet and the Transformer, write down the task, the evaluation data, and one comparison that illustrates the architectural contribution. Interpret each metric in the context of its own benchmark. This exercise also helps when you need to explain why a specific model is a suitable baseline.

## Compare what each paper contributes

| Paper | Input | What to look for in the experiments |
| --- | --- | --- |
| LeNet-5 | Images and regions in documents | How shared filters recognize strokes in different positions |
| AlexNet | ImageNet images and labels | Dataset setup, top-k evaluation, and the effects of training choices |
| ResNet | Images | Networks with and without shortcuts at comparable depths |
| Transformer | Token sequences | How attention relates sequence positions and how translation quality is measured |
| CLIP | Image–text pairs | Zero-shot predictions and the effect of class descriptions |

Treating the difference between two unrelated benchmark scores as an architectural improvement leads to misleading conclusions. Top-5 classification performance on a 1,000-class image dataset answers a different question from machine translation quality or zero-shot classification. Find a comparison **within the same paper** first, then relate papers through their ideas and experimental settings.

## Practice reading an experiment

Find Table 2 in the ResNet paper and compare validation top-1 error on ImageNet. The plain 18-layer network reached 27.94% error, while the plain 34-layer counterpart reached 28.54%, an increase of 0.60 percentage points. At the same depth of 34 layers, the residual network reached 25.03%, a reduction of 3.51 percentage points against the plain network. [ResNet, Table 2 and Figure 4](https://arxiv.org/html/1512.03385#S4).

Figure 4 provides a second clue. The deeper plain network also had higher training error during training. The training curves support the authors' explanation that the deeper plain network was harder to optimize in this setup. When evaluating a similar change, compare both curves and compare architectures at the same depth before attributing a gain to a specific component. [ResNet, Figure 4](https://arxiv.org/html/1512.03385#S4).

### Check your interpretation

Write one conclusion that identifies the architectural change, the conditions held fixed, and the metric used. Then state one question the experiment leaves open, such as whether the result holds for a small camera dataset. Repeat this for an experiment in the CLIP paper and identify the source of the training image–text pairs and the prompts used for zero-shot evaluation. [CLIP evaluation protocol](https://arxiv.org/abs/2103.00020).
