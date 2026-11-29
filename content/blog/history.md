# Five Milestones in the History of Deep Learning

Deep learning advanced as architectures, data, and computing capacity improved together. These milestones show how ideas that worked for handwritten digits developed into large-scale image recognition and image–text models.

## From digit recognition to ImageNet

- **1998 — LeNet-5.** LeCun and colleagues demonstrated that convolutional networks could learn features directly from digit images for document recognition. Local connections and shared weights let a filter recognize a stroke in multiple positions. [The LeNet paper](https://leon.bottou.org/papers/lecun-98h).
- **2012 — AlexNet.** The ImageNet paper combined a large CNN with GPU training and several regularization techniques. Its results showed what larger datasets and greater computing capacity made possible together. [The AlexNet paper at NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html).
- **2015 — ResNet.** A shortcut connection lets a block learn a residual, often written as $y = F(x) + x$ when the two terms have matching shapes. The design made deeper networks easier to optimize in the reported experiments. [The ResNet paper](https://arxiv.org/abs/1512.03385).

## From text sequences to multimodal models

- **2017 — Transformer.** The architecture uses attention to model relationships between tokens and can process sequence positions in parallel during training. [The Transformer paper](https://arxiv.org/abs/1706.03762).
- **2021 — CLIP.** Training on image–text pairs maps the two modalities into a shared representation space. Written class names can then serve as inputs to zero-shot classification. [The CLIP paper](https://arxiv.org/abs/2103.00020).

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

Find the ResNet comparison between plain and residual networks. Record the depth, error metric, and dataset for each row or curve. Check how training error and test error change. If a deeper network has higher training error, the reported optimization setup has yet to take advantage of its added representational capacity. [Plain and residual network experiments](https://arxiv.org/abs/1512.03385).

### Check your interpretation

Write one conclusion that identifies the architectural change, the conditions held fixed, and the metric used. Then state one question the experiment leaves open, such as whether the result holds for a small camera dataset. Repeat this for an experiment in the CLIP paper and identify the source of the training image–text pairs and the prompts used for zero-shot evaluation. [CLIP evaluation protocol](https://arxiv.org/abs/2103.00020).
