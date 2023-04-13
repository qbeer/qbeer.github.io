---
title: Fast neural style transfer II.
layout: post
date: 2020-07-06 16:30
image: "/assets/images/dslogo.png"
headerImage: true
tag:
    - deep learning
    - neural networks
    - machine learning
    - style transfer
    - fast neural style transfer 

star: true
category: blog
author: alexolar
description: Working fast neural style transfer implementation
---

# Updates on previous posts

I wrote about neural style transfer previously in [this](https://qbeer.github.io/neural-style-transfer/) and [this](https://qbeer.github.io/fast-neural-style-transfer/) post and I finally corrected my code for the latter to work properly. :)

# Fast neural style transfer

Since I already wrote a blog post about fast neural style transfer I'll just sum up the main idea here quickly. Taking a transform network and a loss network jointly where only the weights of the transform network is updated. After convergence the transfrom model can be used in a feed-forward manner to generate stilizied images.

![](../assets/images/20191122/net_image.png)

### Feature loss

![feature-loss](../assets/images/20191122/feature_loss.png)

$$L_{content}^{\phi, j} (\hat{y}, y) = \frac{1}{C_j H_j W_j} || \phi(\hat{y}) - \phi{y} || ^{2}_{2}$$

To make the content resamble the output image we simple take the Euclidian squared distance between the extracted feautres from the original image $$y$$ and the transformed image $$\hat{y}$$. 

The style loss is a bit trickier. Since we want to keep the style of the style image and not its spatial features we drop spatial structure in a way that was introduced in the original neural style transfer [paper](https://arxiv.org/pdf/1606.05897.pdf) the **Gram matrix**:

![gram matrix](../assets/images/20191122/gram_matrix.png)

Where $$phi_j$$ is a feature map extracted at some intermediate layer from the loss network. Given these Gram-metrices from several intermediate layers we can take the Forbenius-norm of the difference between the Gram-matrix of the style image through the loss net and the transformed image thourgh the loss net.

![style loss](../assets/images/20191122/style_loss.png)

## Results

Van Gogh   | Picasso
:---------:|:--------:
<img src="../assets/images/20200706/starry_night.jpg" height="300rm"> | <img src="../assets/images/20200706/picasso.jpeg" height="300rm">

To train the network with the `imagenette` dataset:

```bash
pipenv shell
pipenv install
pipenv run python train.py --starry_night --width=<width_int> --height=<height-int>
```

## Examples

* Heidelberg - images

Original   | Van Gogh  | Picasso
:---------:|:---------:|:---------:
<img src="../assets/images/20200706/heidelberg.jpg" height="250rm" > | <img src="../assets/images/20200706/heidelberg_styled_vg.png" height="250rm"> | <img src="../assets/images/20200706/heidelberg_styled_pic.png" height="250rm">

### Videos

* Outside scene with friends

Van Gogh | Picasso
:-------:|:-------:
[![mount-vesuvio](https://img.youtube.com/vi/ZjJtOnqJqIg/0.jpg)](https://www.youtube.com/watch?v=ZjJtOnqJqIg) | [![mount-vesuvio](https://img.youtube.com/vi/NzKcvEsIu4s/0.jpg)](https://www.youtube.com/watch?v=NzKcvEsIu4s)

* Mount Vesuvio's inside

Van Gogh | Picasso
:-------:|:-------:
[![outside-scene-with-friends](https://img.youtube.com/vi/xirnt_-sChI/0.jpg)](https://www.youtube.com/watch?v=xirnt_-sChI) | [![outside-scene-with-friends](https://img.youtube.com/vi/lfbySLIlNUk/0.jpg)](https://www.youtube.com/watch?v=lfbySLIlNUk)

There are some burn-out probably due to the original images I've taken because the transfer model cannot handle the extreme pixel values. In the Van Gogh stilizied images the whites are overexposed while in the Picasso stilizied images the sky seems to mess with algorithm.

My implementation is available [here](https://github.com/qbeer/fast-neural-style-transfer)

## @Regards, Alex

### References

[[1] Original implementation by J. C. Johnson](https://github.com/jcjohnson/fast-neural-style#models-from-the-paper).

[[2] A residual PyTorch implementation by E. Linder-Norén](https://github.com/eriklindernoren/Fast-Neural-Style-Transfer)

[[3] The research paper that introduced fast neural style transfer by J. C. Johnson](https://arxiv.org/abs/1603.08155)

