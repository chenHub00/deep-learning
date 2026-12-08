# Deep Learning Nanodegree Foundation

This repository contains material related to Udacity's [Deep Learning Nanodegree Foundation](https://www.udacity.com/course/deep-learning-nanodegree-foundation--nd101) program. It consists of a bunch of tutorial notebooks for various deep learning topics. In most cases, the notebooks lead you through implementing models such as convolutional networks, recurrent networks, and GANs. There are other topics covered such as weight intialization and batch normalization.

There are also notebooks used as projects for the Nanodegree program. In the program itself, the projects are reviewed by Udacity experts, but they are available here as well.

## Table Of Contents

New to the material? See the suggested order in [docs/curriculum.md](docs/curriculum.md).

### Tutorials

* [Sentiment Analysis with Numpy](https://github.com/udacity/deep-learning/tree/master/sentiment-network): [Andrew Trask](http://iamtrask.github.io/) leads you through building a sentiment analysis model, predicting if some text is positive or negative.
* [Weight Intialization](https://github.com/udacity/deep-learning/tree/master/weight-initialization): Explore how initializing network weights affects performance.
* [Autoencoders](https://github.com/udacity/deep-learning/tree/master/autoencoder): Build models for image compression and denoising, using feed-forward and convolution networks in PyTorch.
* [Transfer Learning (ConvNet)](https://github.com/udacity/deep-learning/tree/master/transfer-learning). In practice, most people don't train their own large networkd on huge datasets, but use pretrained networks such as VGGnet. Here you'll use VGGnet (from torchvision) to classify images of flowers without training a network on the images themselves.
* [Intro to Recurrent Networks (Character-wise RNN)](https://github.com/udacity/deep-learning/tree/master/intro-to-rnns): Recurrent neural networks are able to use information about the sequence of data, such as the sequence of characters in text.
* [Embeddings (Word2Vec)](https://github.com/udacity/deep-learning/tree/master/embeddings): Implement the Word2Vec model to find semantic representations of words for use in natural language processing.
* [Sentiment Analysis RNN](https://github.com/udacity/deep-learning/tree/master/sentiment-rnn): Implement a recurrent neural network that can predict if a text sample is positive or negative.
* [Tensorboard](https://github.com/udacity/deep-learning/tree/master/tensorboard): Use TensorBoard to visualize the network graph, as well as how parameters change through training.
* [Reinforcement Learning (Q-Learning)](https://github.com/udacity/deep-learning/tree/master/reinforcement): Implement a deep Q-learning network to play a simple game from OpenAI Gym.
* [Sequence to sequence](https://github.com/udacity/deep-learning/tree/master/seq2seq): Implement a sequence-to-sequence recurrent network.
* [Batch normalization](https://github.com/udacity/deep-learning/tree/master/batch-norm): Learn how to improve training rates and network stability with batch normalizations.
* [Generative Adversatial Network on MNIST](https://github.com/udacity/deep-learning/tree/master/gan_mnist): Train a simple generative adversarial network on the MNIST dataset.
* [Deep Convolutional GAN (DCGAN)](https://github.com/udacity/deep-learning/tree/master/dcgan-svhn): Implement a DCGAN to generate new images based on the Street View House Numbers (SVHN) dataset.
* [Intro to PyTorch](intro-to-pytorch): Start building neural networks with PyTorch: a notMNIST letter-classification lab, student admissions, MNIST digit recognition and bag-of-words sentiment analysis. (The original TFLearn and Keras notebooks are kept in [`legacy/`](legacy).)

### Projects

* [Your First Neural Network](https://github.com/udacity/deep-learning/tree/master/first-neural-network): Implement a neural network in Numpy to predict bike rentals.
* [Image classification](https://github.com/udacity/deep-learning/tree/master/image-classification): Build a convolutional neural network with PyTorch to classify CIFAR-10 images.
* [Text Generation](https://github.com/udacity/deep-learning/tree/master/tv-script-generation): Train a recurrent neural network on scripts from The Simpson's (copyright Fox) to generate new scripts.
* [Machine Translation](https://github.com/udacity/deep-learning/tree/master/language-translation): Train a sequence to sequence network for English to French translation (on a simple dataset)
* [Face Generation](https://github.com/udacity/deep-learning/tree/master/face_generation): Use a DCGAN on the CelebA dataset to generate images of novel and realistic human faces.


## Dependencies

The repository is being ported to **PyTorch** (Python 3.11/3.12) one folder at a time.

### Modern setup (ported notebooks)

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

or with conda: `conda env create -f environment.yml`.

The heavier notebooks read the environment variable `DL_SMOKE=1` to train for far fewer batches or on a smaller subset of the data; CI sets it, and you can too for a quick check that everything runs (leave it unset for the full lesson).

Notebooks listed in `ported_notebooks.txt` are executed by CI (`pytest --nbmake <notebook>`). Exercise notebooks have TODO blanks, so `tests/test_solved_notebooks.py` fills them in from the matching solutions notebook and runs the result (`pytest tests`).

### Using a GPU

The ported notebooks pick a device automatically (`cuda`, then Apple `mps`, then `cpu`) and print it near the top. To use an NVIDIA GPU you only need a PyTorch build that matches your driver:

1. Check the driver with `nvidia-smi` (the "CUDA Version" it shows is the highest your driver supports).
2. Install the matching build from [pytorch.org](https://pytorch.org/get-started/locally/). On Linux the default `pip install -r requirements.txt` already installs a CUDA build. On Windows the default wheel is CPU-only, so use the index URL the selector gives you, for example:

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

3. Check it: `python -c "import torch; print(torch.cuda.is_available())"` should print `True`, and the notebooks should print `Using device: cuda`.

The small models in `intro-to-pytorch/` run about as fast on a CPU; the GPU starts to matter for the convolutional, recurrent and GAN notebooks. CI always uses the CPU build.

### Legacy setup (not yet ported)

Notebooks that have not been ported still target TensorFlow 1.0 / Python 3.5 and use the `requirements.txt` in their own folder or the Conda files in `environments/`. These will be removed once the port is complete.
