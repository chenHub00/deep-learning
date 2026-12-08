# Image Classification project (CIFAR-10, PyTorch)

Classify the images of the [CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html) with a convolutional
network built in PyTorch.

* `dlnd_image_classification.ipynb` - the project: fill in the cells marked **TODO**. Each function is checked by a
  unit test from `problem_unittests.py` right below it.
* `dlnd_image_classification_solution.ipynb` - a complete version with the same layout.
* `helper.py` - dataset loading, preprocessing and plotting helpers.

CIFAR-10 is downloaded by `torchvision` the first time (about 170 MB) and cached in `data/`.
Set `DL_SMOKE=1` for a tiny, fast run (used by CI); if the download is impossible in that mode, synthetic stand-in
images are used instead so that the notebook can still be executed end to end.
