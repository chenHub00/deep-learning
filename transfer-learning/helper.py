import os
import tarfile
from urllib.request import urlretrieve

import numpy as np
import torch
from PIL import Image
from torchvision import models

device = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available()
                      else "cpu")

# DL_SMOKE=1 makes the notebook use tiny stand-in data/weights when a download is impossible.
SMOKE = os.environ.get('DL_SMOKE') == '1'

FLOWERS_URL = 'http://download.tensorflow.org/example_images/flower_photos.tgz'
FLOWER_CLASSES = ['daisy', 'dandelion', 'roses', 'sunflowers', 'tulips']

# Set to True when stand-in data or random VGG weights are used instead of the real ones.
USING_STAND_IN_DATA = False
USING_STAND_IN_WEIGHTS = False


def _make_stand_in_flowers(folder, per_class=16, seed=0):
    """
    Create a tiny synthetic 'flower_photos' folder (one coloured pattern per class, saved as JPEG files)
    so the notebook can run end to end without internet access. The images are not flowers.
    """
    rng = np.random.RandomState(seed)
    yy, xx = np.mgrid[0:256, 0:256] / 256.0
    for c, name in enumerate(FLOWER_CLASSES):
        os.makedirs(os.path.join(folder, name), exist_ok=True)
        colour = np.random.RandomState(50 + c).uniform(0.1, 0.9, 3)
        pattern = 0.3 * np.sin(2 * np.pi * (c + 1) * (xx + yy))
        for i in range(per_class):
            img = colour[None, None, :] + pattern[:, :, None] + 0.1 * rng.randn(256, 256, 3)
            Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(
                os.path.join(folder, name, '{}_{}.jpg'.format(name, i)))


def get_flower_photos(root='data'):
    """
    Download (if needed) and extract the flower photos. Returns the path of the 'flower_photos' folder,
    which has one sub-folder per class.
    """
    global USING_STAND_IN_DATA
    folder = os.path.join(root, 'flower_photos')
    if os.path.isdir(folder):
        return folder
    os.makedirs(root, exist_ok=True)
    archive = os.path.join(root, 'flower_photos.tar.gz')
    try:
        if not os.path.isfile(archive):
            print('Downloading the flower photos (about 220 MB)...')
            urlretrieve(FLOWERS_URL, archive)
        with tarfile.open(archive) as tar:
            tar.extractall(root)
        return folder
    except Exception as error:
        if not SMOKE:
            raise
        USING_STAND_IN_DATA = True
        print('WARNING: could not download the flower photos ({}).'.format(type(error).__name__))
        print('DL_SMOKE=1, so synthetic stand-in images are used. Accuracies are not meaningful.')
        folder = os.path.join(root, 'flower_photos_standin')
        if not os.path.isdir(folder):
            _make_stand_in_flowers(folder)
        return folder


def load_vgg16():
    """
    Load torchvision's VGG16 with its ImageNet weights (downloaded the first time, about 530 MB).
    """
    global USING_STAND_IN_WEIGHTS
    try:
        return models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
    except Exception as error:
        if not SMOKE:
            raise
        USING_STAND_IN_WEIGHTS = True
        print('WARNING: could not download the VGG16 weights ({}).'.format(type(error).__name__))
        print('DL_SMOKE=1, so a randomly initialised VGG16 is used. Accuracies are not meaningful.')
        return models.vgg16(weights=None)
