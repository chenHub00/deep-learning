import os

import numpy as np

# DL_SMOKE=1 shrinks the data so the notebook finishes in seconds (used by the tests and CI).
SMOKE = os.environ.get('DL_SMOKE') == '1'

# Set to True when the real SVHN files could not be downloaded and stand-in images are used.
USING_STAND_IN = False


def _stand_in_images(n, seed):
    """
    Synthetic stand-in for SVHN: every class has its own colour and stripe pattern, plus noise.
    Only used in smoke mode when the real dataset can not be downloaded; the accuracies are meaningless.
    Returns images with shape (n, 3, 32, 32) as uint8 and labels in 0-9.
    """
    rng = np.random.RandomState(seed)
    labels = rng.randint(0, 10, n)
    yy, xx = np.mgrid[0:32, 0:32] / 32.0
    images = np.empty((n, 3, 32, 32), dtype=np.uint8)
    for c in range(10):
        colour = np.random.RandomState(200 + c).uniform(0.2, 0.8, 3)
        stripes = 0.3 * np.sin(2 * np.pi * ((c % 5 + 1) * (xx if c < 5 else yy)))
        base = colour[:, None, None] + stripes[None]
        idx = np.where(labels == c)[0]
        noisy = base[None] + 0.1 * rng.randn(len(idx), 3, 32, 32)
        images[idx] = (np.clip(noisy, 0, 1) * 255).astype(np.uint8)
    return images, labels


def load_svhn(root='data'):
    """
    Download (if needed) and load SVHN with torchvision.

    :return: (train_x, train_y), (test_x, test_y): images (N, 3, 32, 32) uint8, labels 0-9 (digit 0 is label 0)
    """
    global USING_STAND_IN
    try:
        from torchvision import datasets
        train = datasets.SVHN(root, split='train', download=True)
        test = datasets.SVHN(root, split='test', download=True)
        data = ((train.data, np.array(train.labels)), (test.data, np.array(test.labels)))
        if SMOKE:
            data = ((data[0][0][:5000], data[0][1][:5000]), (data[1][0][:1000], data[1][1][:1000]))
        return data
    except Exception as error:
        if not SMOKE:
            raise
        USING_STAND_IN = True
        print('WARNING: could not download SVHN ({}).'.format(type(error).__name__))
        print('DL_SMOKE=1, so synthetic stand-in images are used. Accuracies are not meaningful.')
        return _stand_in_images(5000, 0), _stand_in_images(1000, 1)
