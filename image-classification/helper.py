import os

import matplotlib.pyplot as plt
import numpy as np
import torch

LABEL_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

device = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available()
                      else "cpu")

# DL_SMOKE=1 shrinks the data so the notebook finishes in seconds (used by the tests and CI).
SMOKE = os.environ.get('DL_SMOKE') == '1'

# Set to True when the real CIFAR-10 files could not be downloaded and stand-in images are used.
USING_STAND_IN = False


def _load_label_names():
    """
    Load the label names
    """
    return LABEL_NAMES


def _stand_in_images(n, seed):
    """
    Small synthetic stand-in for CIFAR-10: every class has its own colour and stripe pattern, plus noise.
    Only used in smoke mode when the real dataset can not be downloaded (for example on a machine
    without internet access); it lets the notebook run end to end, but the accuracies are meaningless.
    """
    rng = np.random.RandomState(seed)
    labels = rng.randint(0, 10, n)
    yy, xx = np.mgrid[0:32, 0:32] / 32.0
    images = np.empty((n, 32, 32, 3), dtype=np.uint8)
    for c in range(10):
        crng = np.random.RandomState(100 + c)
        colour = crng.uniform(0.2, 0.8, 3)
        stripes = 0.25 * np.sin(2 * np.pi * ((c % 5 + 1) * (xx if c < 5 else yy)))
        base = colour[None, None, :] + stripes[:, :, None]
        idx = np.where(labels == c)[0]
        noisy = base[None] + 0.1 * rng.randn(len(idx), 32, 32, 3)
        images[idx] = (np.clip(noisy, 0, 1) * 255).astype(np.uint8)
    return images, labels


def load_cifar10(root='data'):
    """
    Download (if needed) and load CIFAR-10.

    :return: train_features (50000, 32, 32, 3) uint8, train_labels (50000,), test_features, test_labels
    """
    global USING_STAND_IN
    try:
        from torchvision import datasets
        train = datasets.CIFAR10(root, train=True, download=True)
        test = datasets.CIFAR10(root, train=False, download=True)
        data = (train.data, np.array(train.targets), test.data, np.array(test.targets))
        if SMOKE:
            data = (data[0][:10000], data[1][:10000], data[2][:2000], data[3][:2000])
        return data
    except Exception as error:
        if not SMOKE:
            raise
        USING_STAND_IN = True
        print('WARNING: could not download CIFAR-10 ({}).'.format(type(error).__name__))
        print('DL_SMOKE=1, so synthetic stand-in images are used. Accuracies are not meaningful.')
        train_x, train_y = _stand_in_images(10000, 0)
        test_x, test_y = _stand_in_images(2000, 1)
        return train_x, train_y, test_x, test_y


def display_stats(features, labels, sample_id):
    """
    Display stats of the dataset and one example image
    """
    if not (0 <= sample_id < len(features)):
        print('{} samples.  {} is out of range.'.format(len(features), sample_id))
        return None

    print('Samples: {}'.format(len(features)))
    print('Label Counts: {}'.format(dict(zip(*np.unique(labels, return_counts=True)))))
    print('First 20 Labels: {}'.format(list(labels[:20])))

    sample_image = features[sample_id]
    sample_label = labels[sample_id]

    print('\nExample of Image {}:'.format(sample_id))
    print('Image - Min Value: {} Max Value: {}'.format(sample_image.min(), sample_image.max()))
    print('Image - Shape: {}'.format(sample_image.shape))
    print('Label - Label Id: {} Name: {}'.format(sample_label, LABEL_NAMES[sample_label]))
    plt.axis('off')
    plt.imshow(sample_image)


def to_tensors(features, labels):
    """
    Turn preprocessed Numpy arrays (N, 32, 32, 3) and one-hot labels (N, 10) into tensors on the device.
    PyTorch convolutions expect *channels first*, so the images become (N, 3, 32, 32).
    """
    x = torch.as_tensor(np.asarray(features), dtype=torch.float32).permute(0, 3, 1, 2).contiguous()
    y = torch.as_tensor(np.asarray(labels), dtype=torch.float32)
    return x.to(device), y.to(device)


def preprocess_data(normalize, one_hot_encode, features, labels, test_features, test_labels):
    """
    Preprocess the training, validation and test data with the student's functions.
    The training data is split into 5 batches; the last 10% of each batch is kept for validation.

    :return: (list of 5 (features, labels) training batches, (valid_features, valid_labels),
              (test_features, test_labels)), all as tensors on the device
    """
    n_batches = 5
    size = len(features) // n_batches
    train_batches = []
    valid_features, valid_labels = [], []

    for i in range(n_batches):
        batch_features = features[i * size:(i + 1) * size]
        batch_labels = labels[i * size:(i + 1) * size]
        validation_count = int(len(batch_features) * 0.1)

        train_batches.append(to_tensors(normalize(batch_features[:-validation_count]),
                                        one_hot_encode(batch_labels[:-validation_count])))
        valid_features.append(batch_features[-validation_count:])
        valid_labels.append(batch_labels[-validation_count:])

    valid = to_tensors(normalize(np.concatenate(valid_features)), one_hot_encode(np.concatenate(valid_labels)))
    test = to_tensors(normalize(test_features), one_hot_encode(test_labels))
    return train_batches, valid, test


def batch_features_labels(features, labels, batch_size):
    """
    Split features and labels into batches
    """
    for start in range(0, len(features), batch_size):
        end = min(start + batch_size, len(features))
        yield features[start:end], labels[start:end]


def display_image_predictions(features, labels, top_values, top_indices):
    """
    Show images with the model's top predictions.

    :param features: images to show, shape (N, 32, 32, 3)
    :param labels: one-hot labels, shape (N, 10)
    :param top_values: probabilities of the top predictions, shape (N, k)
    :param top_indices: class ids of the top predictions, shape (N, k)
    """
    label_ids = np.argmax(labels, axis=1)

    fig, axies = plt.subplots(nrows=len(features), ncols=2)
    fig.tight_layout()
    fig.suptitle('Softmax Predictions', fontsize=20, y=1.1)

    n_predictions = top_values.shape[1]
    margin = 0.05
    ind = np.arange(n_predictions)
    width = (1. - 2. * margin) / n_predictions

    for image_i, (feature, label_id, pred_indices, pred_values) in enumerate(
            zip(features, label_ids, top_indices, top_values)):
        pred_names = [LABEL_NAMES[pred_i] for pred_i in pred_indices]
        correct_name = LABEL_NAMES[label_id]

        axies[image_i][0].imshow(feature)
        axies[image_i][0].set_title(correct_name)
        axies[image_i][0].set_axis_off()

        axies[image_i][1].barh(ind + margin, pred_values[::-1], width)
        axies[image_i][1].set_yticks(ind + margin)
        axies[image_i][1].set_yticklabels(pred_names[::-1])
        axies[image_i][1].set_xticks([0, 0.5, 1.0])
