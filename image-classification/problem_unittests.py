import numpy as np
import torch
from torch import nn


def _print_success_message():
    print('Tests Passed')


def test_normalize(normalize):
    test_shape = (np.random.choice(range(1, 1000)), 32, 32, 3)
    test_numbers = np.random.choice(range(256), test_shape)
    normalize_out = normalize(test_numbers)

    assert type(normalize_out).__module__ == np.__name__,\
        'Not Numpy Object'

    assert normalize_out.shape == test_shape,\
        'Incorrect Shape. {} shape found'.format(normalize_out.shape)

    assert normalize_out.max() <= 1 and normalize_out.min() >= 0,\
        'Incorect Range. {} to {} found'.format(normalize_out.min(), normalize_out.max())

    _print_success_message()


def test_one_hot_encode(one_hot_encode):
    test_shape = np.random.choice(range(1, 1000))
    test_numbers = np.random.choice(range(10), test_shape)
    one_hot_out = one_hot_encode(test_numbers)

    assert type(one_hot_out).__module__ == np.__name__,\
        'Not Numpy Object'

    assert one_hot_out.shape == (test_shape, 10),\
        'Incorrect Shape. {} shape found'.format(one_hot_out.shape)

    n_encode_tests = 5
    test_pairs = list(zip(test_numbers, one_hot_out))
    test_indices = np.random.choice(len(test_numbers), n_encode_tests)
    labels = [test_pairs[test_i][0] for test_i in test_indices]
    enc_labels = np.array([test_pairs[test_i][1] for test_i in test_indices])
    new_enc_labels = one_hot_encode(labels)

    assert np.array_equal(enc_labels, new_enc_labels),\
        'Encodings returned different results for the same numbers.\n' \
        'For the first call it returned:\n' \
        '{}\n' \
        'For the second call it returned\n' \
        '{}\n' \
        'Make sure you save the map of labels to encodings outside of the function.'.format(enc_labels, new_enc_labels)

    for one_hot in new_enc_labels:
        assert (one_hot == 1).sum() == 1,\
            'Each one-hot-encoded value should include the number 1 exactly once.\n' \
            'Found {}\n'.format(one_hot)
        assert (one_hot == 0).sum() == len(one_hot) - 1,\
            'Each one-hot-encoded value should include zeros in all but one position.\n' \
            'Found {}\n'.format(one_hot)

    _print_success_message()


def test_con_pool(conv2d_maxpool):
    # Inputs are channels first: (batch, channels, height, width)
    test_x = torch.rand(3, 5, 32, 32)
    layer = conv2d_maxpool(5, 10, (2, 2), (4, 4), (2, 2), (2, 2))

    assert isinstance(layer, nn.Module),\
        'conv2d_maxpool should return an nn.Module (for example an nn.Sequential)'

    out = layer(test_x)

    assert tuple(out.shape) == (3, 10, 4, 4),\
        'Incorrect Shape.  Found {} shape'.format(tuple(out.shape))

    assert sum(p.numel() for p in layer.parameters()) > 0,\
        'The layer has no weights. Did you add a convolution?'

    _print_success_message()


def test_flatten(flatten):
    test_x = torch.rand(7, 6, 10, 30)
    flat_out = flatten(test_x)

    assert tuple(flat_out.shape) == (7, 10 * 30 * 6),\
        'Incorrect Shape.  Found {} shape'.format(tuple(flat_out.shape))

    _print_success_message()


def test_fully_conn(fully_conn):
    test_x = torch.rand(7, 128)
    layer = fully_conn(128, 40)

    assert isinstance(layer, nn.Module),\
        'fully_conn should return an nn.Module (for example an nn.Sequential)'

    out = layer(test_x)

    assert tuple(out.shape) == (7, 40),\
        'Incorrect Shape.  Found {} shape'.format(tuple(out.shape))

    _print_success_message()


def test_output(output):
    test_x = torch.rand(7, 128)
    layer = output(128, 40)

    assert isinstance(layer, nn.Module),\
        'output should return an nn.Module (for example an nn.Linear)'

    out = layer(test_x)

    assert tuple(out.shape) == (7, 40),\
        'Incorrect Shape.  Found {} shape'.format(tuple(out.shape))

    _print_success_message()


def test_conv_net(ConvNet):
    net = ConvNet(dropout_probability=0.5)

    assert isinstance(net, nn.Module),\
        'ConvNet should be a subclass of nn.Module'

    assert any(isinstance(m, nn.Dropout) for m in net.modules()),\
        'The model has no dropout layer. Add nn.Dropout(dropout_probability) to one or more layers.'

    assert any(isinstance(m, nn.Conv2d) for m in net.modules()),\
        'The model has no convolutional layer.'

    logits_out = net(torch.rand(4, 3, 32, 32))

    assert tuple(logits_out.shape) == (4, 10),\
        'Incorrect Model Output.  Found {}'.format(tuple(logits_out.shape))

    print('Neural Network Built!')


def test_train_nn(train_neural_network):
    model = nn.Sequential(nn.Flatten(), nn.Dropout(0.5), nn.Linear(3 * 32 * 32, 10))
    test_x = torch.rand(128, 3, 32, 32)
    test_y = torch.eye(10)[torch.randint(0, 10, (128,))]
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loss_fn = nn.CrossEntropyLoss()

    before = [p.detach().clone() for p in model.parameters()]
    train_neural_network(model, optimizer, loss_fn, test_x, test_y)

    assert any(not torch.equal(b, p) for b, p in zip(before, model.parameters())),\
        'The weights did not change. Compute the loss, call backward() and take an optimizer step.'

    assert model.training,\
        'Dropout is only active in training mode: call model.train() inside train_neural_network.'

    _print_success_message()
