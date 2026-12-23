"""'same' padding and global max pooling give the PyTorch network the shapes and values of the TensorFlow one."""

import math
import os
import runpy

import pytest

from besser.BUML.metamodel.nn import NN, Conv1D, Conv2D, Conv3D, FlattenLayer, LinearLayer, PoolingLayer
from besser.generators.nn.pytorch.pytorch_code_generator import PytorchGenerator
from besser.generators.nn.utils_nn import SamePadding

CONVOLUTIONS = {1: Conv1D, 2: Conv2D, 3: Conv3D}


def _generate(model, out, style):
    PytorchGenerator(model=model, output_dir=str(out), generation_type=style).generate()
    path = os.path.join(str(out), f"pytorch_nn_{style}.py")
    with open(path, encoding="utf-8") as f:
        return f.read(), path


def _load(path, style):
    namespace = runpy.run_path(path)
    return namespace["net"] if style == "sequential" else namespace["NeuralNetwork"]()


def _conv(dim=2, kernel=3, stride=1, **options):
    return CONVOLUTIONS[dim]("c1", kernel_dim=[kernel] * dim, stride_dim=[stride] * dim, in_channels=3,
                             out_channels=8, padding_type="same", **options)


@pytest.mark.parametrize("style", ["subclassing", "sequential"])
@pytest.mark.parametrize("layer, expected", [
    (_conv(), "nn.Conv2d(in_channels=3, out_channels=8, kernel_size=(3, 3), stride=(1, 1), padding='same', "
              "dilation=1, groups=1, bias=True)"),
    (_conv(stride=2), "SamePadding(nn.Conv2d(in_channels=3, out_channels=8, kernel_size=(3, 3), stride=(2, 2), "
                      "padding=0, dilation=1, groups=1, bias=True))"),
    (_conv(padding_amount=1), "stride=(1, 1), padding=1,"),
    (PoolingLayer("p1", pooling_type="max", dimension="2D", kernel_dim=[3, 3], stride_dim=[2, 2],
                  padding_type="same"), "SamePadding(nn.MaxPool2d(kernel_size=(3, 3), stride=(2, 2), padding=0))"),
    (PoolingLayer("p1", pooling_type="global_max", dimension="2D"), "nn.AdaptiveMaxPool2d((1, 1))"),
    (PoolingLayer("p1", pooling_type="global_average", dimension="2D"), "nn.AdaptiveAvgPool2d((1, 1))"),
])
def test_layer_syntax(tmp_path, style, layer, expected):
    """padding_type was never read, so 'same' gave padding=0, and global_max gave an average pooling."""
    model = NN("net")
    model.add_layer(layer)
    code, _ = _generate(model, tmp_path, style)
    assert expected in code
    assert ("import SamePadding" in code) == ("SamePadding(" in expected)


@pytest.mark.parametrize("style", ["subclassing", "sequential"])
def test_network_with_same_padding_runs(tmp_path, style):
    """The linear layer after a 'same' convolution got 8*15*15 values for its 8*16*16 inputs."""
    torch = pytest.importorskip("torch")
    model = NN("net")
    model.add_layer(_conv())
    model.add_layer(PoolingLayer("p1", pooling_type="max", dimension="2D", kernel_dim=[2, 2], stride_dim=[2, 2]))
    model.add_layer(FlattenLayer("f1"))
    model.add_layer(LinearLayer("l1", in_features=8 * 16 * 16, out_features=10))
    _, path = _generate(model, tmp_path, style)
    assert _load(path, style)(torch.zeros(2, 3, 32, 32)).shape == (2, 10)


def test_same_padding_inside_a_sub_network(tmp_path):
    """The import is written for a layer of a sub-network too."""
    torch = pytest.importorskip("torch")
    inner = NN("features")
    inner.add_layer(_conv(stride=2))
    model = NN("net")
    model.add_sub_nn(inner)
    _, path = _generate(model, tmp_path, "subclassing")
    assert _load(path, "subclassing")(torch.zeros(1, 3, 9, 9)).shape == (1, 8, 5, 5)


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("size, kernel, stride, dilation", [
    (7, 3, 2, 1), (8, 3, 2, 1), (9, 2, 2, 1), (10, 5, 3, 1), (5, 1, 2, 1), (11, 3, 2, 2),
])
def test_same_padding_gives_size_over_stride_rounded_up(dim, size, kernel, stride, dilation):
    """TensorFlow's rule for the output size, for every kind of layer."""
    torch = pytest.importorskip("torch")
    x = -torch.ones((1, 2) + (size,) * dim)
    nn = torch.nn
    layers = [getattr(nn, f"Conv{dim}d")(2, 2, kernel, stride, dilation=dilation),
              getattr(nn, f"MaxPool{dim}d")(kernel, stride), getattr(nn, f"AvgPool{dim}d")(kernel, stride)]
    for layer in layers:
        out = SamePadding(layer)(x)
        assert out.shape[2:] == (math.ceil(size / stride),) * dim
        if not isinstance(layer, type(layers[0])):  # padding is neither the maximum nor part of the average
            assert torch.allclose(out, -torch.ones(()))


@pytest.mark.parametrize("size, kernel, stride", [(7, 3, 2), (8, 3, 2), (9, 2, 2), (10, 5, 3)])
def test_same_padding_equals_tensorflow(size, kernel, stride):
    """An even amount on both sides would give the right shape and shifted values."""
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("tensorflow")
    torch.manual_seed(0)
    x = torch.randn(1, 2, size, size)
    x_tf = x.permute(0, 2, 3, 1).numpy()
    conv = torch.nn.Conv2d(2, 3, kernel, stride, bias=False)
    pairs = [
        (conv, tf.nn.conv2d(x_tf, conv.weight.detach().permute(2, 3, 1, 0).numpy(), stride, "SAME")),
        (torch.nn.MaxPool2d(kernel, stride), tf.nn.max_pool2d(x_tf, kernel, stride, "SAME")),
        (torch.nn.AvgPool2d(kernel, stride), tf.nn.avg_pool2d(x_tf, kernel, stride, "SAME")),
    ]
    for layer, expected in pairs:
        ours = SamePadding(layer)(x).detach().permute(0, 2, 3, 1)
        assert torch.allclose(ours, torch.tensor(expected.numpy()), atol=1e-5)
