import os
import re
import runpy
from pathlib import Path

import pytest
from besser.BUML.metamodel.nn import NN, Label
from besser.BUML.notations.nn import buml_neural_network


@pytest.fixture
def nn_model_data(tmpdir):
    """Fixture to generate NN model using a temporary directory."""
    model_path = os.path.join(os.path.dirname(__file__), "nn.txt")
    output_dir = tmpdir.mkdir("buml_output")  # Create temp output directory
    return buml_neural_network(nn_path=model_path, output_dir=str(output_dir), buml_model_file_name="nn_test")

def test_nn_model(nn_model_data):
    """Test NN model structure."""
    nn_model, _, _ = nn_model_data
    assert len(nn_model.modules) == 4
    assert len(nn_model.layers) == 2
    assert len(nn_model.sub_nns) == 2

def test_sub_nn(nn_model_data):
    """Test NN sub-network structure."""
    nn_model, _, _ = nn_model_data
    for sub_nn in nn_model.sub_nns:
        assert sub_nn.name in ["classifier", "features"]
        if sub_nn.name == "classifier":
            assert len(sub_nn.layers) == 5
        else:
            assert len(sub_nn.layers) == 8

def test_training_ds(nn_model_data):
    """Test training dataset properties."""
    _, train_data, _ = nn_model_data
    assert train_data.name == "train_data"
    assert train_data.image.shape == [224, 224]
    for label in train_data.labels:
        assert isinstance(label, Label)


NETWORKS = Path(__file__).resolve().parents[2] / "metamodel" / "nn"


def linear(name, out_features):
    return f"- {name}:\n type=Linear\n in_features=4\n out_features={out_features}\n"


def read(tmp_path, *parts):
    """The network of a text with the given parts after its name, and the training and test data."""
    path = tmp_path / "net.txt"
    path.write_text("net:\n layers:\n" + "".join(parts), encoding="utf-8")
    return buml_neural_network(nn_path=str(path), output_dir=str(tmp_path))


def outline(network):
    """Name and output size of each layer; a sub-network is its name and the outline of its layers."""
    return [(module.name, outline(module) if isinstance(module, NN) else getattr(module, "out_features", None))
            for module in network.modules]


def test_vgg16_has_the_layers_of_the_python_version(tmp_path, monkeypatch):
    """The Flatten layer ``f1`` was replaced by the first convolution of ``features``, also called ``f1``."""
    monkeypatch.chdir(tmp_path)  # vgg16.py writes its scripts to the current folder
    code = runpy.run_path(str(NETWORKS / "vgg16.py"))["vgg16"]
    text, _, _ = buml_neural_network(str(NETWORKS / "txt_notation" / "vgg16.txt"), str(tmp_path))
    assert repr(text.modules) == repr(code.modules)
    assert [type(module).__name__ for module in text.modules] == ["NN", "PoolingLayer", "FlattenLayer", "NN"]


def layers(network):
    """The type and settings of each layer, without its name; a sub-network is the list of its layers."""
    return [layers(module) if isinstance(module, NN) else [type(module).__name__, repr(module).split(",", 1)[1]]
            for module in network.modules]


@pytest.mark.parametrize("name, variable", [
    ("alexnet", "alexnet"), ("lstm", "lstm_model"), ("tutorial_example", "nn_model"), ("vgg16", "vgg16")])
def test_an_example_is_the_same_network_in_python_and_as_text(name, variable, tmp_path, monkeypatch, caplog):
    """The output layer of alexnet.txt had a relu that alexnet.py does not have."""
    monkeypatch.chdir(tmp_path)  # the Python version writes its scripts to the current folder
    code = runpy.run_path(str(NETWORKS / f"{name}.py"))[variable]
    text, _, _ = buml_neural_network(str(NETWORKS / "txt_notation" / f"{name}.txt"), str(tmp_path))
    assert layers(text) == layers(code)
    assert not caplog.records


def test_the_tutorial_has_the_settings_and_data_of_the_python_version(tmp_path, monkeypatch):
    """They stood in blocks the grammar does not have, so placeholders took their place."""
    monkeypatch.chdir(tmp_path)
    code = runpy.run_path(str(NETWORKS / "tutorial_example.py"))["nn_model"]
    text, _, _ = buml_neural_network(str(NETWORKS / "txt_notation" / "tutorial_example.txt"), str(tmp_path))

    def settings(network):
        config, train, test = network.configuration, network.train_data, network.test_data
        return [config.batch_size, config.epochs, config.learning_rate, config.optimizer, config.metrics,
                config.loss_function, config.weight_decay, config.momentum, train.path_data, train.task_type,
                train.input_format, train.image.shape, train.image.normalize, test.path_data]

    assert settings(text) == settings(code)
    assert text.train_data.path_data == "dataset/cifar10/train" and text.configuration.metrics == ["f1-score"]


def test_the_example_of_the_grammar_page_is_read_whole(tmp_path, caplog):
    """The page listed five layers that it did not define."""
    page = Path(__file__).resolve().parents[4] / "docs/source/buml_language/model_building/nn_grammar.rst"
    [example] = re.findall(r"literalinclude:: (\S+)", page.read_text(encoding="utf-8"))
    network, train_data, test_data = buml_neural_network(str((page.parent / example).resolve()), str(tmp_path))
    assert len(network.modules) == 8 and "path_to_data" not in (train_data.path_data, test_data.path_data)
    assert not caplog.records


@pytest.mark.parametrize("layer, sub_network, expected", [
    ("a", "s", [("s", [("a", 2)]), ("t", [("a", 3)]), ("a", 1)]),  # a layer in two sub-networks and beside them
    ("z", "a", [("a", [("a", 2)]), ("t", [("a", 3)]), ("z", 1)]),  # a sub-network with a layer of its own name
    ("a", "a_2", [("a_2", [("a", 2)]), ("t", [("a", 3)]), ("a", 1)]),
    ("nn_model", "s", [("s", [("a", 2)]), ("t", [("a", 3)]), ("nn_model", 1)]),  # a name of the written file
    ("LinearLayer", "s", [("s", [("a", 2)]), ("t", [("a", 3)]), ("LinearLayer", 1)]),
    ("pass", "s", [("s", [("a", 2)]), ("t", [("a", 3)]), ("pass", 1)]),
])
def test_modules_with_the_same_name_stay_apart(tmp_path, caplog, layer, sub_network, expected):
    network, _, _ = read(tmp_path, linear(layer, 1), f"sub_nn:\n - {sub_network}:\n layers:\n", linear("a", 2),
                         "- t:\n layers:\n", linear("a", 3), f"modules:\n - {sub_network}\n - t\n - {layer}\n")
    assert outline(network) == expected
    assert "defined more than once" not in caplog.text and "left out" not in caplog.text


def test_tensor_operation_named_like_a_layer_of_a_sub_network(tmp_path):
    network, _, _ = read(tmp_path, linear("z", 1), "sub_nn:\n - s:\n layers:\n", linear("a", 2),
                         "tensor_ops:\n - name=a\n type=reshape\n reshape_dim=[2, 1]\n modules:\n - s\n - a\n - z\n")
    assert [type(module).__name__ for module in network.modules] == ["NN", "TensorOp", "LinearLayer"]


def test_sub_network_in_two_pieces_and_its_layer_listed_again(tmp_path):
    """Both were read before names could be shared."""
    network, _, _ = read(tmp_path, linear("z", 1), "sub_nn:\n - s:\n layers:\n", linear("a", 2),
                         "- s:\n layers:\n", linear("b", 3), "modules:\n - s\n - a\n - z\n")
    assert outline(network) == [("s", [("a", 2), ("b", 3)]), ("a", 2), ("z", 1)]


@pytest.mark.parametrize("parts, expected, warning", [
    ((linear("a", 1), "modules:\n - a\n - b\n"), [("a", 1)],
     "'b' is listed under 'modules' but not defined: it is left out."),
    ((linear("a", 1), linear("b", 2), "modules:\n - a\n"), [("a", 1)],
     "'b' is defined but not listed under 'modules': it is left out."),
    ((linear("a", 1), linear("a", 2), "modules:\n - a\n"), [("a", 2)],
     "'a' is defined more than once in the network: only the last one is read."),
    ((linear("a", 1), "modules:\n - a\nparams:\n batch_size=3\n"), [("a", 1)],
     "Neural network text, line 9: nothing is read from 'params' on."),
    ((linear("a", 1).replace("out_features", "outputs"), "modules:\n - a\n"), [("a", 1)],
     "Neural network text, line 6: mismatched input 'outputs' expecting 'out_features'"),
])
def test_what_is_not_read_is_said_in_a_warning(tmp_path, caplog, parts, expected, warning):
    network, _, _ = read(tmp_path, *parts)
    assert outline(network) == expected
    assert [record.getMessage() for record in caplog.records if record.levelname == "WARNING"] == [warning]


def test_datasets_are_read(tmp_path):
    """They ended in ``NameError: name 'TrainingDataset' is not defined``."""
    network, train_data, test_data = read(
        tmp_path, linear("a", 2), "modules:\n - a\n",
        "TrainingDataset:\n name=train\n path_data=\"d/train\"\n task_type=multi_class\n input_format=images\n"
        " image=[8, 8, 3]\n labels={(col=\"c\", label=\"cat\"), (col=\"c\", label=\"dog\")}\n",
        "TestDataset:\n name=test\n path_data=\"d/test\"\n")
    assert (train_data.name, train_data.path_data, train_data.task_type) == ("train", "d/train", "multi_class")
    assert train_data.image.shape == [8, 8, 3]
    assert (test_data.name, test_data.path_data) == ("test", "d/test")
    assert (network.train_data, network.test_data) == (train_data, test_data)
