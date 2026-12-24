import os
import runpy
import sys
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from besser.BUML.metamodel.nn import (
    NN,
    Configuration,
    Conv2D,
    Dataset,
    FlattenLayer,
    Image,
    LinearLayer,
    PoolingLayer,
)
from besser.generators.nn.tf.tf_code_generator import TFGenerator


def run_tests():
    """Run tests"""
    pytest.main([__file__])


def nn_buml():
    nn_model: NN = NN(name="my_model")
    nn_model.add_layer(Conv2D(
        name="l1", actv_func="relu", in_channels=3, out_channels=32,
        kernel_dim=[3, 3], permute_in=True
    ))
    nn_model.add_layer(PoolingLayer(
        name="l2", pooling_type="max", dimension="2D", kernel_dim=[2, 2]
    ))

    nn_model.add_layer(Conv2D(
        name="l3", actv_func="relu", in_channels=32, out_channels=64,
        kernel_dim=[3, 3]
    ))
    nn_model.add_layer(PoolingLayer(
        name="l4", pooling_type="max", dimension="2D", kernel_dim=[2, 2]
    ))
    nn_model.add_layer(Conv2D(
        name="l5", actv_func="relu", in_channels=64, out_channels=64,
        kernel_dim=[3, 3], permute_out=True
    ))
    nn_model.add_layer(FlattenLayer(name="l6"))
    nn_model.add_layer(LinearLayer(
        name="l7", actv_func="relu", in_features=1024, out_features=64
    ))
    nn_model.add_layer(LinearLayer(
        name="l8", in_features=64, out_features=10
    ))

    configuration: Configuration = Configuration(
        batch_size=32, epochs=10, learning_rate=0.001, optimizer="adam",
        metrics=["f1-score"], loss_function="crossentropy"
    )

    nn_model.add_configuration(configuration)

    image = Image(shape=[32, 32, 3], normalize=False)

    train_data = Dataset(
        name="train_data", path_data="C:/Users/dataset/cifar10/train",
        task_type="multi_class", input_format="images", image=image
    )
    test_data = Dataset(
        name="test_data", path_data="C:/Users/dataset/cifar10/test"
    )

    nn_model.add_train_data(train_data)
    nn_model.add_test_data(test_data)
    return nn_model


# Test nn subclassing
def test_nn_subclassing(tmpdir):
    """Test nn subclassing"""
    
    nn_model = nn_buml()

    # Using tmpdir to create a temporary output directory
    output_dir = tmpdir.mkdir("example")

    pytorch_model = TFGenerator(
        model=nn_model, output_dir=str(output_dir), generation_type="subclassing"
    )
    pytorch_model.generate()

    output_file = os.path.join(str(output_dir), 'tf_nn_subclassing.py')
    assert os.path.exists(output_file), "The file was not created."

    with open(output_file, 'r', encoding="utf-8") as file:
        content = file.read()

    # Check for expected lines in the file
    assert "class NeuralNetwork(tf.keras.Model):" in content, "Missing NN class definition in the generated file."
    assert f"{nn_model.name} = NeuralNetwork()" in content, "Missing NN class instantiation in the generated file."
    assert f"train_loader = load_dataset(\"{nn_model.train_data.path_data}\"" in content, "Training data path is incorrect."
    assert f"IMAGE_SIZE = ({nn_model.train_data.image.shape[0]}, {nn_model.train_data.image.shape[1]})" in content, "Image shape is incorrect."
    assert f"batch_size={nn_model.configuration.batch_size}," in content, "Batch size is incorrect."
    assert f"learning_rate={nn_model.configuration.learning_rate}" in content, "Learning rate is incorrect."
    assert f"train(my_model, train_loader, criterion, optimizer, {nn_model.configuration.epochs}" in content, "Epochs is incorrect."
    assert f"metrics = {nn_model.configuration.metrics}" in content, "Metrics is incorrect."


# Test nn sequential
def test_nn_sequential(tmpdir):
    """Test nn sequential"""

    nn_model = nn_buml()

    # Using tmpdir to create a temporary output directory
    output_dir = tmpdir.mkdir("example")

    pytorch_model = TFGenerator(
        model=nn_model, output_dir=str(output_dir), generation_type="sequential"
    )
    pytorch_model.generate()

    output_file = os.path.join(str(output_dir), 'tf_nn_sequential.py')
    assert os.path.exists(output_file), "The file was not created."

    with open(output_file, 'r', encoding="utf-8") as file:
        content = file.read()

    # Check for expected lines in the file
    assert f"{nn_model.name} = Sequential([" in content, "Missing NN sequential module in the generated file."


def run_adaptive_pooling(pooling_type, generation_type, output_dir, monkeypatch, in_keras, in_addons):
    """Run a generated script with stand-ins for TensorFlow, and return the pooling layer it builds."""
    def stand_in(source, *names):
        return SimpleNamespace(**{name: partial(lambda *made, **args: (*made, args), source, name) for name in names})

    adaptive = ("AdaptiveAveragePooling2D", "AdaptiveMaxPooling2D")
    for module, content in {
        "tensorflow": SimpleNamespace(keras=SimpleNamespace(Model=object)),
        "keras": SimpleNamespace(layers=stand_in("keras", "Flatten", *(adaptive if in_keras else ()))),
        "keras.models": SimpleNamespace(Sequential=list),
        "tensorflow_addons": SimpleNamespace(layers=stand_in("addons", *adaptive)) if in_addons else None,
    }.items():
        monkeypatch.setitem(sys.modules, module, content)

    model = NN(name="my_model")
    model.add_layer(PoolingLayer(name="p1", pooling_type=pooling_type, dimension="2D", output_dim=[6, 6]))
    model.add_layer(FlattenLayer(name="f1"))
    TFGenerator(model=model, output_dir=str(output_dir), generation_type=generation_type).generate()
    script = runpy.run_path(str(output_dir / f"tf_nn_{generation_type}.py"))
    return script["NeuralNetwork"]().p1 if generation_type == "subclassing" else script["my_model"][0]


@pytest.mark.parametrize("pooling_type, layer", [
    ("adaptive_average", "AdaptiveAveragePooling2D"), ("adaptive_max", "AdaptiveMaxPooling2D")])
@pytest.mark.parametrize("in_keras, source", [(True, "keras"), (False, "addons")])
@pytest.mark.parametrize("generation_type", ["subclassing", "sequential"])
def test_adaptive_pooling_is_of_keras_or_else_of_addons(
        pooling_type, layer, in_keras, source, generation_type, tmp_path, monkeypatch):
    """Keras has it since 3.13; ``tensorflow_addons`` has no package for Python 3.12."""
    built = run_adaptive_pooling(pooling_type, generation_type, tmp_path, monkeypatch, in_keras, in_addons=True)
    assert built == (source, layer, {"output_size": (6, 6)})


@pytest.mark.parametrize("generation_type", ["subclassing", "sequential"])
def test_adaptive_pooling_without_a_layer_says_what_to_install(generation_type, tmp_path, monkeypatch):
    with pytest.raises(SystemExit) as stop:
        run_adaptive_pooling("adaptive_max", generation_type, tmp_path, monkeypatch, in_keras=False, in_addons=False)
    assert stop.value.code == (
        "Adaptive pooling needs Keras 3.13 or later: pip install --upgrade tensorflow keras")


@pytest.mark.parametrize("generation_type", ["subclassing", "sequential"])
def test_only_adaptive_pooling_looks_for_its_layer(generation_type, tmp_path):
    TFGenerator(model=nn_buml(), output_dir=str(tmp_path), generation_type=generation_type).generate()
    code = (tmp_path / f"tf_nn_{generation_type}.py").read_text(encoding="utf-8")
    assert "\n    from keras import layers\n" in code
    assert "adaptive" not in code.lower() and "tensorflow_addons" not in code


class NotInstalled:
    """Import finder that fails for the given modules with the error Python raises when it finds no such module."""

    def __init__(self, modules):
        self.modules = modules

    def find_spec(self, name, path=None, target=None):
        if name in self.modules:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)


def run_training_script(input_format, normalize, generation_type, output_dir, monkeypatch, missing, broken=(),
                        damaged=()):
    """Load a generated script with stand-ins for its packages, without the ``missing`` modules, with nothing in
    the ``broken`` packages, and with the ``damaged`` ones imported from ``output_dir`` instead of a stand-in.
    Without an ``input_format`` the network has no training data."""
    model = nn_buml()
    if input_format is None:
        model.train_data = model.test_data = None
    else:
        model.train_data.input_format = input_format
        model.train_data.image.normalize = normalize
    for module in ("keras", "keras.models", "sklearn", "sklearn.metrics", "pandas", "PIL"):
        monkeypatch.setitem(sys.modules, module, MagicMock())
    monkeypatch.setitem(sys.modules, "tensorflow", SimpleNamespace(keras=SimpleNamespace(Model=object)))
    TFGenerator(model=model, output_dir=str(output_dir), generation_type=generation_type).generate()
    for module in [name for name in sys.modules if name.split(".")[0] in {*missing, *damaged}]:
        monkeypatch.delitem(sys.modules, module)
    monkeypatch.setattr(sys, "meta_path", [NotInstalled(missing), *sys.meta_path])
    for module in broken:
        monkeypatch.setitem(sys.modules, module, SimpleNamespace())
    script = output_dir / f"tf_nn_{generation_type}.py"
    runpy.run_path(str(script))
    return script.read_text(encoding="utf-8")


@pytest.mark.parametrize("generation_type", ["subclassing", "sequential"])
def test_images_that_are_not_normalized_need_no_besser(generation_type, tmp_path, monkeypatch):
    """The CIFAR-10 example stopped at ``No module named 'besser'``."""
    code = run_training_script("images", False, generation_type, tmp_path, monkeypatch, ["besser", "PIL"])
    assert "tf.cast(image, tf.float32) / 255.0, label" in code
    assert "compute_mean_std" not in code


@pytest.mark.parametrize("generation_type", ["subclassing", "sequential"])
def test_normalized_images_keep_the_mean_and_std_of_the_helper(generation_type, tmp_path, monkeypatch):
    code = run_training_script("images", True, generation_type, tmp_path, monkeypatch, [])
    assert 'scale, mean, std = compute_mean_std("C:/Users/dataset/cifar10/train",' in code
    assert "num_samples=100, target_size=IMAGE_SIZE)" in code
    assert "image = (image - mean) / std" in code


@pytest.mark.parametrize("input_format, normalize, missing, packages", [
    (None, False, "tensorflow", "tensorflow"),
    (None, False, "keras", "tensorflow"),
    ("images", False, "tensorflow", "tensorflow scikit-learn"),
    ("images", False, "keras", "tensorflow scikit-learn"),
    ("images", False, "sklearn", "tensorflow scikit-learn"),
    ("images", True, "besser", "tensorflow scikit-learn besser pillow"),
    ("images", True, "PIL", "tensorflow scikit-learn besser pillow"),
    ("csv", False, "tensorflow", "tensorflow scikit-learn pandas"),
    ("csv", False, "pandas", "tensorflow scikit-learn pandas"),
])
@pytest.mark.parametrize("generation_type", ["subclassing", "sequential"])
def test_missing_package_says_what_to_install(
        input_format, normalize, missing, packages, generation_type, tmp_path, monkeypatch):
    with pytest.raises(SystemExit) as stop:
        run_training_script(input_format, normalize, generation_type, tmp_path, monkeypatch, [missing])
    assert stop.value.code.startswith("This script needs more packages (")
    assert f"No module named '{missing}'" in stop.value.code
    assert stop.value.code.endswith(f"): pip install {packages}")


@pytest.mark.parametrize("broken", ["keras", "sklearn.metrics"])
@pytest.mark.parametrize("generation_type", ["subclassing", "sequential"])
def test_broken_package_shows_its_own_error(broken, generation_type, tmp_path, monkeypatch):
    """It is installed, so the command to install it would not help."""
    with pytest.raises(ImportError, match="cannot import name"):
        run_training_script("images", False, generation_type, tmp_path, monkeypatch, [], [broken])


@pytest.mark.parametrize("package, missing", [
    ("tensorflow", "tensorflow.python"),
    ("keras", "keras.src"),
    ("keras", "torch"),  # with KERAS_BACKEND=torch
    ("sklearn", "sklearn.utils"),
    ("pandas", "pandas.io"),
])
@pytest.mark.parametrize("generation_type", ["subclassing", "sequential"])
def test_module_missing_inside_a_package_shows_its_own_error(
        package, missing, generation_type, tmp_path, monkeypatch):
    """The package is installed, so pip would answer that there is nothing to do."""
    (tmp_path / package).mkdir()
    (tmp_path / package / "__init__.py").write_text(f"import {missing}\n", encoding="utf-8")
    monkeypatch.syspath_prepend(tmp_path)
    with pytest.raises(ModuleNotFoundError) as error:
        run_training_script("csv", False, generation_type, tmp_path, monkeypatch, [missing], damaged=[package])
    assert error.value.name == missing


if __name__ == "__main__":
    run_tests()
