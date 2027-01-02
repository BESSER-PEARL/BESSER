import os
import subprocess
import sys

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
from besser.generators.nn.pytorch.pytorch_code_generator import PytorchGenerator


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

    pytorch_model = PytorchGenerator(
        model=nn_model, output_dir=str(output_dir), generation_type="subclassing"
    )
    pytorch_model.generate()

    output_file = os.path.join(str(output_dir), 'pytorch_nn_subclassing.py')
    assert os.path.exists(output_file), "The file was not created."

    with open(output_file, 'r', encoding="utf-8") as file:
        content = file.read()

    # Check for expected lines in the file
    assert "class NeuralNetwork(nn.Module):" in content, "Missing NN class definition in the generated file."
    assert f"{nn_model.name} = NeuralNetwork()" in content, "Missing NN class instantiation in the generated file."
    assert f"train_dataset = datasets.ImageFolder(\n        root=\"{nn_model.train_data.path_data}\", transform=transform)" in content, "Training data path is incorrect."
    assert f"IMAGE_SIZE = ({nn_model.train_data.image.shape[0]}, {nn_model.train_data.image.shape[1]})" in content, "Image shape is incorrect."
    assert f"train_loader = torch.utils.data.DataLoader(\n        dataset=train_dataset, batch_size={nn_model.configuration.batch_size}, " in content, "Batch size is incorrect."
    assert f"lr={nn_model.configuration.learning_rate}" in content, "Learning rate is incorrect."
    assert f"train(my_model, train_loader, criterion, optimizer, {nn_model.configuration.epochs})" in content, "Epochs is incorrect."
    assert f"metrics = {nn_model.configuration.metrics}" in content, "Metrics is incorrect."


# Test nn sequential
def test_nn_sequential(tmpdir):
    """Test nn sequential"""
    
    nn_model = nn_buml()

    # Using tmpdir to create a temporary output directory
    output_dir = tmpdir.mkdir("example")

    pytorch_model = PytorchGenerator(
        model=nn_model, output_dir=str(output_dir), generation_type="sequential"
    )
    pytorch_model.generate()

    output_file = os.path.join(str(output_dir), 'pytorch_nn_sequential.py')
    assert os.path.exists(output_file), "The file was not created."

    with open(output_file, 'r', encoding="utf-8") as file:
        content = file.read()

    # Check for expected lines in the file
    assert f"{nn_model.name} = nn.Sequential(" in content, "Missing NN sequential module in the generated file."


# What stands in for the packages, so that a script gets past its imports in an empty Python environment
STAND_INS = {
    "torch/__init__.py": "", "torch/nn/__init__.py": "Module = object", "torch/nn/functional.py": "",
    "torchvision/__init__.py": "datasets = transforms = None", "pandas/__init__.py": "",
    "sklearn/__init__.py": "", "sklearn/metrics.py": "classification_report = mean_absolute_error = None",
    "besser/__init__.py": "", "besser/generators/nn/utils_nn.py": "compute_mean_std = SamePadding = None",
}


def run_without_packages(model, generation_type, folder, missing=None, damaged=None, args=None):
    """Run the script of ``model`` without the packages of this environment (``-S``): with stand-ins for all but
    the ``missing`` package, and with a ``damaged`` one, which does not find a module of its own."""
    PytorchGenerator(model=model, output_dir=str(folder), generation_type=generation_type).generate()
    for path, content in STAND_INS.items():
        package = path.split("/")[0]
        if package != missing:
            (folder / path).parent.mkdir(parents=True, exist_ok=True)
            damage = f"import {package}.gone" if path == f"{damaged}/__init__.py" else ""
            (folder / path).write_text(f"{damage}\n{content}\n", encoding="utf-8")
    run = subprocess.run([sys.executable, "-S", *(args or [f"pytorch_nn_{generation_type}.py"])], cwd=folder,
                         env={**os.environ, "PYTHONPATH": str(folder)}, capture_output=True, text=True, check=False)
    assert run.returncode == 1
    return run.stderr


def network_with(input_format, normalize=False):
    model = nn_buml()
    if input_format is None:
        model.train_data = model.test_data = None
    else:
        model.train_data.input_format = input_format
        model.train_data.image.normalize = normalize
    return model


@pytest.mark.parametrize("input_format, normalize, missing, packages", [
    (None, False, "torch", "torch"),
    ("images", False, "torch", "torch torchvision scikit-learn"),
    ("images", False, "torchvision", "torch torchvision scikit-learn"),
    ("images", False, "sklearn", "torch torchvision scikit-learn"),
    ("images", True, "besser", "torch torchvision scikit-learn besser"),
    ("csv", False, "sklearn", "torch scikit-learn pandas"),
    ("csv", False, "pandas", "torch scikit-learn pandas"),
])
@pytest.mark.parametrize("generation_type", ["subclassing", "sequential"])
def test_missing_package_says_what_to_install(input_format, normalize, missing, packages, generation_type, tmp_path):
    error = run_without_packages(network_with(input_format, normalize), generation_type, tmp_path, missing)
    assert error == f"This script needs more packages (No module named '{missing}'): pip install {packages}\n"


@pytest.mark.parametrize("generation_type", ["subclassing", "sequential"])
def test_same_padding_needs_besser_without_training_data(generation_type, tmp_path):
    model = NN(name="my_model")
    model.add_layer(PoolingLayer(name="l1", pooling_type="max", dimension="2D", kernel_dim=[2, 2],
                                 padding_type="same"))
    error = run_without_packages(model, generation_type, tmp_path, "besser")
    assert error == "This script needs more packages (No module named 'besser'): pip install torch besser\n"


@pytest.mark.parametrize("input_format, damaged", [
    ("images", "torch"), ("images", "torchvision"), ("images", "sklearn"), ("images", "besser"), ("csv", "pandas")])
@pytest.mark.parametrize("generation_type", ["subclassing", "sequential"])
def test_damaged_package_shows_its_own_error(input_format, damaged, generation_type, tmp_path):
    """The package is installed, so pip would answer that there is nothing to do."""
    error = run_without_packages(network_with(input_format, True), generation_type, tmp_path, damaged=damaged)
    assert error.startswith("Traceback") and "pip install" not in error
    assert error.endswith(f"ModuleNotFoundError: No module named '{damaged}.gone'\n")


def test_program_that_imports_the_network_gets_the_error(tmp_path):
    """A generated backend imports the script: SystemExit would stop the whole server."""
    error = run_without_packages(network_with("images", True), "subclassing", tmp_path, "besser",
                                 args=["-c", "import pytorch_nn_subclassing"])
    assert error.endswith("ModuleNotFoundError: No module named 'besser'\n") and "pip install" not in error


if __name__ == "__main__":
    run_tests()
