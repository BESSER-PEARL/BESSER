"""The training half of the generated PyTorch and TensorFlow scripts: labels, loss, metrics, saving."""

import ast
import os
import random
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from besser.BUML.metamodel.nn import NN, Configuration, Dataset, DropoutLayer, FlattenLayer, LinearLayer, TensorOp
from besser.BUML.notations.nn import buml_neural_network
from besser.generators.generator_interface import InvalidIdentifierError
from besser.generators.nn.pytorch.pytorch_code_generator import PytorchGenerator
from besser.generators.nn.tf.tf_code_generator import TFGenerator
from besser.generators.nn.utils_nn import compute_mean_std

GENERATORS = {"torch": PytorchGenerator, "tensorflow": TFGenerator}
STYLES = ["subclassing", "sequential"]
TASKS = {
    "binary": ("binary_crossentropy", 1, ["accuracy", "f1-score"]),
    "multi_class": ("crossentropy", 3, ["accuracy", "recall"]),
    "regression": ("mse", 1, ["mae"]),
}
# What a network can end in after its last LinearLayer
LAST = {"dropout": DropoutLayer("drop", rate=0.1), "flatten": FlattenLayer("flat"),
        "reshape": TensorOp("rows", tns_type="reshape", reshape_dim=[-1, 3])}


def _model(task, activation=None, path="train.csv", last=None) -> NN:
    loss, outputs, metrics = TASKS[task]
    model = NN("net")
    model.add_layer(LinearLayer("l1", in_features=4, out_features=8, actv_func="relu"))
    model.add_layer(LinearLayer("l2", in_features=8, out_features=outputs, actv_func=activation))
    if last is not None:
        model.add_layer(last) if not isinstance(last, TensorOp) else model.add_tensor_op(last)
    model.add_configuration(Configuration(batch_size=16, epochs=1, learning_rate=0.01, optimizer="adam",
                                          loss_function=loss, metrics=metrics))
    model.add_train_data(Dataset("train", path_data=path, task_type=task, input_format="csv"))
    model.add_test_data(Dataset("test", path_data=path))
    return model


def _generate(framework, model, out, style="subclassing") -> str:
    generator = GENERATORS[framework](model=model, output_dir=str(out), generation_type=style)
    generator.generate()
    name = next(name for name in os.listdir(out) if name.endswith(f"_{style}.py"))
    return os.path.join(str(out), name)


def _code(*args, **kwargs) -> str:
    with open(_generate(*args, **kwargs), encoding="utf-8") as f:
        return f.read()


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("framework", GENERATORS)
@pytest.mark.parametrize("task, activation, last", [
    ("binary", None, None), ("binary", "sigmoid", None), ("multi_class", None, None), ("multi_class", "softmax", None),
    ("regression", None, None), ("binary", None, "dropout"), ("multi_class", None, "flatten"),
    ("regression", None, "dropout"),
])
def test_generated_script_trains_evaluates_and_saves(tmp_path, framework, style, task, activation, last):
    """No classifier finished: PyTorch refused float class labels in the cross-entropy loss, a last batch
    of one row changed shape, the binary report had '1.0' and not '1', the accuracy metric was read per
    class, and Keras 3 refused to save without a file extension."""
    pytest.importorskip(framework)
    pytest.importorskip("sklearn")
    pytest.importorskip("pandas")
    random.seed(3)
    with open(tmp_path / "train.csv", "w", encoding="utf-8") as f:
        f.write("a,b,c,d,y\n")
        for row in range(33):  # batches of 16, 16 and 1
            label = random.random() if task == "regression" else row % TASKS[task][1] if task == "multi_class" else row % 2
            f.write(",".join(str(random.random()) for _ in range(4)) + f",{label}\n")
    script = _generate(framework, _model(task, activation, last=LAST.get(last)), tmp_path, style)
    run = subprocess.run([sys.executable, script], cwd=tmp_path, capture_output=True, text=True, timeout=300,
                         env={**os.environ, "PYTHONPATH": os.getcwd(), "PYTHONIOENCODING": "utf-8"}, check=False)
    assert run.returncode == 0, run.stderr[-2000:]
    assert ("Accuracy: " in run.stdout) == (task != "regression")
    assert [name for name in os.listdir(tmp_path) if name.endswith((".pth", ".keras"))]


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("task, activation, criterion, threshold", [
    ("binary", "sigmoid", "nn.BCELoss()", "> 0.5"),
    ("binary", None, "nn.BCEWithLogitsLoss()", "> 0)"),
    ("multi_class", None, "nn.CrossEntropyLoss()", None),
    ("multi_class", "softmax",
     "lambda outputs, labels: F.nll_loss(torch.log(outputs.clamp_min(1e-7)), labels)", None),
])
def test_pytorch_loss_matches_the_output_layer(tmp_path, style, task, activation, criterion, threshold):
    """BCELoss was used on raw scores, which it refuses, and CrossEntropyLoss after a softmax, which it
    applies a second time."""
    code = _code("torch", _model(task, activation), tmp_path, style)
    assert f"    criterion = {criterion}\n" in code
    assert 'astype("int64")' in code
    assert ".squeeze()" not in code
    if threshold:
        assert f"(outputs.numpy() {threshold}" in code


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("task, activation, criterion", [
    ("binary", "sigmoid", "BinaryCrossentropy()"),
    ("binary", None, "BinaryCrossentropy(from_logits=True)"),
    ("multi_class", "softmax", "CategoricalCrossentropy()"),
    ("multi_class", None, "CategoricalCrossentropy(from_logits=True)"),
])
def test_tensorflow_loss_matches_the_output_layer(tmp_path, style, task, activation, criterion):
    """The flag was the text of a macro, "False" included, so from_logits=True was always written."""
    code = _code("tensorflow", _model(task, activation), tmp_path, style)
    assert f"    criterion = tf.keras.losses.{criterion}\n" in code
    assert 'astype("int64")' in code
    assert ".keras\")" in code
    if task == "binary":
        assert ("> 0.5)" in code) == (activation == "sigmoid")


@pytest.mark.parametrize("last", [
    FlattenLayer("flat"), TensorOp("op_1", tns_type="reshape", reshape_dim=[-1, 1]),
])
def test_loss_looks_through_operations_that_only_change_the_shape(tmp_path, last):
    """A network that ends in a tensor operation has no layer to read the activation from."""
    assert "nn.BCELoss()" in _code("torch", _model("binary", "sigmoid", last=last), tmp_path)


@pytest.mark.parametrize("framework", GENERATORS)
@pytest.mark.parametrize("path", [
    r"C:\Users\me\train.csv", r"C:\data\new\train.csv", 'x"+CANARY+"', "it's/données.csv", "data/train.csv",
])
def test_dataset_path_stays_the_path(tmp_path, framework, path):
    """The path was written as is between quotes: ``C:\\Users`` did not parse, ``C:\\data\\new`` got a line
    break, and a quote in the path let the rest of it run as code."""
    code = _code(framework, _model("regression", path=path), tmp_path)
    calls = [node for node in ast.walk(ast.parse(code))
             if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "load_dataset"]
    assert [ast.literal_eval(call.args[0]) for call in calls] == [path, path]


@pytest.mark.parametrize("framework", GENERATORS)
def test_activation_function_cannot_be_code(tmp_path, framework):
    """An activation outside the known list is written as it is, so an imported model could carry code
    into the script: ``get_activation_function(1);CANARY(1)``."""
    model = NN("net")
    model.add_layer(LinearLayer("l1", in_features=4, out_features=8, actv_func="1);CANARY(1"))
    with pytest.raises(InvalidIdentifierError, match="of layer 'l1' is not an activation function"):
        _generate(framework, model, tmp_path)


def _images(folder, blue, classes=2):
    """Four random images of 8x8 pixels per class, their blue channel with the one value ``blue``."""
    np = pytest.importorskip("numpy")
    image = pytest.importorskip("PIL.Image")
    values = np.random.default_rng(3)
    pixels = values.integers(0, 256, (classes, 4, 8, 8, 3), dtype=np.uint8)
    if blue is not None:
        pixels[..., 2] = blue
    for index in range(classes):
        (folder / f"class{index}").mkdir(parents=True)
        for number in range(4):
            image.fromarray(pixels[index, number]).save(folder / f"class{index}" / f"{number}.png")
    return pixels


@pytest.mark.parametrize("blue", [0, 100, 255, None])
def test_channel_with_one_value_has_std_1(tmp_path, blue):
    """Its std was 0, or a rounding error for a value such as 100, and the images are divided by it."""
    np = pytest.importorskip("numpy")
    pixels = _images(tmp_path, blue, classes=1).reshape(-1, 3).astype(np.float32) / 255
    scale, mean, std = compute_mean_std(str(tmp_path), target_size=(8, 8))
    assert scale and mean == pytest.approx(pixels.mean(axis=0), abs=1e-6)
    assert std[:2] == pytest.approx(pixels[:, :2].std(axis=0), abs=1e-6)
    assert std[2] == (pytest.approx(pixels[:, 2].std(), abs=1e-6) if blue is None else 1)


TEXT_NETWORK = """net:
    layers:
        - f1:
            type=Flatten
        - out:
            type=Linear
            in_features=256
            out_features=2
    sub_nn:
        - features:
          layers:
            - f1:
                type=Conv2D
                actv_func=relu
                in_channels=3
                out_channels=4
                kernel_dim=[3, 3]
                padding_amount=1
    modules:
        - features
        - f1
        - out
    config:
        batch_size=8
        epochs=1
        learning_rate=0.01
        optimiser="adam"
        metrics=["accuracy"]
        loss_function=crossentropy
        weight_decay=0.0
        momentum=0.0
TrainingDataset:
    name=train_data
    path_data="images"
    task_type=multi_class
    input_format=images
    image=[8, 8, 3]
    labels={(col="label", label="a"), (col="label", label="b")}
TestDataset:
    name=test_data
    path_data="images"
"""


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("framework", GENERATORS)
def test_network_from_text_trains_on_images_with_a_constant_channel(tmp_path, framework, style):
    """Two layers are called ``f1``, as in vgg16.txt, and the blue channel made the loss nan in TensorFlow and
    stopped the PyTorch script."""
    for package in (framework, "sklearn", *(["torchvision"] if framework == "torch" else [])):
        pytest.importorskip(package)
    _images(tmp_path / "images", blue=0)
    (tmp_path / "net.txt").write_text(TEXT_NETWORK, encoding="utf-8")
    model, train_data, _ = buml_neural_network(str(tmp_path / "net.txt"), str(tmp_path / "buml"))
    train_data.image.normalize = True
    script = _generate(framework, model, tmp_path, style)
    run = subprocess.run([sys.executable, script], cwd=tmp_path, capture_output=True, text=True, timeout=300,
                         env={**os.environ, "PYTHONPATH": os.getcwd(), "PYTHONIOENCODING": "utf-8"}, check=False)
    assert run.returncode == 0, run.stderr[-2000:]
    assert "Test Loss: " in run.stdout and "nan" not in run.stdout


NETWORKS = Path(__file__).resolve().parents[2] / "BUML" / "metamodel" / "nn"


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("framework", GENERATORS)
def test_the_tutorial_as_text_trains_and_evaluates(tmp_path, framework, style):
    """The script looked for two classes of 224x224 images in ``path_to_data`` and stopped at the first batch."""
    for package in (framework, "sklearn", *(["torchvision"] if framework == "torch" else [])):
        pytest.importorskip(package)
    for part in ("train", "test"):
        _images(tmp_path / "dataset" / "cifar10" / part, blue=None, classes=10)
    model, _, _ = buml_neural_network(str(NETWORKS / "txt_notation" / "tutorial_example.txt"), str(tmp_path / "buml"))
    script = _generate(framework, model, tmp_path, style)
    run = subprocess.run([sys.executable, script], cwd=tmp_path, capture_output=True, text=True, timeout=300,
                         env={**os.environ, "PYTHONPATH": os.getcwd(), "PYTHONIOENCODING": "utf-8"}, check=False)
    assert run.returncode == 0, run.stderr[-2000:]
    assert "Average F1-score: " in run.stdout


@pytest.mark.parametrize("source", ["python", "text"])
@pytest.mark.parametrize("framework, style", [
    ("torch", "subclassing"), ("tensorflow", "subclassing"), ("tensorflow", "sequential")])
def test_one_batch_runs_through_the_lstm_example(tmp_path, monkeypatch, framework, style, source):
    package = pytest.importorskip(framework)
    pytest.importorskip("sklearn")
    if framework == "torch" and source == "text":
        pytest.importorskip("torchvision")
    script = _generate(framework, _lstm(source, tmp_path, monkeypatch), tmp_path / "out", style)
    names = runpy.run_path(script, run_name="generated")
    words = [[1, 5, 9999, 0], [7, 7, 2, 3]]
    if framework == "torch":
        output = names["NeuralNetwork"]()(package.tensor(words))
    else:
        network = names["NeuralNetwork"]() if style == "subclassing" else next(
            value for value in names.values() if isinstance(value, package.keras.Sequential))
        output = network(package.constant(words))
    assert tuple(output.shape) == (2, 2)


@pytest.mark.parametrize("source", ["python", "text"])
def test_the_lstm_example_in_sequential_pytorch_says_to_use_subclassing(tmp_path, monkeypatch, source):
    with pytest.raises(ValueError, match="does not support recurrent layer 'l2': .* Use subclassing mode instead"):
        _generate("torch", _lstm(source, tmp_path, monkeypatch), tmp_path / "out", "sequential")


def _lstm(source, tmp_path, monkeypatch) -> NN:
    monkeypatch.chdir(tmp_path)  # lstm.py writes its scripts to the current folder
    if source == "python":
        return runpy.run_path(str(NETWORKS / "lstm.py"))["lstm_model"]
    return buml_neural_network(str(NETWORKS / "txt_notation" / "lstm.txt"), str(tmp_path / "buml"))[0]


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("last, depth", [
    (None, "num_classes"), *((name, "outputs.shape[-1]") for name in LAST)])
def test_tf_labels_have_the_classes_of_the_output_whatever_the_last_module_is(tmp_path, style, last, depth):
    """The generator stopped with a template error unless the last module was a LinearLayer or a sub-network."""
    code = _code("tensorflow", _model("multi_class", last=LAST.get(last)), tmp_path, style)
    ast.parse(code)
    assert code.count(f"tf.one_hot(labels, depth={depth})") == 2
