"""The training half of the generated PyTorch and TensorFlow scripts: labels, loss, metrics, saving."""

import ast
import os
import random
import subprocess
import sys

import pytest

from besser.BUML.metamodel.nn import NN, Configuration, Dataset, FlattenLayer, LinearLayer, TensorOp
from besser.generators.generator_interface import InvalidIdentifierError
from besser.generators.nn.pytorch.pytorch_code_generator import PytorchGenerator
from besser.generators.nn.tf.tf_code_generator import TFGenerator

GENERATORS = {"torch": PytorchGenerator, "tensorflow": TFGenerator}
STYLES = ["subclassing", "sequential"]
TASKS = {
    "binary": ("binary_crossentropy", 1, ["accuracy", "f1-score"]),
    "multi_class": ("crossentropy", 3, ["accuracy", "recall"]),
    "regression": ("mse", 1, ["mae"]),
}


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
@pytest.mark.parametrize("task, activation", [
    ("binary", None), ("binary", "sigmoid"), ("multi_class", None), ("multi_class", "softmax"), ("regression", None),
])
def test_generated_script_trains_evaluates_and_saves(tmp_path, framework, style, task, activation):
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
    script = _generate(framework, _model(task, activation), tmp_path, style)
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
