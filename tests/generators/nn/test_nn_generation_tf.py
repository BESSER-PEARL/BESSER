import os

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


@pytest.mark.parametrize("pooling_type, layer", [
    ("adaptive_average", "AdaptiveAveragePooling2D"), ("adaptive_max", "AdaptiveMaxPooling2D")])
@pytest.mark.parametrize("generation_type", ["subclassing", "sequential"])
def test_adaptive_pooling_is_a_layer_of_keras(pooling_type, layer, generation_type, tmp_path):
    """AlexNet and VGG16 imported ``tensorflow_addons``, which has no package for Python 3.12."""
    model = NN(name="my_model")
    model.add_layer(PoolingLayer(name="p1", pooling_type=pooling_type, dimension="2D", output_dim=[6, 6]))
    model.add_layer(FlattenLayer(name="f1"))
    TFGenerator(model=model, output_dir=str(tmp_path), generation_type=generation_type).generate()

    code = (tmp_path / f"tf_nn_{generation_type}.py").read_text(encoding="utf-8")
    compile(code, "tf_nn.py", "exec")
    assert f"layers.{layer}(output_size=(6, 6))" in code
    assert "tfa" not in code and "tensorflow_addons" not in code
    assert "\nfrom keras import layers  # adaptive pooling needs Keras 3.13 or later\n" in code


if __name__ == "__main__":
    run_tests()
