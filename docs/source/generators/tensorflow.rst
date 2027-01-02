TensorFlow Generator
====================

A `TensorFlow <https://www.tensorflow.org/>`_ script for a :doc:`neural network model <../buml_language/model_types/nn>`.

What you get
------------

One file with the network. When the model has a training dataset, it also loads the data, trains, evaluates and saves the
network.

.. code-block:: python
    :caption: output/tf_nn_subclassing.py

    class NeuralNetwork(tf.keras.Model):
        def __init__(self):
            super().__init__()
            self.hidden = layers.Dense(units=16, use_bias=True, activation='relu')
            self.output = layers.Dense(units=3, use_bias=True)

Smallest example
----------------

.. code-block:: python

    from besser.BUML.metamodel.nn import LinearLayer, NN
    from besser.generators.nn.tf.tf_code_generator import TFGenerator

    nn_model = NN(name="classifier")
    nn_model.add_layer(LinearLayer(name="hidden", in_features=4, out_features=16, actv_func="relu"))
    nn_model.add_layer(LinearLayer(name="output", in_features=16, out_features=3))

    TFGenerator(nn_model).generate()

In the editor, open an NN diagram and choose **Generate > TensorFlow > Subclassing** or **Sequential**. In a terminal:
``besser generate tensorflow model.py -o out``.

Options
-------

- ``model``: the network.
- ``output_dir``: the folder to write to. Default: ``output`` in the current folder.
- ``generation_type``: ``subclassing`` (default), a class with a forward pass, or ``sequential``, a list of layers. The name of
  the file ends with it: ``tf_nn_sequential.py``.

What it does not do
-------------------

- **Train without a dataset.** The script trains and evaluates when the model has a training dataset; without one it holds the
  network only.

What the script needs
---------------------

A network with adaptive pooling, such as AlexNet, uses the layer of Keras, which has it since 3.13. When it is not there,
the script takes the one of ``tensorflow_addons``, which works with TensorFlow 2.15 or older. With neither, it stops and
says what to install.

Every script needs ``tensorflow``, which brings Keras. A script that trains also needs ``scikit-learn`` for its metrics,
``pandas`` when the dataset is a CSV file, and ``besser`` and ``pillow`` when the images are normalized (they compute the
mean and standard deviation of the training images). When one is missing, the script stops and prints one ``pip install``
command for everything it needs. Without normalization, images are only scaled from 0..255 to 0..1, which needs neither
``besser`` nor ``pillow``.

The last column of a CSV dataset is read as integer class labels for ``binary`` and ``multi_class`` tasks (``0``,
``1``, ...), and as numbers for ``regression``. The cross-entropy losses use ``from_logits=True`` unless the network
ends in a ``sigmoid`` or ``softmax``. The trained model is saved as a ``.keras`` file.

A larger script, with training, for the tutorial example:

.. literalinclude:: ../../../tests/BUML/metamodel/nn/output/tutorial_example/tf_nn_subclassing.py
   :language: python

Trace Links
-----------

After ``generate()``, ``generator.traced_files["tf_nn_subclassing.py"]`` names the network as the source of the file and lists
the line ranges rendered from each element that has an ``id``: a layer's definition (``layer``) and its call in the
forward pass (``layer_forward``, the call of its activation included), a tensor operation (``tensorop``), a
sub-network's definition (``sub_nn``, its layers inside it) and call (``sub_nn_forward``), and the dataset loading
function (``train_dataset`` and ``test_dataset``, both over ``prepare_datasets``). The lines are those of the final
file: the clean-up of blank lines runs on the text without the trace markers and the ranges are moved to the lines it
keeps, so the generated code is the same with or without ids. The web editor's neural network processor gives each
layer, tensor operation, network (container) and dataset its editor element id, so a network drawn there is traced
by element. The ``Configuration`` (loss, optimizer, epochs) has no ``id`` in the metamodel, and the layer added to turn
an activation or a permutation into a call has no region of its own. See :doc:`traceable_generator`.
