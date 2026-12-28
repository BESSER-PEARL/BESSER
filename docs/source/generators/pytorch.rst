PyTorch Generator
=================

A `PyTorch <https://pytorch.org/>`_ script for a :doc:`neural network model <../buml_language/model_types/nn>`.

What you get
------------

One file with the network. When the model has a training dataset, it also loads the data, trains, evaluates and saves the
network.

.. code-block:: python
    :caption: output/pytorch_nn_subclassing.py

    class NeuralNetwork(nn.Module):
        def __init__(self):
            super().__init__()
            self.hidden = nn.Linear(in_features=4, out_features=16, bias=True)
            self.actv_func_relu = nn.ReLU()
            self.output = nn.Linear(in_features=16, out_features=3, bias=True)

Smallest example
----------------

.. code-block:: python

    from besser.BUML.metamodel.nn import LinearLayer, NN
    from besser.generators.nn.pytorch.pytorch_code_generator import PytorchGenerator

    nn_model = NN(name="classifier")
    nn_model.add_layer(LinearLayer(name="hidden", in_features=4, out_features=16, actv_func="relu"))
    nn_model.add_layer(LinearLayer(name="output", in_features=16, out_features=3))

    PytorchGenerator(nn_model).generate()

In the editor, open an NN diagram and choose **Generate > PyTorch > Subclassing** or **Sequential**. In a terminal:
``besser generate pytorch model.py -o out``.

Options
-------

- ``model``: the network.
- ``output_dir``: the folder to write to. Default: ``output`` in the current folder.
- ``generation_type``: ``subclassing`` (default), a class with a forward pass, or ``sequential``, a list of layers. The name of
  the file ends with it: ``pytorch_nn_sequential.py``.
- ``channel_last``: let convolutions take and give the channels last, as TensorFlow does. Default: ``False``.

What it does not do
-------------------

- **Train without a dataset.** The script trains and evaluates when the model has a training dataset; without one it holds the
  network only.
- **Forecast a time series.** The :doc:`forecaster` writes the same network with what a forecast needs.

Loss, labels and padding
------------------------

- The last column of a CSV dataset is read as integer class labels for ``binary`` and ``multi_class`` tasks
  (``0``, ``1``, ...), and as numbers for ``regression``.
- The loss follows the output layer. ``binary_crossentropy`` gives ``nn.BCELoss`` after a ``sigmoid`` or ``softmax``
  and ``nn.BCEWithLogitsLoss`` otherwise; ``crossentropy`` gives ``nn.CrossEntropyLoss``, or the negative log
  likelihood of the probabilities when the network ends in a ``softmax``.
- ``padding_type='same'`` gives the output size TensorFlow gives, ``ceil(size / stride)``. A convolution with stride 1
  uses PyTorch's own ``padding='same'``; other convolutions and the pooling layers are wrapped in
  ``SamePadding``, which the script imports from ``besser.generators.nn.utils_nn``. A ``padding_amount`` other than 0
  is used instead of ``padding_type``.

A larger script, with training, for the tutorial example:

.. literalinclude:: ../../../tests/BUML/metamodel/nn/output/tutorial_example/pytorch_nn_subclassing.py
   :language: python

Trace Links
-----------

After ``generate()``, ``generator.traced_files["pytorch_nn_subclassing.py"]`` names the network as the source of the file and lists
the line ranges rendered from each element that has an ``id``: a layer's definition (``layer``) and its call in the
forward pass (``layer_forward``, the call of its activation included), a tensor operation (``tensorop``), a
sub-network's definition (``sub_nn``, its layers inside it) and call (``sub_nn_forward``), and the dataset loading
function (``train_dataset`` and ``test_dataset``, both over ``prepare_datasets``). The lines are those of the final
file: the clean-up of blank lines runs on the text without the trace markers and the ranges are moved to the lines it
keeps, so the generated code is the same with or without ids. The web editor's neural network processor gives each
layer, tensor operation, network (container) and dataset its editor element id, so a network drawn there is traced
by element. The ``Configuration`` (loss, optimizer, epochs) has no ``id`` in the metamodel, and the layer added to turn
an activation or a permutation into a call has no region of its own. See :doc:`traceable_generator`.
