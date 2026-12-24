Pytorch Generator
=================

A code generator for `PyTorch <https://pytorch.org/>`_ is also provided by BESSER. PyTorch
is an open-source machine learning framework developed by Meta (Facebook) that is widely used for
deep learning. Our Generator transforms
:doc:`B-UML Neural Network models <../buml_language/model_types/nn>` into PyTorch code,
allowing you to create neural networks based on your B-UML specifications.

To use the PyTorch generator, you need to create a ``PytorchGenerator`` object, provide the
:doc:`B-UML Neural Network model <../buml_language/model_types/nn>`, and use the ``generate`` 
method as follows:

.. code-block:: python
    
    from besser.generators.nn.pytorch.pytorch_code_generator import PytorchGenerator
    
    pytorch_model = PytorchGenerator(
        model=nn_model, output_dir="output_folder", generation_type="subclassing"
    )
    pytorch_model.generate()


Parameters
----------

- **model**: The neural network model.
- **output_dir**: The name of the output directory where the generated file will be placed.
- **generation_type**: The type of NN architecture. Either ``subclassing`` or ``sequential``.
- **channel_last**: When ``True``, PyTorch convolutional layers permute their
  input and output to match the TensorFlow channel-last convention. Default
  ``False``.

The filename embeds the generation type, so a ``PytorchGenerator`` invoked with
``generation_type="subclassing"`` produces ``pytorch_nn_subclassing.py``, and
``generation_type="sequential"`` produces ``pytorch_nn_sequential.py``.

To forecast a time series with the network (windows over the series, seeded training,
prediction and a backtest), use the :doc:`Time-Series Forecaster Generator <forecaster>`, which
writes the network with the same templates.

Web Modeling Editor Support
---------------------------

Neural networks can also be designed visually in the
:doc:`BESSER Web Modeling Editor <../web_editor>` using the ``NNDiagram`` type.
The backend converts the diagram into an ``NN`` metamodel instance and passes
it to the PyTorch generator. From the editor's **Generate** menu you can choose
between the **Subclassing** and **Sequential** variants; the diagram is
validated through ``NN.validate()`` before code is produced.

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

Output
------

The generated file ``pytorch_nn_<generation_type>.py`` contains:

- **Imports**: PyTorch and supporting modules required by the generated code.
- **Network architecture**: in ``subclassing`` mode, a
  ``NeuralNetwork(nn.Module)`` class with an ``__init__`` that instantiates
  the layers and a ``forward`` method that chains them. In ``sequential``
  mode, an ``nn.Sequential`` definition.
- **Training and evaluation block** (emitted only when a Training Dataset is
  attached to the NN): dataset loading, loss function and optimizer setup,
  the training loop, evaluation against the test dataset, and saving the
  trained model.

Loss, labels and padding
~~~~~~~~~~~~~~~~~~~~~~~~

- The last column of a CSV dataset is read as integer class labels for ``binary`` and ``multi_class`` tasks
  (``0``, ``1``, ...), and as numbers for ``regression``.
- The loss follows the output layer. ``binary_crossentropy`` gives ``nn.BCELoss`` after a ``sigmoid`` or ``softmax``
  and ``nn.BCEWithLogitsLoss`` otherwise; ``crossentropy`` gives ``nn.CrossEntropyLoss``, or the negative log
  likelihood of the probabilities when the network ends in a ``softmax``.
- ``padding_type='same'`` gives the output size TensorFlow gives, ``ceil(size / stride)``. A convolution with stride 1
  uses PyTorch's own ``padding='same'``; other convolutions and the pooling layers are wrapped in
  ``SamePadding``, which the script imports from ``besser.generators.nn.utils_nn``. A ``padding_amount`` other than 0
  is used instead of ``padding_type``.

The generated output for the tutorial example is shown below.

.. literalinclude:: ../../../tests/BUML/metamodel/nn/output/tutorial_example/pytorch_nn_subclassing.py
   :language: python
   :linenos: