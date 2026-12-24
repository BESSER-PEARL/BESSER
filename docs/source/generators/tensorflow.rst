TensorFlow Generator
====================

BESSER provides a code generator for `TensorFlow <https://www.tensorflow.org/>`_, which is a
popular open-source library for deep learning. This generator transforms
:doc:`B-UML Neural Network models <../buml_language/model_types/nn>` into TensorFlow code,
allowing you to create neural networks based on your B-UML specifications.

To use the TensorFlow generator, you need to create a ``TFGenerator`` object, provide the
:doc:`B-UML Neural Network model <../buml_language/model_types/nn>`, and use the ``generate`` 
method as follows:

.. code-block:: python
    
    from besser.generators.nn.tf.tf_code_generator import TFGenerator
    
    tf_model = TFGenerator(
        model=nn_model, output_dir="output_folder", generation_type="subclassing"
    )
    tf_model.generate()



Parameters
----------

- **model**: The neural network model.
- **output_dir**: The name of the output directory where the generated file will be placed.
- **generation_type**: The type of NN architecture. Either ``subclassing`` or ``sequential``.

The filename embeds the generation type, so a ``TFGenerator`` invoked with
``generation_type="subclassing"`` produces ``tf_nn_subclassing.py``, and
``generation_type="sequential"`` produces ``tf_nn_sequential.py``.

A network with adaptive pooling, such as AlexNet, uses the layer of Keras, which has it since 3.13. When it is not there,
the script takes the one of ``tensorflow_addons``, which works with TensorFlow 2.15 or older. With neither, it stops and
says what to install.

Every script needs ``tensorflow``, which brings Keras. A script that trains also needs ``scikit-learn`` for its metrics,
``pandas`` when the dataset is a CSV file, and ``besser`` and ``pillow`` when the images are normalized (they compute the
mean and standard deviation of the training images). When one is missing, the script stops and prints one ``pip install``
command for everything it needs. Without normalization, images are only scaled from 0..255 to 0..1, which needs neither
``besser`` nor ``pillow``.

Web Modeling Editor Support
---------------------------

Neural networks can also be designed visually in the
:doc:`BESSER Web Modeling Editor <../web_editor>` using the ``NNDiagram`` type.
The backend converts the diagram into an ``NN`` metamodel instance and passes
it to the TensorFlow generator. From the editor's **Generate** menu you can
choose between the **Subclassing** and **Sequential** variants; the diagram
is validated through ``NN.validate()`` before code is produced.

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

Output
------

The generated file ``tf_nn_<generation_type>.py`` contains:

- **Imports**: TensorFlow and supporting modules required by the generated code.
- **Network architecture**: in ``subclassing`` mode, a
  ``NeuralNetwork(tf.keras.Model)`` class with an ``__init__`` that
  instantiates the layers and a ``call`` method that chains them. In
  ``sequential`` mode, a ``tf.keras.Sequential`` definition.
- **Training and evaluation block** (emitted only when a Training Dataset is
  attached to the NN): dataset loading, loss function and optimizer setup,
  the training loop, evaluation against the test dataset, and saving the
  trained model.

The last column of a CSV dataset is read as integer class labels for ``binary`` and ``multi_class`` tasks (``0``,
``1``, ...), and as numbers for ``regression``. The cross-entropy losses use ``from_logits=True`` unless the network
ends in a ``sigmoid`` or ``softmax``. The trained model is saved as a ``.keras`` file.

The generated output for the tutorial example is shown below.

.. literalinclude:: ../../../tests/BUML/metamodel/nn/output/tutorial_example/tf_nn_subclassing.py
   :language: python
   :linenos: