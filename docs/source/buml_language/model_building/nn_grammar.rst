Grammar for NN
=============================

Neural networks (NNs) can be described using various notations.
we have designed a textual notation for their definition, supported by a grammar we
developed to instantiate the concepts of the metamodel.

The textual example below is a network that classifies the images of the CIFAR-10 dataset.
The model definition begins by specifying the NN’s name (tutorial_example).
Next, the layers are defined: three 2D Convolutional layers (l1, l3 and l5) with a Pooling layer after each of the
first two (l2 and l4), a Flatten layer (l6) and two Linear layers (l7 and l8). Then,
the modules definition specifies the order of the layers.
Finally, hyperparameters are defined, such as the “adam” optimiser, and the data to train and test with.

.. literalinclude:: ../../../../tests/BUML/metamodel/nn/txt_notation/tutorial_example.txt
   :language: console

``config``, ``TrainingDataset`` and ``TestDataset`` can be left out, in this order; each one that is there needs all its
lines. Without them the B-UML model gets default values, with ``path_to_data`` as the path of the data. ``labels`` takes
two or three labels. The generated PyTorch and TensorFlow scripts do not read them: the classes of an image dataset are
the folders in its path.

Save this model as a textual file, e.g. ``nn_model.txt``.

Then, load and process the model using our grammar and apply the transformation to obtain the B-UML based model.

.. code-block:: python

    # Import methods and classes
    from besser.BUML.notations.nn import buml_neural_network

    # Textual model to B-UML model
    nn_buml_model, train_data, test_data = buml_neural_network("nn_model.txt")

``nn_buml_model`` is the BUML model containing the neural network specification, with its two datasets
``train_data`` and ``test_data``. What the grammar cannot read, a module that is defined but not listed under ``modules``,
and one that is listed but not defined are left out, each with a warning in the log.
