Deployment architecture model
=============================

This type of models enables the specification of the deployment architecture of your application, including the description of the infrastructure 
(such as clusters, services, and nodes) and the deployment of your application using software containers. Additionally, it allows for modeling both
On-premises and multi-cloud environments for your deployments.

.. image:: ../../img/deployment_mm.png
  :width: 800
  :alt: Deployment metamodel
  :align: center

.. note::

  The classes highlighted in green originate from the :doc:`structural metamodel <structural>`.

The names of ``Region`` and ``Zone`` are the cloud provider's identifiers (``us-east1``, ``eu-west-1a``), so unlike
other model elements they may contain hyphens.

Supported notations
-------------------

To create a structural model, you can use the following notation:

* :doc:`Coding in Python Using the B-UML python library <../model_building/buml_core>`
* :doc:`Grammar for deployment architecture model <../model_building/deployment_grammar>`