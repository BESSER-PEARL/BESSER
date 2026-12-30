Terraform Generator
====================

`Terraform <https://developer.hashicorp.com/terraform>`_ files that create a Kubernetes cluster on Google Cloud or AWS and
start your containers in it, from a :doc:`deployment model <../buml_language/model_types/deployment>`.

What you get
------------

A folder for each cluster of the model, with the network, the cluster, the containers and their addresses, and a script that
applies them.

.. code-block:: text
    :caption: output/google_demo/cluster.tf

    resource "google_container_cluster" "default" {
        name = "demo"
        ...
        location                 = "europe-west1"

Smallest example
----------------

.. code-block:: python

    from pathlib import Path

    from besser.BUML.metamodel.deployment import (
        Application, Container, Deployment, DeploymentModel, Protocol, Provider, PublicCluster, Region, Resources, Service,
        ServiceType)
    from besser.generators.terraform import TerraformGenerator

    # The project to deploy to is copied into the Terraform files. Generating contacts no cloud.
    Path("gcp.conf").write_text('project = "my-project"\n')

    size = Resources(cpu=250, memory=256)
    app = Application(name="library", image_repo="example/library", port=8000, required_resources=size, domain_model=None)
    container = Container(name="library", application=app, resources_limit=size)
    deployment = Deployment(name="library", replicas=2, containers={container})
    service = Service(name="web", port=80, target_port=8000, type=ServiceType.lb, protocol=Protocol.http, application=app)
    cluster = PublicCluster(name="demo", services={service}, deployments={deployment}, num_nodes=3,
                            regions={Region(name="europe-west1", zones=set())}, provider=Provider.google,
                            config_file="gcp.conf")

    TerraformGenerator(DeploymentModel(name="Library", clusters={cluster})).generate()

A model can also be written as text, with the :doc:`deployment grammar <../buml_language/model_building/deployment_grammar>`.
:doc:`../examples/terraform_example` goes from a class diagram to a backend image and its cluster.

The generator is not in the editor. In a terminal: ``besser generate terraform model.py -o out``.

Options
-------

- ``deployment_model``: the deployment model. It can hold several clusters, on both providers.
- ``output_dir``: the folder to write to. Default: ``output`` in the current folder.

The rest is set in the model, for each ``PublicCluster``:

- ``config_file``: the file with the account, see `Configuration File`_. The generator class looks for a relative path in the
  current folder, the ``besser`` command beside the model file.
- ``regions``: the names of the provider, such as ``us-east1`` on Google Cloud and ``us-east-1`` on AWS. They are written as
  they are. On AWS the subnets are placed in the zones ``<region>a`` and ``<region>b``.
- ``net_config``: with ``True``, the default, the generator writes the smallest network the cluster needs, and you model none.
  With ``False`` it writes the ``networks`` and ``subnets`` of the cluster. On Google Cloud the cluster is in the first subnet
  by name and uses its pod and service ranges. On AWS all subnets are in one VPC, and a subnet is public when its range is;
  EKS needs at least two, and its nodes are in the private ones when there are any. **They must all lie in one /16
  network**, the largest that a VPC of AWS can have: ``10.0.0.0/20`` with ``10.0.16.0/20`` works, ``10.0.0.0/16`` with
  ``10.1.0.0/16`` fails at ``terraform apply``.
- ``services``: each one reaches the deployment that has its application, also when that runs several containers. A service
  of type ``lb`` or ``ingress`` gets a public address, and an ``egress`` one is reached inside the cluster only.

What it does not do
-------------------

- **Deploy.** It writes files. You run Terraform, and the provider charges you for what it creates.
- **Build or upload the images** of your containers.
- **Write files for other providers**: it skips such a cluster with a warning. A cluster on your own servers
  (``OnPremises``) in the model stops it with an error.

Apply It
--------

With Terraform installed, in the folder of the cluster:

.. code-block:: console

    terraform init
    terraform plan
    terraform apply

``plan`` shows what will be created and changes nothing. The generated ``setup.bat`` runs ``init`` and then ``apply`` **without
asking**. ``terraform destroy`` removes what was created.

Configuration File
------------------

For AWS:

.. code-block:: python

    access_key = ""  # Enter AWS IAM access key
    secret_key = ""  # Enter AWS IAM secret key

For Google Cloud:

.. code-block:: python

    project = "neon-nexus-422908"  # Your GCP project

Its lines are copied into the Terraform files, keys included: do not commit or share the generated folder. Do not set
``region`` here, it comes from the model.

Generated Folder Structure
--------------------------

One folder for each cluster, named ``<provider>_<cluster>``. For a cluster ``my-cluster`` on AWS:

::

    aws_my-cluster/
    ├── eks.tf
    ├── iam-oidc.tf
    ├── igw.tf
    ├── nat.tf
    ├── nodes.tf
    ├── provider.tf
    ├── routes.tf
    ├── setup.bat
    ├── subnets.tf
    └── vpc.tf

On Google Cloud:

::

    google_my-cluster/
    ├── api.tf
    ├── app.tf
    ├── cluster.tf
    ├── setup.bat
    └── version.tf

Trace Links
-----------

After ``generate()``, ``generator.traced_files`` maps each file written (``<provider>_<cluster>/<file>``) to what
it was rendered from: the cluster is recorded as the source of every file, and the ``cluster.tf``, ``app.tf`` and
``eks.tf`` files also list the line ranges rendered from each deployment (``deployment``), container
(``container``, Google only), service (``service``), ingress (``ingress``, AWS only), network (``network``) and
subnetwork (``subnetwork``) that has an ``id``. Elements without an ``id`` are rendered untraced, and recording
the trace does not change the generated files. The deployment model of this generator is built in Python: the web
editor does not produce it, so its elements carry no ids unless you set them. See :doc:`traceable_generator`.
