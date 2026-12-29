import logging
import os
from besser.BUML.metamodel.deployment import DeploymentModel, IPRangeType, ServiceType, Protocol
from besser.generators import GeneratorInterface
from besser.utilities.generation_trace import trace_source, traced_environment
from besser.utilities.template_escaping import register_escaping_filters

logger = logging.getLogger(__name__)

class TerraformGenerator(GeneratorInterface):
    """
    TerraformGenerator is a class that implements the GeneratorInterface and is responsible for generating
    the Terraform models code based on the input B-UML model.

    Args:
        deployment_model (DeploymentModel): The deployment model containing multiple public clusters.
        output_dir (str, optional): The output directory where the generated code will be saved. Defaults to None.

    Attributes:
        traced_files (dict[str, FileTrace]): After ``generate()``, each file written (``<provider>_<cluster>/<file>``)
            with its cluster as source, and the lines rendered from each deployment, container, service, ingress,
            network and subnetwork that has an ``id``.
    """

    def __init__(self, deployment_model: DeploymentModel, output_dir: str = None):
        super().__init__(deployment_model, output_dir)
        self.deployment_model = deployment_model
        self.env = self.setup_environment()

    def setup_environment(self):
        """
        Sets up the Jinja2 environment and adds custom filters.
        """
        templates_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")
        env = traced_environment(templates_path, trim_blocks=True, lstrip_blocks=True)
        env.filters['class_name'] = self.get_class_name
        env.filters['to_str'] = self.convert_type
        env.filters['set_dict_item'] = self.set_dict_item
        register_escaping_filters(env)
        return env

    @staticmethod
    def get_class_name(value):
        """
        Custom filter to get the class name of an object.
        """
        return value.__class__.__name__

    @staticmethod
    def set_dict_item(dictionary, key, value):
        dictionary[key] = f"default-{value}"
        return ''

    @staticmethod
    def convert_type(value):
        """
        Converts the input value to its underlying value if it is an instance of an enum class,
        otherwise converts it to a string.

        Args:
            value: The value to convert, which can be of any type including enum instances.

        Returns:
            The underlying value if an enum instance, or the string representation of the value.
        """
        if isinstance(value, (IPRangeType, ServiceType, Protocol)):
            return value.value
        return str(value)

    @staticmethod
    def address_service(services):
        """The number, in the generated code, of the service with the address of the cluster: the first by name that has
        the ingress, else the first load balancer."""
        ordered = sorted(services, key=lambda service: service.name)
        return next((number for type_ in (ServiceType.ingress, ServiceType.lb)
                     for number, service in enumerate(ordered, 1) if service.type is type_), 1)

    def generate(self):
        """
        Generates Terraform code based on the provided B-UML model and saves it to the specified output directory.
        If the output directory is not specified, the generated code will be stored in the <current directory>/output
        folder.

        Returns:
            None, but stores the generated code as files with specified names.
        """
        output_base_dir = self.build_generation_dir()

        for public_cluster in self.deployment_model.clusters:
            # Dictionary mapping template file names to output file names
            template_to_file_map = self.get_template_to_file_map(public_cluster.provider.value)

            if not template_to_file_map:
                logger.warning("Unsupported provider '%s' for cluster '%s'; skipping it.",
                               public_cluster.provider.value, public_cluster.name)
                continue

            try:
                # Read the configuration file .conf line by line
                with open(public_cluster.config_file, 'r', encoding='utf-8-sig') as file:
                    config_lines = file.readlines()
            except OSError as e:
                logger.error("Error reading configuration file %s: %s", public_cluster.config_file, e)
                continue

            # Create a directory path with the provider and cluster name
            cluster_dir = os.path.join(output_base_dir,
                                       f"{public_cluster.provider.value.lower()}_{public_cluster.name}")
            os.makedirs(cluster_dir, exist_ok=True)

            for template_name, output_file_name in template_to_file_map.items():
                file_path = os.path.join(cluster_dir, output_file_name)
                try:
                    template = self.env.get_template(template_name)
                except Exception:
                    logger.exception("Error loading template %s", template_name)
                    raise

                rendered = template.render(public_cluster=public_cluster, config_lines=config_lines,
                                           address_service=self.address_service(public_cluster.services))
                try:
                    self._write_traced(os.path.relpath(file_path, output_base_dir), rendered,
                                       trace_source(public_cluster, f"{template_name}#cluster"),
                                       output_dir=output_base_dir)
                except OSError:
                    logger.exception("Error writing to file %s", file_path)
                    raise
                logger.info("Code generated in the location: %s", file_path)

    @staticmethod
    def get_template_to_file_map(provider):
        """
        Returns the template to file map based on the provider.

        Args:
            provider (str): The cloud provider (e.g., 'Google', 'AWS').

        Returns:
            dict: Mapping of template file names to output file names.
        """
        if provider == 'Google':
            return {
                'gcp/version.tf.j2': 'version.tf',
                'gcp/cluster.tf.j2': 'cluster.tf',
                'gcp/app.tf.j2': 'app.tf',
                'gcp/api.tf.j2': 'api.tf',
                'gcp/setup.bat.j2': 'setup.bat'
            }
        elif provider == 'AWS':
            return {
                'aws/eks.tf.j2': 'eks.tf',
                'aws/iam-oidc.tf.j2': 'iam-oidc.tf',
                'aws/provider.tf.j2': 'provider.tf',
                'aws/igw.tf.j2': 'igw.tf',
                'aws/nat.tf.j2': 'nat.tf',
                'aws/routes.tf.j2': 'routes.tf',
                'aws/vpc.tf.j2': 'vpc.tf',
                'aws/nodes.tf.j2': 'nodes.tf',
                'aws/subnets.tf.j2': 'subnets.tf',
                'aws/setup.bat.j2': 'setup.bat'
            }
        else:
            return None
