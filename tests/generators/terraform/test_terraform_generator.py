import os
import re
import tempfile
import pytest
from besser.BUML.metamodel.structural import (
    DomainModel, Class, Property, StringType
)
from besser.BUML.metamodel.deployment import (
    DeploymentModel, PublicCluster, Deployment, Service, Container, IPRange, IPRangeType, Network, Subnetwork,
    Application, Resources, Region, Zone, ServiceType, Protocol, Provider
)
from besser.generators.terraform import TerraformGenerator


@pytest.fixture
def deployment_model(tmpdir):
    """Create a minimal deployment model with a GCP public cluster."""
    # Create a simple domain model
    name_prop = Property(name="name", type=StringType)
    app_class = Class(name="App", attributes={name_prop})
    domain_model = DomainModel(name="TestDomain", types={app_class}, associations=set())

    # Create application
    resources = Resources(cpu=1, memory=512)
    app = Application(
        name="test_app",
        image_repo="gcr.io/test/app",
        port=8080,
        required_resources=resources,
        domain_model=domain_model,
    )

    # Create container and deployment
    container = Container(name="app_container", application=app)
    deployment = Deployment(name="app_deployment", replicas=2, containers={container})

    # Create service
    service = Service(
        name="app_service",
        port=80,
        target_port=8080,
        type=ServiceType.lb,
        protocol=Protocol.http,
        application=app,
    )

    # Create region and zone
    zone = Zone(name="us_central1_a")
    region = Region(name="us_central1", zones={zone})

    # Create a config file for the cluster
    config_file = str(tmpdir.join("cluster.conf"))
    with open(config_file, "w") as f:
        f.write("project_id = test_project\n")
        f.write("cluster_name = test_cluster\n")

    # Create public cluster (regions must be a set for templates to iterate)
    cluster = PublicCluster(
        name="test_cluster",
        services={service},
        deployments={deployment},
        regions={region},
        num_nodes=3,
        provider=Provider.google,
        config_file=config_file,
    )

    model = DeploymentModel(name="TestDeployment", clusters={cluster})
    return model


def test_terraform_generator_instantiation(deployment_model, tmpdir):
    """Test that the TerraformGenerator can be instantiated."""
    output_dir = tmpdir.mkdir("output")
    generator = TerraformGenerator(deployment_model=deployment_model, output_dir=str(output_dir))
    assert generator is not None
    assert generator.deployment_model is deployment_model


def test_terraform_generator_generate(deployment_model, tmpdir):
    """Test that generate() runs without errors and produces output."""
    output_dir = tmpdir.mkdir("output")
    generator = TerraformGenerator(
        deployment_model=deployment_model,
        output_dir=str(output_dir),
    )
    generator.generate()

    # Verify output files were created
    generated_files = []
    for root, dirs, files in os.walk(str(output_dir)):
        for f in files:
            generated_files.append(os.path.join(root, f))

    assert len(generated_files) > 0, "TerraformGenerator should produce output files"


def test_terraform_generator_gcp_files(deployment_model, tmpdir):
    """Test that GCP-specific Terraform files are generated."""
    output_dir = tmpdir.mkdir("output")
    generator = TerraformGenerator(
        deployment_model=deployment_model,
        output_dir=str(output_dir),
    )
    generator.generate()

    # Look for .tf files in the output directory tree
    tf_files = []
    for root, dirs, files in os.walk(str(output_dir)):
        for f in files:
            if f.endswith(".tf"):
                tf_files.append(f)

    assert len(tf_files) > 0, "GCP cluster should generate .tf files"


def test_terraform_generator_template_map():
    """Test that get_template_to_file_map returns correct mappings."""
    gcp_map = TerraformGenerator.get_template_to_file_map("Google")
    assert gcp_map is not None
    assert "gcp/cluster.tf.j2" in gcp_map
    assert gcp_map["gcp/cluster.tf.j2"] == "cluster.tf"

    aws_map = TerraformGenerator.get_template_to_file_map("AWS")
    assert aws_map is not None
    assert "aws/eks.tf.j2" in aws_map

    unknown_map = TerraformGenerator.get_template_to_file_map("Unknown")
    assert unknown_map is None


@pytest.mark.parametrize("provider, folder", [(Provider.google, "google"), (Provider.aws, "aws")])
@pytest.mark.parametrize("api, web", [
    (ServiceType.lb, ServiceType.ingress), (ServiceType.egress, ServiceType.lb)])
def test_the_address_is_that_of_the_service_with_the_ingress(deployment_model, tmp_path, provider, folder, api, web):
    """The ingress and the output named the first service by name."""
    [cluster] = deployment_model.clusters
    cluster.provider = provider
    [service] = cluster.services
    cluster.services = {Service(name=name, port=80, target_port=8080, type=type_, protocol=Protocol.http,
                                application=service.application) for name, type_ in (("web", web), ("api", api))}
    TerraformGenerator(deployment_model=deployment_model, output_dir=str(tmp_path)).generate()
    files = sorted((tmp_path / f"{folder}_test_cluster").glob("*.tf"))
    code = "".join(path.read_text(encoding="utf-8") for path in files)
    named = set(re.findall(r"kubernetes_service_v1\.default-(\d+)\.", code))
    assert re.search(r'"default-2" \{\s+metadata \{\s+name = "web"', code)
    assert named == {"2"}


def _cluster(folder, provider, apps=("shop",), types=(ServiceType.lb,), subnets=()):
    """``subnets``: a tuple of name, network, and the ranges as (address, type, public)."""
    size, config = Resources(250, 256), folder / "cluster.conf"
    config.write_text('project = "p"\naccess_key = "a"\nsecret_key = "b"\n', encoding="utf-8")
    made = {name: Application(name, f"example/{name}", 8000, size, None) for name in apps}
    services = {Service(f"web{number}", 80 + number, 8000, type_, Protocol.tcp, made[apps[number % len(apps)]])
                for number, type_ in enumerate(types)}
    cluster = PublicCluster("main", services, {Deployment("all", 2, {Container(app, made[app], size) for app in apps})},
                            {Region("us-east-1", set())}, 3, provider, str(config), net_config=not subnets)
    networks = {network: Network(network) for _, network, _ in subnets}
    cluster.networks = set(networks.values())
    cluster.subnets = {Subnetwork(name, {IPRange(f"{name}{number}", address, type_, public)
                                         for number, (address, type_, public) in enumerate(ranges)}, networks[network])
                       for name, network, ranges in subnets}
    return cluster


def _code(cluster, folder):
    TerraformGenerator(DeploymentModel("Shop", {cluster}), output_dir=str(folder)).generate()
    return "\n".join(path.read_text(encoding="utf-8") for path in sorted(folder.glob("*_main/*.tf")))


SUBNET, POD, SERVICE = IPRangeType.subnet, IPRangeType.pod, IPRangeType.service
OWN = {
    Provider.google: [("first", "net2", [("10.0.0.0/16", SUBNET, True), ("10.1.0.0/16", POD, False),
                                         ("10.2.0.0/20", SERVICE, False)]),
                      ("second", "net1", [("10.3.0.0/16", SUBNET, True)])],
    Provider.aws: [("first", "net", [("10.7.0.0/20", SUBNET, True)]), ("second", "net", [("10.7.16.0/20", SUBNET, True)]),
                   ("third", "net", [("10.7.32.0/20", SUBNET, False)])]}


@pytest.mark.parametrize("provider", list(OWN))
@pytest.mark.parametrize("case", ["plain", "own network", "own public network", "two containers", "ingress and egress",
                                  "egress"])
def test_every_name_in_the_files_is_defined_and_every_brace_closed(tmp_path, provider, case):
    """``terraform validate`` refused a modelled network, a deployment of two containers and a service that is no load
    balancer. These are its first two rules; it is not in the test environment."""
    options = {
        "own network": {"subnets": OWN[provider]}, "own public network": {"subnets": OWN[provider][:2]},
        "two containers": {"apps": ("shop", "cache"), "types": (ServiceType.lb, ServiceType.lb)},
        "ingress and egress": {"types": (ServiceType.ingress, ServiceType.ingress, ServiceType.egress)},
        "egress": {"types": (ServiceType.egress,)}}.get(case, {})
    code = _code(_cluster(tmp_path, provider, **options), tmp_path)
    code = re.sub(r"(?m)^\s*#.*$", "", code)
    assert "???" not in code and code.count("{") == code.count("}") and code.count("[") == code.count("]")
    defined = re.findall(r'(?m)^\s*(?:resource|data) "(\w+)" "([\w-]+)"', code)
    assert len(defined) == len(set(defined))
    used = set(re.findall(r"\b((?:aws|google|kubernetes)_\w+)\.([\w-]+)\.", code))
    assert used and used <= set(defined)
    assert set(re.findall(r'\stype = "(\w+)"', code.split('"kubernetes_service_v1"', 1)[1])) <= {"LoadBalancer", "ClusterIP"}


@pytest.mark.parametrize("provider", list(OWN))
def test_the_cluster_is_in_the_modelled_network(tmp_path, provider):
    code = _code(_cluster(tmp_path, provider, subnets=OWN[provider]), tmp_path)
    if provider is Provider.google:
        network, = re.findall(r'"google_compute_network" "(default-\d)" \{\s+name\s+= "net2"', code)
        assert re.search(rf"network\s+= google_compute_network\.{network}\.id\s+subnetwork = "
                         r"google_compute_subnetwork\.default-1\.id", code)
        assert 'cluster_secondary_range_name = "first1"' in code and 'services_secondary_range_name = "first2"' in code
    else:
        assert set(re.findall(r'cidr_block\s+= "(10[\d./]+)"', code)) == {
            "10.7.0.0/16", "10.7.0.0/20", "10.7.16.0/20", "10.7.32.0/20"}


@pytest.mark.parametrize("provider", list(OWN))
def test_each_service_selects_the_deployment_of_its_application(tmp_path, provider):
    """The label was ``cache,shop``, which Kubernetes refuses, and each service asked for one of the two."""
    code = _code(_cluster(tmp_path, provider, apps=("shop", "cache"), types=(ServiceType.lb,) * 2), tmp_path)
    labels = re.findall(r'\bapp = "([^"]*)"', code)
    assert len(labels) == 5 and len(set(labels)) == 1 and re.fullmatch(r"[A-Za-z0-9]([\w.-]*[A-Za-z0-9])?", labels[0])


def test_a_network_without_a_subnet_is_reported(tmp_path, caplog):
    cluster = _cluster(tmp_path, Provider.aws, subnets=OWN[Provider.aws])
    cluster.subnets = set()
    _code(cluster, tmp_path)
    assert "subnet" in caplog.text
