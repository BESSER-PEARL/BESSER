"""Region names reach the Terraform files exactly as written in the deployment model.

Before the fix, ``regions: [us-east1]`` became ``region = "us_east11"`` in the GCP files
(listener: ``-`` -> ``_``; template: a literal ``1`` appended) and ``"us_east1-1"`` for AWS.
"""
import os
import re

import pytest

from besser.BUML.metamodel.deployment import Region, Zone
from besser.BUML.metamodel.structural import Class
from besser.BUML.notations.deployment import buml_deployment_model
from besser.generators.terraform import TerraformGenerator

MODEL = os.path.join(os.path.dirname(__file__), "..", "..", "BUML", "notations", "deployment_grammar",
                     "deployment.txt")


@pytest.fixture
def generated(tmp_path, monkeypatch):
    # deployment.txt names its config file "file", read relative to the cwd.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "file").write_text('project = "x"\n')
    model = buml_deployment_model(MODEL, output_dir=str(tmp_path / "buml"))
    TerraformGenerator(deployment_model=model, output_dir=str(tmp_path / "terraform")).generate()
    return model, tmp_path / "terraform"


def test_parsed_regions_keep_their_names(generated):
    model, _ = generated
    names = {region.name for cluster in model.clusters for region in cluster.regions}
    assert names == {"us-east1"}


def test_gcp_files_carry_the_region_as_written(generated):
    _, out = generated
    cluster_tf = (out / "google_cluster1" / "cluster.tf").read_text()
    assert re.findall(r'^\s*region\s*=\s*"([^"]*)"', cluster_tf, re.M) == ["us-east1"]
    assert re.findall(r'^\s*location\s*=\s*"([^"]*)"', cluster_tf, re.M) == ["us-east1"]


def test_aws_files_carry_the_region_as_written(generated):
    _, out = generated
    aws_files = "\n".join(p.read_text() for p in (out / "aws_cluster2").glob("*.tf"))
    assert re.findall(r'^\s*region\s*=\s*"([^"]*)"', aws_files, re.M) == ["us-east1"]


def test_no_generated_file_has_a_rewritten_region(generated):
    _, out = generated
    for path in out.rglob("*.tf"):
        assert "us_east" not in path.read_text(), path


def test_regions_and_zones_accept_cloud_identifiers():
    assert Region(name="us-east-1", zones={Zone(name="us-east-1a")}).name == "us-east-1"
    assert Zone(name="europe-west1-b").name == "europe-west1-b"


def test_other_named_elements_still_reject_hyphens():
    with pytest.raises(ValueError):
        Class(name="my-class")
