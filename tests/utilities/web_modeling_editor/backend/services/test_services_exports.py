"""The names of the services packages, loaded on first use."""

import subprocess
import sys

import pytest

SERVICES = "besser.utilities.web_modeling_editor.backend.services"


def test_every_name_of_the_services_package_can_be_imported():
    services = pytest.importorskip(SERVICES)
    pytest.importorskip("bocl")
    assert {"process_class_diagram", "parse_buml_content", "check_ocl_constraint", "run_docker_compose",
            "calculate_center_point"} <= set(services.__all__)
    for name in services.__all__:
        assert callable(getattr(services, name)), name
    from besser.utilities.web_modeling_editor.backend.services.validators import (
        check_ocl_constraint, contract_warnings,
    )
    assert services.check_ocl_constraint is check_ocl_constraint and callable(contract_warnings)
    with pytest.raises(ImportError):
        from besser.utilities.web_modeling_editor.backend.services import no_such_name  # noqa: F401


def test_importing_the_converters_loads_no_requirement_of_the_backend():
    code = f"import sys, {SERVICES}.converters\nprint(sorted({{'fastapi', 'docker', 'bocl'}} & set(sys.modules)))"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout == "[]\n"
