"""The Qiskit provider (IBM or Quobly) through ``/besser_api/generate-output``."""

import pytest

PLAIN = "/besser_api/generate-output"


def _payload(config):
    """A Bell circuit as the editor's circuit editor sends it, with the Qiskit dialog's settings."""
    return {"id": "quantum-diagram", "title": "Bell", "generator": "qiskit", "config": config,
            "model": {"version": "1.0.0", "cols": [["H", 1], ["•", "X"]], "gateMetadata": {}}}


@pytest.mark.parametrize("config", [None, {"backend": "aer_simulator", "shots": 1024}])
def test_a_request_without_provider_generates_for_ibm(client, config):
    """Editors, projects and the assistant that send no provider keep the Aer script."""
    response = client.post(PLAIN, json=_payload(config))
    assert response.status_code == 200, response.text
    assert "AerSimulator()" in response.text
    assert "quobly_alloy" not in response.text


def test_quobly_generates_the_pioneer_emulator_script(client):
    response = client.post(PLAIN, json=_payload({"provider": "quobly", "backend": "fake_backend", "shots": 500}))
    assert response.status_code == 200, response.text
    assert "emulator.run_simulation(qc, shots=500, noise=True)" in response.text


@pytest.mark.parametrize("config", [
    {"provider": "quobly", "backend": "ibm_quantum"},
    {"provider": "iqm", "backend": "aer_simulator"},
])
def test_an_impossible_provider_choice_is_refused(client, config):
    assert client.post(PLAIN, json=_payload(config)).status_code == 400
