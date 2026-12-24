"""A RuntimeError is a server-side failure: its text is not sent to the client; a missing key is a config error."""

import asyncio

import pytest
from fastapi import HTTPException

from besser.generators.agents.agent_personalization import MissingOpenAIKeyError
from besser.utilities.web_modeling_editor.backend.routers.error_handler import handle_endpoint_errors


def _call(exc):
    @handle_endpoint_errors("test")
    async def endpoint():
        raise exc

    with pytest.raises(HTTPException) as caught:
        asyncio.run(endpoint())
    return caught.value


def test_runtime_error_is_a_generic_500_without_internal_text():
    error = _call(RuntimeError("could not locate the database connection section"))
    assert error.status_code == 500
    assert "database connection" not in str(error.detail)


def test_not_implemented_error_is_not_a_user_error():
    assert _call(NotImplementedError("x")).status_code == 500


def test_missing_openai_key_is_a_configuration_error_with_its_message():
    error = _call(MissingOpenAIKeyError("OpenAI API key not found."))
    assert error.status_code == 500
    assert error.detail == "OpenAI API key not found."
