"""Unavailable read-aloud audio is a 409, so the editor can offer to generate without it."""

import asyncio

import pytest
from fastapi import HTTPException

from besser.generators.gui.gui_audio import ReadAloudAudioError
from besser.utilities.web_modeling_editor.backend.services.generation.dispatch import (
    READ_ALOUD_AUDIO_STATUS,
    _run_web_app_generator,
)


class _NoAudioGenerator:
    def __init__(self, *args, read_aloud_audio=True, openai_api_key=None, **kwargs):
        self.read_aloud_audio = read_aloud_audio

    def generate(self):
        if self.read_aloud_audio:
            raise ReadAloudAudioError("no TTS key")


def test_unavailable_audio_is_reported_as_409():
    with pytest.raises(HTTPException) as caught:
        asyncio.run(_run_web_app_generator(None, None, _NoAudioGenerator, "out"))
    assert caught.value.status_code == READ_ALOUD_AUDIO_STATUS == 409
    assert caught.value.detail == "no TTS key"


def test_generating_without_audio_succeeds():
    generator = asyncio.run(_run_web_app_generator(None, None, _NoAudioGenerator, "out", read_aloud_audio=False))
    assert isinstance(generator, _NoAudioGenerator)


def test_the_request_budget_reaches_the_generator():
    class _Recorder(_NoAudioGenerator):
        def __init__(self, *args, read_aloud_budget=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.read_aloud_budget = read_aloud_budget

    budget = object()
    generator = asyncio.run(_run_web_app_generator(
        None, None, _Recorder, "out", read_aloud_audio=False, read_aloud_budget=budget))
    assert generator.read_aloud_budget is budget
