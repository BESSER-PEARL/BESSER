"""On-demand speech for static prose. Preview audio is returned in memory, never cached.

This module also owns :func:`reading_text`, the one definition of "prose a reader (or a
text-to-speech voice) can take as is", used by the audio preview, the React generator and
the GUI wording pipeline.
"""
import base64
import hashlib
import io
import json
import re
import wave
from copy import deepcopy
from html import unescape
from html.parser import HTMLParser

from .tts import Text2Speech

# Ceiling of one request: one page for the design-time preview, every page of every
# version for the web-app generation.
MAX_AUDIO_BLOCKS = 128
MAX_AUDIO_CHARS = 80000

# Template placeholders and links: never read aloud or rewritten.
PROTECTED_TEXT = re.compile(r"\{\{.*?\}\}|\$\{.*?\}|\{[\w.]+\}|https?://\S+", re.DOTALL)
# Inline and block tags prose may contain.
READING_TAGS = {"p", "div", "section", "article", "main", "aside", "span", "strong", "b", "em", "i", "u", "small", "br", "a", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote"}
_NON_PROSE_TAGS = {"button", "input", "textarea", "select", "table", "script", "style", "code", "pre", "svg", "iframe", "audio"}


_WRITTEN_ENTITY = re.compile(r"&(?:#\d+|#[xX][0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]*);")


def text_node_text(content: str) -> str:
    """The text of a GrapesJS text node, which can hold ``&amp;``. In ``?x=1&copy=2`` nothing is an entity."""
    return _WRITTEN_ENTITY.sub(lambda entity: unescape(entity.group()), content)


class ReadAloudAudioError(RuntimeError):
    """Read-aloud audio cannot be produced while generating (no TTS key, or the page is too large).

    The caller may offer to generate the app without audio instead.
    """


class ReadAloudBudget:
    """Read-aloud text one generation request may synthesize, over all its pages and versions."""

    def __init__(self):
        self.blocks = 0
        self.chars = 0

    def spend(self, text: str) -> None:
        """Count ``text``, raising ``ReadAloudAudioError`` once the request is over the cap."""
        self.blocks += 1
        self.chars += len(text)
        if self.blocks > MAX_AUDIO_BLOCKS or self.chars > MAX_AUDIO_CHARS:
            raise ReadAloudAudioError(
                "The app has too much read-aloud text for audio generation (at most "
                f"{MAX_AUDIO_BLOCKS} text blocks and {MAX_AUDIO_CHARS} characters over all pages and versions). "
                "Turn read-aloud off for some texts."
            )


class _ReadingText(HTMLParser):
    """Extract prose while rejecting embedded interactive or technical content."""
    def __init__(self, source):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.valid = True
        self.feed(source)
        self.close()

    def handle_starttag(self, tag, attrs):
        if tag not in READING_TAGS:
            self.valid = False
        self.parts.append(" ")

    def handle_data(self, data):
        self.parts.append(data)

    def handle_endtag(self, tag):
        self.parts.append(" ")


def reading_text(component, *, allowed_tags=None, skip_summaries=False):
    """The prose of a GrapesJS component and its children, or ``None`` if any part is not prose.

    Not prose: interactive or technical elements, data bindings, and text holding template
    placeholders or links. ``allowed_tags`` restricts the component tags further (the summary
    pass reads only :data:`READING_TAGS`); ``skip_summaries`` treats a generated summary
    component as not prose (a summary is never summarized again, but it is read aloud).
    """
    if not isinstance(component, dict):
        return None
    attrs = component.get("attributes") or {}
    if skip_summaries and attrs.get("data-besser-gui-summary"):
        return None
    tag = str(component.get("tagName", "p" if component.get("type") in ("text", "textnode") else "div")).lower()
    if tag in _NON_PROSE_TAGS or (allowed_tags is not None and tag not in allowed_tags):
        return None
    if component.get("type") not in (None, "default", "text", "textnode"):
        return None
    if any("binding" in key or key in ("data-source", "data-entity") for key in attrs):
        return None
    content = component.get("content", "")
    if not isinstance(content, str) or PROTECTED_TEXT.search(content):
        return None
    if component.get("type") == "textnode":
        return " ".join(text_node_text(content).split())  # text, in which "<title>" is no tag
    parsed = _ReadingText(content)
    if not parsed.valid:
        return None
    parts = ["".join(parsed.parts)]
    children = component.get("components", [])
    if children is not None and not isinstance(children, list):
        return None
    for child in children or []:
        text = reading_text(child, allowed_tags=allowed_tags, skip_summaries=skip_summaries)
        if text is None:
            return None
        parts.append(text)
    return " ".join(" ".join(parts).split())


def audio_signature(text, language, configuration):
    return hashlib.sha256(json.dumps([text, language, configuration], sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _chunks(text, limit=3900):
    while len(text) > limit:
        end = text.rfind(" ", 0, limit + 1)
        if end < 1:
            end = limit
        yield text[:end]
        text = text[end:].lstrip()
    if text:
        yield text


def _combine_wav(clips):
    output = io.BytesIO()
    with wave.open(output, "wb") as target:
        params = None
        for clip in clips:
            if clip.mime_type != "audio/wav" or not clip.content:
                raise ValueError("GUI TTS providers must return nonempty WAV audio")
            with wave.open(io.BytesIO(clip.content), "rb") as source:
                if source.getnframes() == 0:
                    raise ValueError("GUI TTS provider returned audio without any samples")
                settings = (source.getnchannels(), source.getsampwidth(), source.getframerate())
                if params is None:
                    params = settings
                    target.setnchannels(settings[0])
                    target.setsampwidth(settings[1])
                    target.setframerate(settings[2])
                elif params != settings:
                    raise ValueError("TTS chunks have incompatible audio formats")
                target.writeframes(source.readframes(source.getnframes()))
    return output.getvalue()


def synthesize_audio_text(text, provider: Text2Speech, *, language=None):
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_AUDIO_CHARS:
        raise ValueError(f"Audio text must be nonempty and at most {MAX_AUDIO_CHARS} characters")
    return _combine_wav([provider.text2speech(chunk, language) for chunk in _chunks(text)])


def generate_gui_audio(gui_page, provider: Text2Speech, *, language=None):
    if not isinstance(gui_page, dict) or not isinstance(gui_page.get("components"), list):
        raise ValueError("guiPage must contain a components array")
    if language is not None and (not isinstance(language, str) or len(language) > 64):
        raise ValueError("Invalid GUI audio language")
    page = deepcopy(gui_page)
    blocks = []

    def visit(component, path):
        if not isinstance(component, dict):
            return
        attrs = component.get("attributes") or {}
        if any("binding" in key or key in ("data-source", "data-entity") for key in attrs):
            return
        if isinstance(component.get("content"), str) and PROTECTED_TEXT.search(component["content"]):
            return
        tag = str(component.get("tagName", "")).lower()
        text = reading_text(component)
        is_block = component.get("type") == "text" or tag in ("p", "blockquote", "article")
        if is_block and tag not in ("span", "a", "h1", "h2", "h3", "h4", "h5", "h6") and text:
            blocks.append((component, path, text))
            return
        if text is None and component.get("type") not in (None, "default", "text"):
            return
        if tag in ("form", "table", "script", "style", "code", "pre", "button", "iframe"):
            return
        for index, child in enumerate(component.get("components", []) or []):
            visit(child, f"{path}.components[{index}]")

    for index, component in enumerate(page["components"]):
        visit(component, f"components[{index}]")
    if len(blocks) > MAX_AUDIO_BLOCKS or sum(len(text) for _, _, text in blocks) > MAX_AUDIO_CHARS:
        raise ValueError("This page is too large for one audio generation request; split it into smaller pages")
    clips = []
    clips_by_signature = {}
    for component, path, text in blocks:
        attrs = component.get("attributes") or {}
        block_language = attrs.get("lang") or language
        signature = audio_signature(text, block_language, provider.configuration)
        if signature not in clips_by_signature:
            audio = synthesize_audio_text(text, provider, language=block_language)
            clips_by_signature[signature] = base64.b64encode(audio).decode("ascii")
        clips.append({"text": text, "path": path, "language": block_language,
            "mimeType": "audio/wav", "audio": clips_by_signature[signature],
            "isSummary": bool(attrs.get("data-besser-gui-summary"))})
    return {"clips": clips, "blocks": len(blocks)}
