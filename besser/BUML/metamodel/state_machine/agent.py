from abc import ABC
from enum import Enum
import json
from typing import Any, Callable, Optional

from besser.BUML.metamodel.gui import GUIModel
from besser.BUML.metamodel.state_machine.state_machine import (
    Action, Event, Condition, StateMachine, State, Session, TransitionBuilder,
)
from besser.BUML.metamodel.structural import Metadata, NamedElement


class File:
    """A representation of files sent and received by a agent.

    Files are used to encapsulate information about the files exchanged in a agent conversation. They include
    attributes such as the file's name, type, and base64 representation.
    Note that at least one of path, data or base64 need to be set.

    Args:
        file_name (str): The name of the file.
        file_type (str): The type of the file.
        file_base64 (str, optional): The base64 representation of the file.
        file_path (str, optional): Path to the file.
        file_data (bytes, optional): Raw file data.

    Attributes:
        name (str): The name of the file.
        type (str): The type of the file.
        base64 (str): The base64 representation of the file.
    """

    def __init__(self, file_name: str = None, file_type: str = None, file_base64: str = None, file_path: str = None, file_data: bytes = None):
        self.name: str = file_name
        self.type: str = file_type
        self.base64: str = file_base64


VALID_INPUT_PROMPT_MODES = {"last_user_message", "custom"}
"""Accepted values for the ``input_prompt_mode`` of LLMReply, RAGReply and DBReply."""


class _InputPromptConfig:
    """Validated ``input_prompt_mode`` / ``custom_input_prompt`` pair.

    Shared by the actions whose user-facing input can be replaced by a custom
    template (:class:`LLMReply`, :class:`RAGReply`, :class:`DBReply`). The mode
    must be one of :data:`VALID_INPUT_PROMPT_MODES`, and ``'custom'`` requires a
    non-empty ``custom_input_prompt``.
    """

    VALID_INPUT_PROMPT_MODES = VALID_INPUT_PROMPT_MODES

    def _init_input_prompt(self, input_prompt_mode: str, custom_input_prompt: Optional[str]) -> None:
        self._input_prompt_mode = "last_user_message"
        self.custom_input_prompt = custom_input_prompt
        self.input_prompt_mode = input_prompt_mode

    @property
    def input_prompt_mode(self) -> str:
        """str: ``'last_user_message'`` or ``'custom'``."""
        return self._input_prompt_mode

    @input_prompt_mode.setter
    def input_prompt_mode(self, input_prompt_mode: str):
        if input_prompt_mode not in VALID_INPUT_PROMPT_MODES:
            raise ValueError(
                f"Unsupported input_prompt_mode '{input_prompt_mode}'. "
                f"Expected one of {sorted(VALID_INPUT_PROMPT_MODES)}."
            )
        if input_prompt_mode == "custom" and not self._custom_input_prompt:
            raise ValueError("input_prompt_mode 'custom' requires a non-empty custom_input_prompt.")
        self._input_prompt_mode = input_prompt_mode

    @property
    def custom_input_prompt(self) -> Optional[str]:
        """str | None: Template used as input when the mode is ``'custom'``."""
        return self._custom_input_prompt

    @custom_input_prompt.setter
    def custom_input_prompt(self, custom_input_prompt: Optional[str]):
        if self._input_prompt_mode == "custom" and not custom_input_prompt:
            raise ValueError("input_prompt_mode 'custom' requires a non-empty custom_input_prompt.")
        self._custom_input_prompt = custom_input_prompt


class AgentReply(Action):
    """Primitive action that represents sending a reply message.

    Args:
        message (str): The message to send.
        use_session_vars (bool): When True, ``{key}`` placeholders in *message* are
            replaced at runtime with ``session.get("key")``. The special placeholder
            ``{user_message}`` resolves to ``session.event.message``.

    Attributes:
        message (str): The message text.
        use_session_vars (bool): Whether session-variable interpolation is enabled.
    """

    def __init__(self, message: str, use_session_vars: bool = False):
        self.message: str = message
        self.use_session_vars: bool = use_session_vars

    def __repr__(self):
        return f"AgentReply(message={self.message!r}, use_session_vars={self.use_session_vars!r})"


class LLMReply(_InputPromptConfig, Action):
    """Primitive action that represents sending a reply using an LLM.

    Args:
        prompt (str, optional): System prompt injected when calling the LLM.
        llm_name (str, optional): Name of the LLM (registered on the agent via
            :meth:`Agent.new_llm`) that should serve this reply. ``None`` lets
            the generator fall back to the agent's default LLM.
        input_prompt_mode (str): How the user-facing message is built. One of
            :data:`VALID_INPUT_PROMPT_MODES`: ``'last_user_message'`` (default)
            passes ``session.event.message`` directly, ``'custom'`` uses
            *custom_input_prompt* instead.
        custom_input_prompt (str, optional): Template string used as the LLM
            input when *input_prompt_mode* is ``'custom'`` (required then).
        custom_input_prompt_use_session_vars (bool): When True, ``{key}``
            placeholders in *custom_input_prompt* are replaced with
            ``session.get("key")``. ``{user_message}`` resolves to
            ``session.event.message``.
        system_prompt_use_session_vars (bool): When True, applies the same
            ``{key}`` interpolation to *prompt* (the system message).
        store_in_session (str, optional): When set, the LLM reply is stored in
            the session under this key via ``session.set(key, message)``.
        send_reply (bool): When True (default) the LLM answer is sent to the
            user. Set to False to only compute (and typically store) it.

    Attributes:
        prompt (str | None): Optional system prompt.
        llm_name (str | None): Name of the LLM used for this reply.
        input_prompt_mode (str): ``'last_user_message'`` or ``'custom'``.
        custom_input_prompt (str | None): Custom input template.
        custom_input_prompt_use_session_vars (bool): Session-var interpolation for input.
        system_prompt_use_session_vars (bool): Session-var interpolation for system prompt.
        store_in_session (str | None): Session key to persist the result.
        send_reply (bool): Whether the answer is sent to the user.
    """

    def __init__(
        self,
        prompt: Optional[str] = None,
        llm_name: Optional[str] = None,
        input_prompt_mode: str = 'last_user_message',
        custom_input_prompt: Optional[str] = None,
        custom_input_prompt_use_session_vars: bool = False,
        system_prompt_use_session_vars: bool = False,
        store_in_session: Optional[str] = None,
        send_reply: bool = True,
    ):
        super().__init__()
        self.prompt: Optional[str] = prompt
        self.llm_name: Optional[str] = llm_name
        self._init_input_prompt(input_prompt_mode, custom_input_prompt)
        self.custom_input_prompt_use_session_vars: bool = custom_input_prompt_use_session_vars
        self.system_prompt_use_session_vars: bool = system_prompt_use_session_vars
        self.store_in_session: Optional[str] = store_in_session
        self.send_reply: bool = send_reply

    def __repr__(self):
        return (
            f"LLMReply(prompt={self.prompt!r}, llm_name={self.llm_name!r}, "
            f"input_prompt_mode={self.input_prompt_mode!r}, "
            f"custom_input_prompt={self.custom_input_prompt!r}, "
            f"custom_input_prompt_use_session_vars={self.custom_input_prompt_use_session_vars!r}, "
            f"system_prompt_use_session_vars={self.system_prompt_use_session_vars!r}, "
            f"store_in_session={self.store_in_session!r}, send_reply={self.send_reply!r})"
        )


class LLMChatReply(Action):
    """Primitive action that represents sending a chat-style reply using an LLM.

    Args:
        prompt (str, optional): System prompt injected in the chat call.
        llm_name (str, optional): Name of the LLM (registered on the agent via
            :meth:`Agent.new_llm`) that should serve this reply. ``None`` lets
            the generator fall back to the agent's default LLM.
        system_prompt_use_session_vars (bool): When True, ``{key}`` placeholders
            in *prompt* are replaced with ``session.get("key")`` at runtime.
            ``{user_message}`` resolves to ``session.event.message``.
        store_in_session (str, optional): When set, the LLM reply is stored in
            the session under this key.
        send_reply (bool): When True (default) the LLM answer is sent to the
            user. Set to False to only compute (and typically store) it.

    Attributes:
        prompt (str | None): Optional system prompt used by ``llm.chat(...)``.
        llm_name (str | None): Name of the LLM used for this reply.
        system_prompt_use_session_vars (bool): Session-var interpolation for system prompt.
        store_in_session (str | None): Session key to persist the result.
        send_reply (bool): Whether the answer is sent to the user.
    """

    def __init__(
        self,
        prompt: Optional[str] = None,
        llm_name: Optional[str] = None,
        system_prompt_use_session_vars: bool = False,
        store_in_session: Optional[str] = None,
        send_reply: bool = True,
    ):
        super().__init__()
        self.prompt: Optional[str] = prompt
        self.llm_name: Optional[str] = llm_name
        self.system_prompt_use_session_vars: bool = system_prompt_use_session_vars
        self.store_in_session: Optional[str] = store_in_session
        self.send_reply: bool = send_reply

    def __repr__(self):
        return (
            f"LLMChatReply(prompt={self.prompt!r}, llm_name={self.llm_name!r}, "
            f"system_prompt_use_session_vars={self.system_prompt_use_session_vars!r}, "
            f"store_in_session={self.store_in_session!r}, send_reply={self.send_reply!r})"
        )


class RAGReply(_InputPromptConfig, Action):
    """Primitive action that represents sending a reply using a configured RAG pipeline.

    Args:
        rag_db_name (str): The logical name of the RAG database to query.
        prompt (str, optional): Optional instructions passed to the LLM phase of the RAG answer.
        input_prompt_mode (str): How the retrieval query is built. One of
            :data:`VALID_INPUT_PROMPT_MODES`: ``'last_user_message'`` (default)
            passes ``session.event.message`` directly, ``'custom'`` uses
            *custom_input_prompt* instead.
        custom_input_prompt (str, optional): Template string used as the retrieval
            query when *input_prompt_mode* is ``'custom'`` (required then).
        custom_input_prompt_use_session_vars (bool): When True, ``{key}``
            placeholders in *custom_input_prompt* are replaced with
            ``session.get("key")``. ``{user_message}`` resolves to
            ``session.event.message``.
        prompt_use_session_vars (bool): When True, applies the same ``{key}``
            interpolation to *prompt* (the LLM hint passed to the RAG pipeline).
        store_in_session (str, optional): When set, the RAG reply is stored in
            the session under this key.
        send_reply (bool): When True (default) the RAG answer is sent to the
            user. Set to False to only compute (and typically store) it.

    Attributes:
        rag_db_name (str): Identifier of the RAG database that should handle the reply.
        prompt (str | None): Additional instructions for the downstream LLM.
        input_prompt_mode (str): ``'last_user_message'`` or ``'custom'``.
        custom_input_prompt (str | None): Custom retrieval query template.
        custom_input_prompt_use_session_vars (bool): Session-var interpolation for retrieval query.
        prompt_use_session_vars (bool): Session-var interpolation for the LLM hint.
        store_in_session (str | None): Session key to persist the result.
        send_reply (bool): Whether the answer is sent to the user.
    """

    def __init__(
        self,
        rag_db_name: str,
        prompt: Optional[str] = None,
        input_prompt_mode: str = 'last_user_message',
        custom_input_prompt: Optional[str] = None,
        custom_input_prompt_use_session_vars: bool = False,
        prompt_use_session_vars: bool = False,
        store_in_session: Optional[str] = None,
        send_reply: bool = True,
    ):
        super().__init__()
        self.rag_db_name: str = rag_db_name
        self.prompt: Optional[str] = prompt
        self._init_input_prompt(input_prompt_mode, custom_input_prompt)
        self.custom_input_prompt_use_session_vars: bool = custom_input_prompt_use_session_vars
        self.prompt_use_session_vars: bool = prompt_use_session_vars
        self.store_in_session: Optional[str] = store_in_session
        self.send_reply: bool = send_reply

    def __repr__(self):
        return (
            f"RAGReply(rag_db_name={self.rag_db_name!r}, prompt={self.prompt!r}, "
            f"input_prompt_mode={self.input_prompt_mode!r}, "
            f"custom_input_prompt={self.custom_input_prompt!r}, "
            f"custom_input_prompt_use_session_vars={self.custom_input_prompt_use_session_vars!r}, "
            f"prompt_use_session_vars={self.prompt_use_session_vars!r}, "
            f"store_in_session={self.store_in_session!r}, send_reply={self.send_reply!r})"
        )


class WebCrawlLLMReply(Action):
    """Crawls a website (or reuses a cached result) and queries an LLM with the content.

    Args:
        initial_url (str): Target URL. Used as BFS start point when run_crawl=True,
            or as the session-key suffix when run_crawl=False.
        max_depth (int): Maximum link depth to follow. Used only when run_crawl=True.
        max_pages (int): Maximum number of pages to fetch. Used only when run_crawl=True.
        crawl_format (str): Output format for crawled content ("markdown" or "html").
        base_url_prefix (str, optional): Only URLs starting with this prefix are included.
            Used only when run_crawl=True.
        run_crawl (bool): When True, the crawl runs and its result is stored in the session
            under the key ``f"web_crawl_{initial_url}"``. When False, reads from that key.
        no_crawl_error_message (str): Reply sent when run_crawl=False and no cached result
            is found in the session.
        system_message_prefix (str, optional): Prepended to the crawl result when building
            the LLM system message. Defaults to a generic instruction when None.
        llm_name (str, optional): Name of the LLM to use. Falls back to the agent default.
        system_message_prefix_use_session_vars (bool): When True, ``{key}``
            placeholders in *system_message_prefix* are replaced with
            ``session.get("key")`` at runtime.
        store_in_session (str, optional): When set, the LLM reply is stored in
            the session under this key.
        send_reply (bool): When True (default) the LLM answer is sent to the
            user. Set to False to only compute (and typically store) it.

    Attributes:
        initial_url (str): Target URL.
        max_depth (int): Maximum link depth.
        max_pages (int): Maximum number of pages.
        crawl_format (str): Output format ("markdown" or "html").
        base_url_prefix (str | None): Optional URL prefix filter.
        run_crawl (bool): Whether to execute the crawl.
        no_crawl_error_message (str): Error reply when no cached data exists.
        system_message_prefix (str | None): Prefix for the LLM system message.
        llm_name (str | None): Name of the LLM to use.
        system_message_prefix_use_session_vars (bool): Session-var interpolation for the prefix.
        store_in_session (str | None): Session key to persist the result.
        send_reply (bool): Whether the answer is sent to the user.
    """

    def __init__(
        self,
        initial_url: str = "",
        max_depth: int = 2,
        max_pages: int = 20,
        crawl_format: str = "markdown",
        base_url_prefix: Optional[str] = None,
        run_crawl: bool = True,
        no_crawl_error_message: str = "No web crawl data is available yet.",
        system_message_prefix: Optional[str] = None,
        llm_name: Optional[str] = None,
        system_message_prefix_use_session_vars: bool = False,
        store_in_session: Optional[str] = None,
        send_reply: bool = True,
    ):
        super().__init__()
        self.initial_url: str = initial_url
        self.max_depth: int = max_depth
        self.max_pages: int = max_pages
        self.crawl_format: str = crawl_format
        self.base_url_prefix: Optional[str] = base_url_prefix
        self.run_crawl: bool = run_crawl
        self.no_crawl_error_message: str = no_crawl_error_message
        self.system_message_prefix: Optional[str] = system_message_prefix
        self.llm_name: Optional[str] = llm_name
        self.system_message_prefix_use_session_vars: bool = system_message_prefix_use_session_vars
        self.store_in_session: Optional[str] = store_in_session
        self.send_reply: bool = send_reply

    def __repr__(self):
        return (
            "WebCrawlLLMReply("
            f"initial_url={self.initial_url!r}, "
            f"max_depth={self.max_depth!r}, "
            f"max_pages={self.max_pages!r}, "
            f"crawl_format={self.crawl_format!r}, "
            f"base_url_prefix={self.base_url_prefix!r}, "
            f"run_crawl={self.run_crawl!r}, "
            f"no_crawl_error_message={self.no_crawl_error_message!r}, "
            f"system_message_prefix={self.system_message_prefix!r}, "
            f"llm_name={self.llm_name!r}, "
            f"system_message_prefix_use_session_vars={self.system_message_prefix_use_session_vars!r}, "
            f"store_in_session={self.store_in_session!r}, "
            f"send_reply={self.send_reply!r}"
            ")"
        )


class WebSocketReplyMarkdown(Action):
    """Send a Markdown-formatted text reply via WebSocketPlatform.reply_markdown()."""

    def __init__(self, message: str = "", use_session_vars: bool = False):
        super().__init__()
        self.message: str = message
        self.use_session_vars: bool = use_session_vars

    def __repr__(self):
        return (
            f"WebSocketReplyMarkdown(message={self.message!r}, "
            f"use_session_vars={self.use_session_vars!r})"
        )


class WebSocketReplyHTML(Action):
    """Send an HTML-formatted text reply via WebSocketPlatform.reply_html()."""

    def __init__(self, message: str = "", use_session_vars: bool = False):
        super().__init__()
        self.message: str = message
        self.use_session_vars: bool = use_session_vars

    def __repr__(self):
        return (
            f"WebSocketReplyHTML(message={self.message!r}, "
            f"use_session_vars={self.use_session_vars!r})"
        )


class WebSocketReplySpeech(Action):
    """Convert text to speech and send the audio via WebSocketPlatform.reply_speech()."""

    def __init__(
        self,
        message: str = "",
        audio_speed: Optional[float] = None,
        use_session_vars: bool = False,
    ):
        super().__init__()
        self.message: str = message
        self.audio_speed: Optional[float] = audio_speed
        self.use_session_vars: bool = use_session_vars

    def __repr__(self):
        return (
            f"WebSocketReplySpeech(message={self.message!r}, audio_speed={self.audio_speed!r}, "
            f"use_session_vars={self.use_session_vars!r})"
        )


class WebSocketReplyOptions(Action):
    """Send a list of selectable options via WebSocketPlatform.reply_options().

    Args:
        options: the button texts.
        label: optional text shown with the buttons (e.g. a prompt in the agent's language).
            None leaves the UI's own default.
    """

    def __init__(self, options: Optional[list] = None, label: Optional[str] = None):
        super().__init__()
        self.options: list = options if options is not None else []
        self.label: Optional[str] = label

    def __repr__(self):
        return f"WebSocketReplyOptions(options={self.options!r}, label={self.label!r})"


class WebSocketReplyLocation(Action):
    """Send a geographic location reply via WebSocketPlatform.reply_location()."""

    def __init__(self, latitude: float = 0.0, longitude: float = 0.0):
        super().__init__()
        self.latitude: float = latitude
        self.longitude: float = longitude

    def __repr__(self):
        return f"WebSocketReplyLocation(latitude={self.latitude!r}, longitude={self.longitude!r})"


class WebSocketReplyFile(Action):
    """Send a file reply via WebSocketPlatform.reply_file(). Requires a runtime File object."""

    def __repr__(self):
        return "WebSocketReplyFile()"


class WebSocketReplyImage(Action):
    """Send an image reply via WebSocketPlatform.reply_image(). Requires a runtime numpy ndarray."""

    def __repr__(self):
        return "WebSocketReplyImage()"


class WebSocketReplyDataframe(Action):
    """Send a DataFrame reply via WebSocketPlatform.reply_dataframe(). Requires a runtime pandas DataFrame."""

    def __repr__(self):
        return "WebSocketReplyDataframe()"


class WebSocketReplyPlotly(Action):
    """Send a Plotly figure reply via WebSocketPlatform.reply_plotly(). Requires a runtime plotly Figure."""

    def __repr__(self):
        return "WebSocketReplyPlotly()"


class GUIReplyAction(Action):
    """Action that sends a GUI (defined by the BESSER GUI metamodel) as a chat message reply.

    The GUI itself is a :class:`~besser.BUML.metamodel.gui.GUIModel` registered on the
    agent under ``gui_id`` (see :attr:`Agent.gui_models`); :meth:`Agent.validate` reports
    a reply whose ``gui_id`` is not registered.

    Args:
        gui_id (str): Key of the GUI in :attr:`Agent.gui_models`; also used as the id of
            the chat message that carries the GUI.
        persist (bool): Whether to persist GUI input values in the session.
        width (str, optional): CSS width for the GUI bubble.
        is_form (bool): When True the GUI is a form: submitting it emits a
            form-submission event that ``AgentState.when_form_submitted`` transitions react to.

    Attributes:
        gui_id (str): Key of the GUI in :attr:`Agent.gui_models`.
        persist (bool): Whether to persist form inputs in session.
        width (str | None): CSS width for the GUI bubble.
        is_form (bool): Whether this GUI is a form.
    """

    def __init__(
            self,
            gui_id: str,
            persist: bool = True,
            width: Optional[str] = None,
            is_form: bool = False,
    ):
        super().__init__()
        self.gui_id: str = gui_id
        self.persist: bool = persist
        self.width: Optional[str] = width
        self.is_form: bool = is_form

    def __repr__(self):
        return (
            f"GUIReplyAction(gui_id={self.gui_id!r}, persist={self.persist!r}, "
            f"width={self.width!r}, is_form={self.is_form!r})"
        )


class DBReply(_InputPromptConfig, Action):
    """Primitive action that represents fetching information from a database.

    Args:
        db_selection_type (str): Database selection mode. Supported values are ``default`` and ``custom``.
        db_custom_name (str, optional): Custom database identifier used when ``db_selection_type`` is ``custom``.
        db_query_mode (str): Query execution mode. Supported values are ``llm_query`` and ``sql``.
        db_operation (str): SQL operation restriction. Supported values are ``any``, ``select``, ``insert``,
            ``update`` and ``delete``.
        db_sql_query (str, optional): SQL query to run when ``db_query_mode`` is ``sql``.
        llm_name (str, optional): Name of the LLM that writes the query in ``llm_query`` mode.
        input_prompt_mode (str): How the LLM query request is built. One of
            :data:`VALID_INPUT_PROMPT_MODES`: ``'last_user_message'`` (default)
            or ``'custom'`` (uses *custom_input_prompt*, required then).
        custom_input_prompt (str, optional): Template used when *input_prompt_mode* is ``'custom'``.
        custom_input_prompt_use_session_vars (bool): When True, ``{key}`` placeholders in
            *custom_input_prompt* are replaced with ``session.get("key")``.
        store_in_session (str, optional): When set, the result is stored in the session under this key.
        send_reply (bool): When True (default) the result is sent to the user.

    Attributes:
        db_selection_type (str): Whether the default application database or a named custom database is used.
        db_custom_name (str | None): Name of the custom database when applicable.
        db_query_mode (str): How the query will be produced at runtime.
        db_operation (str): Which DB handler method must be used when executing the query.
        db_sql_query (str | None): Raw SQL query when SQL mode is selected.
        llm_name (str | None): Name of the LLM used in ``llm_query`` mode.
        input_prompt_mode (str): ``'last_user_message'`` or ``'custom'``.
        custom_input_prompt (str | None): Custom input template.
        custom_input_prompt_use_session_vars (bool): Session-var interpolation for the input.
        store_in_session (str | None): Session key to persist the result.
        send_reply (bool): Whether the result is sent to the user.
    """

    VALID_SELECTION_TYPES = {"default", "custom"}
    VALID_QUERY_MODES = {"llm_query", "sql"}
    VALID_OPERATIONS = {"any", "select", "insert", "update", "delete"}

    def __init__(
            self,
            db_selection_type: str = "default",
            db_custom_name: Optional[str] = None,
            db_query_mode: str = "llm_query",
            db_operation: str = "any",
            db_sql_query: Optional[str] = None,
            llm_name: Optional[str] = None,
            input_prompt_mode: str = 'last_user_message',
            custom_input_prompt: Optional[str] = None,
            custom_input_prompt_use_session_vars: bool = False,
            store_in_session: Optional[str] = None,
            send_reply: bool = True,
    ):
        super().__init__()

        normalized_selection_type = (db_selection_type or "default").strip().lower()
        if normalized_selection_type not in self.VALID_SELECTION_TYPES:
            raise ValueError(
                f"Unsupported db_selection_type '{db_selection_type}'. "
                f"Expected one of {sorted(self.VALID_SELECTION_TYPES)}."
            )

        normalized_query_mode = (db_query_mode or "llm_query").strip().lower()
        if normalized_query_mode not in self.VALID_QUERY_MODES:
            raise ValueError(
                f"Unsupported db_query_mode '{db_query_mode}'. "
                f"Expected one of {sorted(self.VALID_QUERY_MODES)}."
            )

        normalized_operation = (db_operation or "any").strip().lower()
        if normalized_operation not in self.VALID_OPERATIONS:
            raise ValueError(
                f"Unsupported db_operation '{db_operation}'. "
                f"Expected one of {sorted(self.VALID_OPERATIONS)}."
            )

        normalized_custom_name = (db_custom_name or "").strip() or None

        self.db_selection_type: str = normalized_selection_type
        self.db_custom_name: Optional[str] = normalized_custom_name
        self.db_query_mode: str = normalized_query_mode
        self.db_operation: str = normalized_operation
        self.db_sql_query: Optional[str] = db_sql_query
        self.llm_name: Optional[str] = llm_name
        self._init_input_prompt(input_prompt_mode, custom_input_prompt)
        self.custom_input_prompt_use_session_vars: bool = custom_input_prompt_use_session_vars
        self.store_in_session: Optional[str] = store_in_session
        self.send_reply: bool = send_reply

    def __repr__(self):
        return (
            "DBReply("
            f"db_selection_type={self.db_selection_type!r}, "
            f"db_custom_name={self.db_custom_name!r}, "
            f"db_query_mode={self.db_query_mode!r}, "
            f"db_operation={self.db_operation!r}, "
            f"db_sql_query={self.db_sql_query!r}, "
            f"llm_name={self.llm_name!r}, "
            f"input_prompt_mode={self.input_prompt_mode!r}, "
            f"custom_input_prompt={self.custom_input_prompt!r}, "
            f"custom_input_prompt_use_session_vars={self.custom_input_prompt_use_session_vars!r}, "
            f"store_in_session={self.store_in_session!r}, "
            f"send_reply={self.send_reply!r}"
            ")"
        )


class IntentClassifierConfiguration(ABC):
    """The Intent Classifier Configuration abstract class.

    This configuration is assigned to a state, allowing the customization of its intent classifier.

    This class serves as a template to implement intent classifier configurations for the different Intent Classifiers.
    """

    def __init__(self):
        pass


class SimpleIntentClassifierConfiguration(IntentClassifierConfiguration):
    """The Simple Intent Classifier Configuration class.

    Args:
        num_words (int): Max num of words to keep in the index of words
        num_epochs (int): Number of epochs to be run during training
        embedding_dim (int): Number of embedding dimensions to be used when embedding the words
        input_max_num_tokens (int): Max length for the vector representing a sentence
        discard_oov_sentences (bool): whether to automatically assign zero probabilities to sentences with all tokens
            being oov ones or not
        check_exact_prediction_match (bool): Whether to check for exact match between the sentence to predict and one of
            the training sentences or not
        activation_last_layer (str): The activation function of the last layer
        activation_hidden_layers (str): The activation function of the hidden layers
        lr (float): Learning rate for the optimizer

    Attributes:
        num_words (int): Max num of words to keep in the index of words
        num_epochs (int): Number of epochs to be run during training
        embedding_dim (int): Number of embedding dimensions to be used when embedding the words
        input_max_num_tokens (int): Max length for the vector representing a sentence
        discard_oov_sentences (bool): whether to automatically assign zero probabilities to sentences with all tokens
            being oov ones or not
        check_exact_prediction_match (bool): Whether to check for exact match between the sentence to predict and one of
            the training sentences or not
        activation_last_layer (str): The activation function of the last layer
        activation_hidden_layers (str): The activation function of the hidden layers
        lr (float): Learning rate for the optimizer
    """

    def __init__(
            self,
            num_words: int = 1000,
            num_epochs: int = 300,
            embedding_dim: int = 128,
            input_max_num_tokens: int = 15,
            discard_oov_sentences: bool = True,
            check_exact_prediction_match: bool = True,
            activation_last_layer: str = 'sigmoid',
            activation_hidden_layers: str = 'tanh',
            lr: float = 0.001,
    ):
        super().__init__()
        self.name = 'simple'
        self.num_words: int = num_words
        self.num_epochs: int = num_epochs
        self.embedding_dim: int = embedding_dim
        self.input_max_num_tokens: int = input_max_num_tokens
        self.discard_oov_sentences: bool = discard_oov_sentences
        self.check_exact_prediction_match: bool = check_exact_prediction_match
        self.activation_last_layer: str = activation_last_layer
        self.activation_hidden_layers: str = activation_hidden_layers
        self.lr: float = lr


class LLMSuite(Enum):
    """Enumeration of the available LLM suites."""

    openai = "openai"
    huggingface = "huggingface"
    huggingface_inference_api = "huggingface-inference-api"
    replicate = "replicate"
    ollama = "ollama"


class LLMIntentClassifierConfiguration(IntentClassifierConfiguration):
    """The LLM Intent Classifier Configuration class.

    Args:
        llm_suite (LLMSuite | None): the service provider from which we will
            load/access the LLM. Optional when ``llm_name`` is provided —
            in that case the suite is resolved from the named LLM's class.
        parameters (dict): the LLM parameters (this will vary depending on the suite and the LLM)
        use_intent_descriptions (bool): whether to include the intent descriptions in the LLM prompt
        use_training_sentences (bool): whether to include the intent training sentences in the LLM prompt
        use_entity_descriptions (bool): whether to include the entity descriptions in the LLM prompt
        use_entity_synonyms (bool): whether to include the entity value's synonyms in the LLM prompt
        llm_name (str, optional): Name of an LLM registered on the agent
            (via :meth:`Agent.new_llm`) that this classifier should use.

    Attributes:
        llm_suite (str | None): the service provider from which we will load/access the LLM
        parameters (dict): the LLM parameters (this will vary depending on the suite and the LLM)
        use_intent_descriptions (bool): whether to include the intent descriptions in the LLM prompt
        use_training_sentences (bool): whether to include the intent training sentences in the LLM prompt
        use_entity_descriptions (bool): whether to include the entity descriptions in the LLM prompt
        use_entity_synonyms (bool): whether to include the entity value's synonyms in the LLM prompt
        llm_name (str | None): Name of the registered LLM that this classifier should use.
    """

    def __init__(
            self,
            llm_suite: Optional[LLMSuite] = None,
            parameters: dict = None,
            use_intent_descriptions: bool = False,
            use_training_sentences: bool = False,
            use_entity_descriptions: bool = False,
            use_entity_synonyms: bool = False,
            llm_name: Optional[str] = None,
    ):
        super().__init__()
        self.llm_suite: Optional[str] = llm_suite.value if llm_suite is not None else None
        self.parameters: dict = parameters if parameters is not None else {}
        self.use_intent_descriptions: bool = use_intent_descriptions
        self.use_training_sentences: bool = use_training_sentences
        self.use_entity_descriptions: bool = use_entity_descriptions
        self.use_entity_synonyms: bool = use_entity_synonyms
        self.llm_name: Optional[str] = llm_name


class LLMWrapper(ABC):
    """The LLM Wrapper class.

    Args:
        name (str): the LLM name
        parameters (dict): the LLM parameters (this will vary depending on the LLM)
        global_context (str): the global context to be used in the LLM prompt

    Attributes:
        name (str): the LLM name
        parameters (dict): the LLM parameters (this will vary depending on the LLM)
        global_context (str): the global context to be used in the LLM prompt
    """

    def __init__(
            self,
            name: str,
            agent: 'Agent',
            parameters: dict,
            global_context: str = None
    ):
        self.name: str = name
        self.parameters: dict = parameters
        self.global_context: str = global_context
        self._user_context: dict = dict()
        self._user_contexts: dict = dict()

        agent.llms.append(self)

    def predict(self, message: str, parameters: dict = None,
                system_message: str = None) -> str:
        """Make a prediction, i.e., generate an output.

        Args:
            message (Any): the LLM input text
            session (Session): the ongoing session, can be None if no context needs to be applied
            parameters (dict): the LLM parameters to use in the prediction. If none is provided, the default LLM
                parameters will be used
            system_message (str): system message to give high priority context to the LLM

        Returns:
            str: the LLM output
        """
        return None

    def chat(self, parameters: dict = None, system_message: str = None) -> str:
        """Make a prediction, i.e., generate an output.

        This function can provide the chat history to the LLM for the output generation, simulating a conversation or
        remembering previous messages.

        Args:
            session (Session): the user session
            parameters (dict): the LLM parameters. If none is provided, the RAG's default value will be used
            system_message (str): system message to give high priority context to the LLM

        Returns:
            str: the LLM output
        """
        return None

    def add_user_context(self, context: str, context_name: str) -> None:
        """Add user-specific context.

        Args:
            session (Session): the ongoing session
            context (str): the user-specific context
            context_name (str): the key given to the specific user context
        """

    def remove_user_context(self, context_name: str) -> None:
        """Remove user-specific context.

        Args:
            session (Session): the ongoing session
            context_name (str): the key given to the specific user context
        """


class LLMHuggingFace(LLMWrapper):
    """A HuggingFace LLM wrapper.

    Normally, we consider an LLM in HuggingFace those models under the tasks ``text-generation`` or
    ``text2text-generation`` tasks (`more info <https://huggingface.co/tasks/text-generation>`_), but there could be
    exceptions for other tasks (which have not been tested in this class).

    Args:
        agent (Agent): the agent the LLM belongs to
        name (str): the LLM name
        parameters (dict): the LLM parameters
        num_previous_messages (int): for the chat functionality, the number of previous messages of the conversation
            to add to the prompt context (must be > 0).
        global_context (str): the global context to be provided to the LLM for each request


    Attributes:
        name (str): the LLM name
        parameters (dict): the LLM parameters
        num_previous_messages (int): for the chat functionality, the number of previous messages of the conversation
            to add to the prompt context (must be > 0).
        _global_context (str): the global context to be provided to the LLM for each request
    """

    def __init__(self, agent: 'Agent', name: str, parameters: dict, num_previous_messages: int = 1,
                 global_context: str = None):
        super().__init__(name, agent, parameters, global_context=global_context)
        self.agent: 'Agent' = agent
        self.num_previous_messages: int = num_previous_messages

    def set_model(self, name: str) -> None:
        """Set the LLM model name.

        Args:
            name (str): the new LLM name
        """
        self.name = name

    def set_num_previous_messages(self, num_previous_messages: int) -> None:
        """Set the number of previous messages to use in the chat functionality

        Args:
            num_previous_messages (int): the new number of previous messages
        """
        self.num_previous_messages = num_previous_messages


class LLMHuggingFaceAPI(LLMWrapper):
    """A HuggingFace LLM wrapper for HuggingFace's Inference API.

    Normally, we consider an LLM in HuggingFace those models under the tasks ``text-generation`` or
    ``text2text-generation`` tasks (`more info <https://huggingface.co/tasks/text-generation>`_), but there could be
    exceptions for other tasks (which have not been tested in this class).

    Args:
        agent (Agent): the agent the LLM belongs to
        name (str): the LLM name
        parameters (dict): the LLM parameters
        num_previous_messages (int): for the chat functionality, the number of previous messages of the conversation
            to add to the prompt context (must be > 0).
        global_context (str): the global context to be provided to the LLM for each request


    Attributes:
        name (str): the LLM name
        parameters (dict): the LLM parameters
        num_previous_messages (int): for the chat functionality, the number of previous messages of the conversation
            to add to the prompt context (must be > 0).
        _global_context (str): the global context to be provided to the LLM for each request
    """

    def __init__(self, agent: 'Agent', name: str, parameters: dict, num_previous_messages: int = 1,
                 global_context: str = None):
        super().__init__(name, agent, parameters, global_context=global_context)
        self.agent: 'Agent' = agent
        self.num_previous_messages: int = num_previous_messages

    def set_model(self, name: str) -> None:
        """Set the LLM model name.

        Args:
            name (str): the new LLM name
        """
        self.name = name

    def set_num_previous_messages(self, num_previous_messages: int) -> None:
        """Set the number of previous messages to use in the chat functionality

        Args:
            num_previous_messages (int): the new number of previous messages
        """
        self.num_previous_messages = num_previous_messages


class LLMOpenAI(LLMWrapper):
    """An LLM wrapper for OpenAI's LLMs through its API.

    Args:
        agent (Agent): the agent the LLM belongs to
        name (str): the LLM name
        parameters (dict): the LLM parameters
        num_previous_messages (int): for the chat functionality, the number of previous messages of the conversation
            to add to the prompt context (must be > 0).
        global_context (str): the global context to be provided to the LLM for each request

    Attributes:
        _nlp_engine (NLPEngine): the NLPEngine that handles the NLP processes of the agent the LLM belongs to
        name (str): the LLM name
        parameters (dict): the LLM parameters
        num_previous_messages (int): for the chat functionality, the number of previous messages of the conversation
            to add to the prompt context (must be > 0).
        _global_context (str): the global context to be provided to the LLM for each request
        _user_context (dict): user specific context to be provided to the LLM for each request
    """

    def __init__(self, agent: 'Agent', name: str, parameters: dict, num_previous_messages: int = 1,
                 global_context: str = None):
        super().__init__(name, agent, parameters, global_context=global_context)
        self.agent: 'Agent' = agent
        self.num_previous_messages: int = num_previous_messages

    def set_model(self, name: str) -> None:
        """Set the LLM model name.

        Args:
            name (str): the new LLM name
        """
        self.name = name

    def set_num_previous_messages(self, num_previous_messages: int) -> None:
        """Set the number of previous messages to use in the chat functionality

        Args:
            num_previous_messages (int): the new number of previous messages
        """
        self.num_previous_messages = num_previous_messages


class LLMReplicate(LLMWrapper):
    """An LLM wrapper for Replicate's LLMs through its API.

    Args:
        agent (Agent): the agent the LLM belongs to
        name (str): the LLM name
        parameters (dict): the LLM parameters
        num_previous_messages (int): for the chat functionality, the number of previous messages of the conversation
            to add to the prompt context (must be > 0)
        global_context (str): the global context to be provided to the LLM for each request

    Attributes:
        _nlp_engine (NLPEngine): the NLPEngine that handles the NLP processes of the agent the LLM belongs to
        name (str): the LLM name
        parameters (dict): the LLM parameters
        num_previous_messages (int): for the chat functionality, the number of previous messages of the conversation
            to add to the prompt context (must be > 0)
        _global_context (str): the global context to be provided to the LLM for each request
        _user_context (dict): user specific context to be provided to the LLM for each request
    """

    def __init__(self, agent: 'Agent', name: str, parameters: dict, num_previous_messages: int = 1,
                 global_context: str = None):
        super().__init__(name, agent, parameters, global_context=global_context)
        self.agent: 'Agent' = agent
        self.num_previous_messages: int = num_previous_messages

    def set_model(self, name: str) -> None:
        """Set the LLM model name.

        Args:
            name (str): the new LLM name
        """
        self.name = name

    def set_num_previous_messages(self, num_previous_messages: int) -> None:
        """Set the number of previous messages to use in the chat functionality

        Args:
            num_previous_messages (int): the new number of previous messages
        """
        self.num_previous_messages = num_previous_messages


class LLMOllama(LLMWrapper):
    """An LLM wrapper for locally hosted models served via Ollama.

    Args:
        agent (Agent): the agent the LLM belongs to
        name (str): the LLM name
        parameters (dict): the LLM parameters. Typically includes ``base_url``
            (default ``http://localhost:11434``) and ``model`` (e.g. ``"llama3"``).
        num_previous_messages (int): for the chat functionality, the number of previous
            messages of the conversation to add to the prompt context (must be > 0)
        global_context (str): the global context to be provided to the LLM for each request

    Attributes:
        name (str): the LLM name
        parameters (dict): the LLM parameters
        num_previous_messages (int): for the chat functionality, the number of previous
            messages of the conversation to add to the prompt context (must be > 0)
        _global_context (str): the global context to be provided to the LLM for each request
    """

    def __init__(self, agent: 'Agent', name: str, parameters: dict, num_previous_messages: int = 1,
                 global_context: str = None):
        super().__init__(name, agent, parameters, global_context=global_context)
        self.agent: 'Agent' = agent
        self.num_previous_messages: int = num_previous_messages

    def set_model(self, name: str) -> None:
        """Set the LLM model name.

        Args:
            name (str): the new LLM name
        """
        self.name = name

    def set_num_previous_messages(self, num_previous_messages: int) -> None:
        """Set the number of previous messages to use in the chat functionality

        Args:
            num_previous_messages (int): the new number of previous messages
        """
        self.num_previous_messages = num_previous_messages


class LLMMistral(LLMWrapper):
    """An LLM wrapper for Mistral AI models via Mistral's OpenAI-compatible API.

    Args:
        agent (Agent): the agent the LLM belongs to
        name (str): the LLM name / model identifier (e.g. ``"mistral-small-latest"``)
        parameters (dict): the LLM parameters
        num_previous_messages (int): for the chat functionality, the number of previous messages of the conversation
            to add to the prompt context (must be > 0)
        global_context (str): the global context to be provided to the LLM for each request

    Attributes:
        name (str): the LLM name
        parameters (dict): the LLM parameters
        num_previous_messages (int): number of previous messages used in chat
        _global_context (str): the global context to be provided to the LLM for each request
        _user_context (dict): user specific context to be provided to the LLM for each request
    """

    def __init__(self, agent: 'Agent', name: str, parameters: dict, num_previous_messages: int = 1,
                 global_context: str = None):
        super().__init__(name, agent, parameters, global_context=global_context)
        self.agent: 'Agent' = agent
        self.num_previous_messages: int = num_previous_messages

    def set_model(self, name: str) -> None:
        """Set the LLM model name.

        Args:
            name (str): the new LLM name
        """
        self.name = name

    def set_num_previous_messages(self, num_previous_messages: int) -> None:
        """Set the number of previous messages to use in the chat functionality

        Args:
            num_previous_messages (int): the new number of previous messages
        """
        self.num_previous_messages = num_previous_messages


class LLMDeepSeek(LLMWrapper):
    """An LLM wrapper for DeepSeek models via DeepSeek's OpenAI-compatible API.

    Args:
        agent (Agent): the agent the LLM belongs to
        name (str): the LLM name / model identifier (e.g. ``"deepseek-chat"``)
        parameters (dict): the LLM parameters
        num_previous_messages (int): for the chat functionality, the number of previous messages of the conversation
            to add to the prompt context (must be > 0)
        global_context (str): the global context to be provided to the LLM for each request

    Attributes:
        name (str): the LLM name
        parameters (dict): the LLM parameters
        num_previous_messages (int): number of previous messages used in chat
        _global_context (str): the global context to be provided to the LLM for each request
        _user_context (dict): user specific context to be provided to the LLM for each request
    """

    def __init__(self, agent: 'Agent', name: str, parameters: dict, num_previous_messages: int = 1,
                 global_context: str = None):
        super().__init__(name, agent, parameters, global_context=global_context)
        self.agent: 'Agent' = agent
        self.num_previous_messages: int = num_previous_messages

    def set_model(self, name: str) -> None:
        """Set the LLM model name.

        Args:
            name (str): the new LLM name
        """
        self.name = name

    def set_num_previous_messages(self, num_previous_messages: int) -> None:
        """Set the number of previous messages to use in the chat functionality

        Args:
            num_previous_messages (int): the new number of previous messages
        """
        self.num_previous_messages = num_previous_messages


class LLMGoogle(LLMWrapper):
    """An LLM wrapper for Google Gemini models via Google's OpenAI-compatible endpoint.

    Args:
        agent (Agent): the agent the LLM belongs to
        name (str): the LLM name / model identifier (e.g. ``"gemini-2.5-flash"``)
        parameters (dict): the LLM parameters
        num_previous_messages (int): for the chat functionality, the number of previous messages of the conversation
            to add to the prompt context (must be > 0)
        global_context (str): the global context to be provided to the LLM for each request

    Attributes:
        name (str): the LLM name
        parameters (dict): the LLM parameters
        num_previous_messages (int): number of previous messages used in chat
        _global_context (str): the global context to be provided to the LLM for each request
        _user_context (dict): user specific context to be provided to the LLM for each request
    """

    def __init__(self, agent: 'Agent', name: str, parameters: dict, num_previous_messages: int = 1,
                 global_context: str = None):
        super().__init__(name, agent, parameters, global_context=global_context)
        self.agent: 'Agent' = agent
        self.num_previous_messages: int = num_previous_messages

    def set_model(self, name: str) -> None:
        """Set the LLM model name.

        Args:
            name (str): the new LLM name
        """
        self.name = name

    def set_num_previous_messages(self, num_previous_messages: int) -> None:
        """Set the number of previous messages to use in the chat functionality

        Args:
            num_previous_messages (int): the new number of previous messages
        """
        self.num_previous_messages = num_previous_messages


class LLMMeta(LLMWrapper):
    """An LLM wrapper for Meta Llama models via Meta's hosted OpenAI-compatible API.

    Args:
        agent (Agent): the agent the LLM belongs to
        name (str): the LLM name / model identifier (e.g. ``"Llama-3.3-70B-Instruct"``)
        parameters (dict): the LLM parameters
        num_previous_messages (int): for the chat functionality, the number of previous messages of the conversation
            to add to the prompt context (must be > 0)
        global_context (str): the global context to be provided to the LLM for each request

    Attributes:
        name (str): the LLM name
        parameters (dict): the LLM parameters
        num_previous_messages (int): number of previous messages used in chat
        _global_context (str): the global context to be provided to the LLM for each request
        _user_context (dict): user specific context to be provided to the LLM for each request
    """

    def __init__(self, agent: 'Agent', name: str, parameters: dict, num_previous_messages: int = 1,
                 global_context: str = None):
        super().__init__(name, agent, parameters, global_context=global_context)
        self.agent: 'Agent' = agent
        self.num_previous_messages: int = num_previous_messages

    def set_model(self, name: str) -> None:
        """Set the LLM model name.

        Args:
            name (str): the new LLM name
        """
        self.name = name

    def set_num_previous_messages(self, num_previous_messages: int) -> None:
        """Set the number of previous messages to use in the chat functionality

        Args:
            num_previous_messages (int): the new number of previous messages
        """
        self.num_previous_messages = num_previous_messages


class LLMAnthropic(LLMWrapper):
    """An LLM wrapper for Anthropic Claude models using the native anthropic SDK.

    Args:
        agent (Agent): the agent the LLM belongs to
        name (str): the LLM name / model identifier (e.g. ``"claude-opus-5"``)
        parameters (dict): the LLM parameters
        num_previous_messages (int): for the chat functionality, the number of previous messages of the conversation
            to add to the prompt context (must be > 0)
        global_context (str): the global context to be provided to the LLM for each request

    Attributes:
        name (str): the LLM name
        parameters (dict): the LLM parameters
        num_previous_messages (int): number of previous messages used in chat
        _global_context (str): the global context to be provided to the LLM for each request
        _user_context (dict): user specific context to be provided to the LLM for each request
    """

    def __init__(self, agent: 'Agent', name: str, parameters: dict, num_previous_messages: int = 1,
                 global_context: str = None):
        super().__init__(name, agent, parameters, global_context=global_context)
        self.agent: 'Agent' = agent
        self.num_previous_messages: int = num_previous_messages

    def set_model(self, name: str) -> None:
        """Set the LLM model name.

        Args:
            name (str): the new LLM name
        """
        self.name = name

    def set_num_previous_messages(self, num_previous_messages: int) -> None:
        """Set the number of previous messages to use in the chat functionality

        Args:
            num_previous_messages (int): the new number of previous messages
        """
        self.num_previous_messages = num_previous_messages


class LLMQwen(LLMWrapper):
    """An LLM wrapper for Alibaba Qwen models via DashScope's OpenAI-compatible endpoint.

    Args:
        agent (Agent): the agent the LLM belongs to
        name (str): the LLM name / model identifier (e.g. ``"qwen-max"``)
        parameters (dict): the LLM parameters
        num_previous_messages (int): for the chat functionality, the number of previous messages of the conversation
            to add to the prompt context (must be > 0)
        global_context (str): the global context to be provided to the LLM for each request

    Attributes:
        name (str): the LLM name
        parameters (dict): the LLM parameters
        num_previous_messages (int): number of previous messages used in chat
        _global_context (str): the global context to be provided to the LLM for each request
        _user_context (dict): user specific context to be provided to the LLM for each request
    """

    def __init__(self, agent: 'Agent', name: str, parameters: dict, num_previous_messages: int = 1,
                 global_context: str = None):
        super().__init__(name, agent, parameters, global_context=global_context)
        self.agent: 'Agent' = agent
        self.num_previous_messages: int = num_previous_messages

    def set_model(self, name: str) -> None:
        """Set the LLM model name.

        Args:
            name (str): the new LLM name
        """
        self.name = name

    def set_num_previous_messages(self, num_previous_messages: int) -> None:
        """Set the number of previous messages to use in the chat functionality

        Args:
            num_previous_messages (int): the new number of previous messages
        """
        self.num_previous_messages = num_previous_messages


class LLMxAI(LLMWrapper):
    """An LLM wrapper for xAI Grok models via xAI's OpenAI-compatible API.

    Args:
        agent (Agent): the agent the LLM belongs to
        name (str): the LLM name / model identifier (e.g. ``"grok-3-mini"``)
        parameters (dict): the LLM parameters
        num_previous_messages (int): for the chat functionality, the number of previous messages of the conversation
            to add to the prompt context (must be > 0)
        global_context (str): the global context to be provided to the LLM for each request

    Attributes:
        name (str): the LLM name
        parameters (dict): the LLM parameters
        num_previous_messages (int): number of previous messages used in chat
        _global_context (str): the global context to be provided to the LLM for each request
        _user_context (dict): user specific context to be provided to the LLM for each request
    """

    def __init__(self, agent: 'Agent', name: str, parameters: dict, num_previous_messages: int = 1,
                 global_context: str = None):
        super().__init__(name, agent, parameters, global_context=global_context)
        self.agent: 'Agent' = agent
        self.num_previous_messages: int = num_previous_messages

    def set_model(self, name: str) -> None:
        """Set the LLM model name.

        Args:
            name (str): the new LLM name
        """
        self.name = name

    def set_num_previous_messages(self, num_previous_messages: int) -> None:
        """Set the number of previous messages to use in the chat functionality

        Args:
            num_previous_messages (int): the new number of previous messages
        """
        self.num_previous_messages = num_previous_messages


class LLMGroq(LLMWrapper):
    """An LLM wrapper for Groq-hosted models via Groq's OpenAI-compatible API.

    Args:
        agent (Agent): the agent the LLM belongs to
        name (str): the LLM name / model identifier (e.g. ``"llama-3.3-70b-versatile"``)
        parameters (dict): the LLM parameters
        num_previous_messages (int): for the chat functionality, the number of previous messages of the conversation
            to add to the prompt context (must be > 0)
        global_context (str): the global context to be provided to the LLM for each request

    Attributes:
        name (str): the LLM name
        parameters (dict): the LLM parameters
        num_previous_messages (int): number of previous messages used in chat
        _global_context (str): the global context to be provided to the LLM for each request
        _user_context (dict): user specific context to be provided to the LLM for each request
    """

    def __init__(self, agent: 'Agent', name: str, parameters: dict, num_previous_messages: int = 1,
                 global_context: str = None):
        super().__init__(name, agent, parameters, global_context=global_context)
        self.agent: 'Agent' = agent
        self.num_previous_messages: int = num_previous_messages

    def set_model(self, name: str) -> None:
        """Set the LLM model name.

        Args:
            name (str): the new LLM name
        """
        self.name = name

    def set_num_previous_messages(self, num_previous_messages: int) -> None:
        """Set the number of previous messages to use in the chat functionality

        Args:
            num_previous_messages (int): the new number of previous messages
        """
        self.num_previous_messages = num_previous_messages


class LLMTogether(LLMWrapper):
    """An LLM wrapper for Together AI-hosted models via Together's OpenAI-compatible API.

    Args:
        agent (Agent): the agent the LLM belongs to
        name (str): the LLM name / model identifier (e.g. ``"meta-llama/Llama-3.3-70B-Instruct-Turbo"``)
        parameters (dict): the LLM parameters
        num_previous_messages (int): for the chat functionality, the number of previous messages of the conversation
            to add to the prompt context (must be > 0)
        global_context (str): the global context to be provided to the LLM for each request

    Attributes:
        name (str): the LLM name
        parameters (dict): the LLM parameters
        num_previous_messages (int): number of previous messages used in chat
        _global_context (str): the global context to be provided to the LLM for each request
        _user_context (dict): user specific context to be provided to the LLM for each request
    """

    def __init__(self, agent: 'Agent', name: str, parameters: dict, num_previous_messages: int = 1,
                 global_context: str = None):
        super().__init__(name, agent, parameters, global_context=global_context)
        self.agent: 'Agent' = agent
        self.num_previous_messages: int = num_previous_messages

    def set_model(self, name: str) -> None:
        """Set the LLM model name.

        Args:
            name (str): the new LLM name
        """
        self.name = name

    def set_num_previous_messages(self, num_previous_messages: int) -> None:
        """Set the number of previous messages to use in the chat functionality

        Args:
            num_previous_messages (int): the new number of previous messages
        """
        self.num_previous_messages = num_previous_messages


class LLMOpenRouter(LLMWrapper):
    """An LLM wrapper for models accessed via OpenRouter's OpenAI-compatible API.

    OpenRouter provides a unified gateway to hundreds of models from many providers.

    Args:
        agent (Agent): the agent the LLM belongs to
        name (str): the LLM name / model identifier in OpenRouter format
            (e.g. ``"anthropic/claude-opus-4"``, ``"openai/gpt-4o"``)
        parameters (dict): the LLM parameters
        num_previous_messages (int): for the chat functionality, the number of previous messages of the conversation
            to add to the prompt context (must be > 0)
        global_context (str): the global context to be provided to the LLM for each request

    Attributes:
        name (str): the LLM name
        parameters (dict): the LLM parameters
        num_previous_messages (int): number of previous messages used in chat
        _global_context (str): the global context to be provided to the LLM for each request
        _user_context (dict): user specific context to be provided to the LLM for each request
    """

    def __init__(self, agent: 'Agent', name: str, parameters: dict, num_previous_messages: int = 1,
                 global_context: str = None):
        super().__init__(name, agent, parameters, global_context=global_context)
        self.agent: 'Agent' = agent
        self.num_previous_messages: int = num_previous_messages

    def set_model(self, name: str) -> None:
        """Set the LLM model name.

        Args:
            name (str): the new LLM name
        """
        self.name = name

    def set_num_previous_messages(self, num_previous_messages: int) -> None:
        """Set the number of previous messages to use in the chat functionality

        Args:
            num_previous_messages (int): the new number of previous messages
        """
        self.num_previous_messages = num_previous_messages


class RAGVectorStore:
    """Declarative description of a vector store used by a RAG pipeline.

    Args:
        embedding_provider (str): Identifier of the embedding backend (e.g., "openai", "huggingface").
        embedding_parameters (dict or None): Backend-specific parameters (API key placeholder, model name, etc.).
        persist_directory (str or None): Directory where the embedding index is stored.

    Attributes:
        embedding_provider (str): Provider used to build embeddings.
        embedding_parameters (dict): Provider specific parameters.
        persist_directory (str or None): Optional path used to persist vectors.
    """

    def __init__(self, embedding_provider: str, embedding_parameters: Optional[dict] = None, persist_directory: Optional[str] = None):
        self.embedding_provider: str = embedding_provider
        self.embedding_parameters: dict = embedding_parameters or {}
        self.persist_directory: Optional[str] = persist_directory


class RAGTextSplitter:
    """Declarative description of the chunking strategy used before indexing content."""

    def __init__(self, splitter_type: str, chunk_size: int, chunk_overlap: int):
        """Create a splitter definition.

        Args:
            splitter_type (str): The splitter implementation identifier (e.g., "recursive_character").
            chunk_size (int): Maximum characters per chunk.
            chunk_overlap (int): Characters shared between adjacent chunks.
        """

        self.splitter_type: str = splitter_type
        self.chunk_size: int = chunk_size
        self.chunk_overlap: int = chunk_overlap


class RAG(NamedElement):
    """Retrieval-Augmented Generation configuration bound to an agent.

    This models the minimal information required to generate code similar to::

        vector_store = Chroma(...)
        splitter = RecursiveCharacterTextSplitter(...)
        rag = RAG(
            agent=agent,
            vector_store=vector_store,
            splitter=splitter,
            llm_name='gpt-4o-mini',
            llm_prompt='Use only trusted corpus facts.',
            k=4,
            num_previous_messages=0,
        )

    Args:
        name (str): Logical name of the RAG resource.
        agent (Agent): Agent that owns the configuration.
        vector_store (RAGVectorStore): Vector store definition.
        splitter (RAGTextSplitter): Chunking strategy definition.
        llm_name (str): Identifier of the LLM used to synthesize answers.
        llm_prompt (str | None): Optional prefix instructions injected before each RAG prompt.
        k (int): Number of chunks retrieved per question.
        num_previous_messages (int): Conversation context depth forwarded to the LLM.
    """

    def __init__(
            self,
            name: str,
            agent: 'Agent',
            vector_store: RAGVectorStore,
            splitter: RAGTextSplitter,
            llm_name: str,
            llm_prompt: Optional[str] = None,
            k: int = 4,
            num_previous_messages: int = 0,
            use_hybrid_rag: bool = False,
            bm25_weight: float = 0.6,
    ):
        super().__init__(name)
        self.agent: 'Agent' = agent
        self.vector_store: RAGVectorStore = vector_store
        self.splitter: RAGTextSplitter = splitter
        self.llm_name: str = llm_name
        self.llm_prompt: Optional[str] = llm_prompt
        self.k: int = k
        self.num_previous_messages: int = num_previous_messages
        self.use_hybrid_rag: bool = use_hybrid_rag
        self.bm25_weight: float = bm25_weight


# --- Reasoning extension primitives -------------------------------------- #
#
# Mirror the runtime classes in baf.reasoning (Tool / Skill / Workspace) and
# baf.library.state.reasoning_state_library (the ReasoningState body factory).
# These classes are pure data carriers — they describe what should be
# generated in the BAF agent code, not how the runtime behaves.


class Tool(NamedElement):
    """A Python callable the agent's reasoning state can invoke.

    The metamodel stores the tool's source code as a string (similar to how
    ``CustomCodeAction`` stores user-supplied Python). The BAF generator
    pastes ``code`` into the output module verbatim and registers the
    callable on the agent via ``agent.new_tool(...)``.

    Args:
        name (str): the tool name (defaults to the callable's own name at
            runtime, but here we require it explicitly so the generator
            can produce a stable Python identifier).
        description (str): a short description shown to the LLM.
        code (str): the Python source defining the callable. Must define a
            top-level ``def`` whose name matches ``name``.

    Attributes:
        description (str): the description shown to the LLM.
        code (str): the Python source defining the callable.
    """

    def __init__(self, name: str, description: str = "", code: str = ""):
        super().__init__(name)
        self.description: str = description
        self.code: str = code

    def __repr__(self):
        return f"Tool(name={self.name!r})"


class Skill(NamedElement):
    """A markdown-based playbook the reasoning state injects into the system prompt.

    Args:
        name (str): the skill name. Surfaced to the LLM as the skill header.
        content (str): the markdown body of the skill.
        description (str | None): optional one-line description.

    Attributes:
        content (str): the markdown body of the skill.
        description (str | None): optional one-line description.
    """

    def __init__(self, name: str, content: str = "", description: Optional[str] = None):
        super().__init__(name)
        self.content: str = content
        self.description: Optional[str] = description

    def __repr__(self):
        return f"Skill(name={self.name!r})"


class Workspace(NamedElement):
    """A filesystem path the reasoning state can browse and (optionally) modify.

    The BAF runtime auto-registers ``list_directory`` / ``read_file`` tools
    on the agent the first time a workspace is added, plus
    ``write_file`` / ``create_file`` / ``delete_file`` when at least one
    workspace has ``writable=True``.

    Args:
        name (str): the workspace identifier (used by the LLM as the
            ``workspace`` argument when multiple workspaces are present).
        path (str): the workspace root path (absolute or relative to the
            generated agent's working directory).
        description (str | None): a short human-readable explanation of
            *what* the workspace contains. Strongly recommended.
        writable (bool): when False, mutating operations on this workspace
            raise ``WorkspaceError`` at runtime. Defaults to True.
        max_read_bytes (int): cap on ``read_file`` output. Defaults to
            ``200_000`` (matches the BAF runtime default).

    Attributes:
        path (str): the workspace root path.
        description (str | None): optional human-readable description.
        writable (bool): whether mutating operations are allowed.
        max_read_bytes (int): cap on ``read_file`` output.
    """

    def __init__(
        self,
        name: str,
        path: str = "",
        description: Optional[str] = None,
        writable: bool = True,
        max_read_bytes: int = 200_000,
    ):
        super().__init__(name)
        self.path: str = path
        self.description: Optional[str] = description
        self.writable: bool = writable
        self.max_read_bytes: int = max_read_bytes

    def __repr__(self):
        return f"Workspace(name={self.name!r}, writable={self.writable!r})"


class AgentSession(Session):
    """A user session in a agent execution.

    When a user starts interacting with a state machine, a session is assigned to him/her to store user related
    information, such as the current state of the agent or any custom variable. A session can be accessed from the body of
    the states to read/write user information. If a state machine does not have the concept of 'users' (i.e., there are
    no concurrent executions of the state machine, but a single one) then it could simply have 1 unique session.

    Attributes:
        id (str): Inherited from Session, the session id, which must unique among all state machine sessions
        current_state (str): Inherited from Session, the current state in the state machine for this session
        message (str): The last message sent to the agent by this session
        predicted_intent (IntentClassifierPrediction): The last predicted intent for this session
        file (File): The last file sent to the agent.
        chat_history (list[tuple[str, int]]): The session chat history
    """

    def __init__(self):
        super().__init__()
        self.message: str = None
        self.predicted_intent: IntentClassifierPrediction = None
        self.file: File = None
        self.chat_history: list[tuple[str, int]] = None

    def reply(self, message: str) -> None:
        """A agent message (usually a reply to a user message) is sent to the session platform to show it to the user.

        Args:
            message (str): the agent reply
        """
        pass


class Platform(ABC):
    """The platform abstract class.

    A platform defines the methods the agent can use to interact with a particular communication channel
    (e.g. Telegram, Slack...) for instance, sending and receiving messages.

    This class serves as a template to implement platforms.
    """

    def __init__(self):
        pass

    def reply(self, session: AgentSession, message: str) -> None:
        """Send a agent reply, i.e. a text message, to a specific user.

        Args:
            session (Session): the user session
            message (str): the message to send to the user
        """
        pass


class WebSocketPlatform(Platform):
    """The WebSocket Platform allows a agent to communicate with the users using the
    `WebSocket <https://en.wikipedia.org/wiki/WebSocket>`_ bidirectional communications protocol.
    """

    def __init__(self):
        super().__init__()

    def reply_file(self, session: AgentSession, file: File) -> None:
        """Send a file reply to a specific user

        Args:
            session (AgentSession): the user session
            file (File): the file to send
        """
        pass

    def reply_dataframe(self, session: AgentSession, df) -> None:
        """Send a DataFrame agent reply, i.e. a table, to a specific user.

        Args:
            session (AgentSession): the user session
            df (pandas.DataFrame): the message to send to the user
        """
        pass

    def reply_options(self, session: AgentSession, options: list[str], label: str = None):
        """Send a list of options as a reply. They can be used to let the user choose one of them

        Args:
            session (AgentSession): the user session
            options (list[str]): the list of options to send to the user
            label (str, optional): a text shown with the options (the UI's default if None)
        """
        pass

    def reply_plotly(self, session: AgentSession, plot) -> None:
        """Send a Plotly figure as a agent reply, to a specific user.

        Args:
            session (AgentSession): the user session
            plot (plotly.graph_objs.Figure): the message to send to the user
        """
        pass

    def reply_location(self, session: AgentSession, latitude: float, longitude: float) -> None:
        """Send a location reply to a specific user.

        Args:
            session (AgentSession): the user session
            latitude (str): the latitude of the location
            longitude (str): the longitude of the location
        """
        pass


class TelegramPlatform(Platform):
    """The Telegram Platform allows a agent to interact via Telegram."""

    def __init__(self):
        super().__init__()

    def reply_file(self, session: AgentSession, file: File, message: str = None) -> None:
        """Send a file reply to a specific user

        Args:
            session (AgentSession): the user session
            file (File): the file to send
            message (str, optional): message to be attached to file, 1024 char limit
        """
        pass

    def reply_image(self, session: AgentSession, file: File, message: str = None) -> None:
        """Send an image reply to a specific user

        Args:
            session (AgentSession): the user session
            file (File): the file to send (the image)
            message (str, optional): message to be attached to file, 1024 char limit
        """
        pass

    def reply_location(self, session: AgentSession, latitude: float, longitude: float) -> None:
        """Send a location reply to a specific user.

        Args:
            session (AgentSession): the user session
            latitude (str): the latitude of the location
            longitude (str): the longitude of the location
        """
        pass


class Entity(NamedElement):
    """Entities are used to specify the type of information to extract from user inputs. These entities are embedded in
    intent parameters.

    Args:
        name (str): Inherited from NamedElement, the entity's name

    Attributes:
        name (str): Inherited from NamedElement, represents the name of the entity.
        visibility (str): Inherited from NamedElement, represents the visibility of the entity.
    """

    def __init__(self, name: str):
        super().__init__(name)

    def __eq__(self, other):
        if type(other) is type(self):
            return self.name == other.name
        else:
            return False

    def __hash__(self):
        return hash(self.name)


class BaseEntityImpl(Enum):
    """All the available base entities."""

    number = "number_entity"
    datetime = "datetime_entity"
    any = "any_entity"


class BaseEntity(Entity):
    """Predefined entities, which are provided by the agent framework and do not need the user to define them.

    Args:
        name (BaseEntityImpl): the entity's name

    Attributes:
        name (str): Inherited from Entity, represents the name of the entity.
        visibility (str): Inherited from NamedElement, represents the visibility of the entity.
    """

    def __init__(self, name: BaseEntityImpl):
        super().__init__(name.value)


class EntityEntry:
    """Each one of the entries an entity consists of.

    Args:
        value (str): the entry value
        synonyms (list[str] or None): the value synonyms

    Attributes:
        value (str): the entry value
        synonyms (list[str]): The value synonyms
    """

    def __init__(self, value: str, synonyms: list[str]):
        super().__init__()
        self.value: str = value
        self.synonyms: list[str] = synonyms


class CustomEntity(Entity):
    """An entity with custom values.

    Args:
        name (str): the entity's name
        entries (list[EntityEntry]): the entity entries. If base_entity, there are no entries (i.e. None)
        description (str): a description of the entity, optional

    Attributes:
        name (str): Inherited from Entity, represents the name of the entity.
        visibility (str): Inherited from NamedElement, represents the visibility of the entity.
        description (str) : a description of the entity, optional
        entries (list[EntityEntry]): the entity entries
    """

    def __init__(self, name: str, description: str, entries: list[EntityEntry]):
        super().__init__(name)
        self.description: str = description
        self.entries: list[EntityEntry] = entries


class IntentParameter(NamedElement):
    """The intent parameter.

    An intent parameter is composed by a name, a fragment and an entity. The fragment is the intent's training sentence
    substring where an entity should be matched. E.g. in an intent with the training sentence
    "What is the weather in CITY?" we could define a parameter named "city" in the fragment "CITY" that should match
    with any value in the entity "city_entity" (previously defined)

    Args:
        name (str): the intent parameter name
        fragment (str): the fragment the intent's training sentences that is expected to match with the entity
        entity (Entity): the entity to be matched in this parameter

    Attributes:
        name (str): Inherited from NamedElement, represents the name of the intent parameter.
        visibility (str): Inherited from NamedElement, represents the visibility of the intent parameter.
        fragment (str): The fragment the intent's training sentences that is expected to match with the entity
        entity (Entity): The entity to be matched in this parameter
    """

    def __init__(self, name: str, fragment: str, entity: Entity):
        super().__init__(name)
        self.fragment: str = fragment
        self.entity: Entity = entity


class Intent(NamedElement):
    """Intents define the intentions or goals the user can express to a agent.

    An intent is defined by a set of training sentences representing the different ways a user could express an intention
    (e.g. "Hi", "Hello" for a Greetings intent) and/or with a description.

    Intents can also define parameters that are filled with information extracted from the user input using entities.

    Args:
        name (str): the intent's name
        training_sentences (list[str] or None): the intent's training sentences
        parameters (list[IntentParameter] or None): the intent's parameters
        description (str or None): a description of the intent, optional

    Attributes:
        name (str): Inherited from NamedElement, represents the name of the intent
        visibility (str): Inherited from NamedElement, represents the visibility of the intent
        description (str or None): a description of the intent, optional
        training_sentences (list[str]): The intent's training sentences
        parameters (list[IntentParameter]): The intent's parameters
    """

    def __init__(
            self,
            name: str,
            training_sentences: list[str] or None = None,
            parameters: list[IntentParameter] or None = None,
            description: str or None = None
    ):
        super().__init__(name)
        if parameters is None:
            parameters = []
        if training_sentences is None:
            training_sentences = []
        self.description: str = description
        self.training_sentences: list[str] = training_sentences
        self.parameters: list[IntentParameter] = parameters

    def __eq__(self, other):
        if type(other) is type(self):
            return self.name == other.name
        else:
            return False

    def __hash__(self):
        return hash(self.name)

    def parameter(self, name: str, fragment: str, entity: Entity):
        """Add a parameter to the list of intent parameters.

        Args:
            name (str): The name of the parameter.
            fragment (str): A description or fragment associated with the parameter.
            entity (Entity): The entity that this parameter is related to.

        Returns:
            Intent: Returns the instance of :class:`Intent` it was called on (i.e., self).
        """

        for parameter in self.parameters:
            if parameter.name == name:
                raise ValueError(f"An intent cannot have two parameters with the same name ({name})")
        self.parameters.append(IntentParameter(name, fragment, entity))
        return self


class DummyEvent(Event):
    """Represents a placeholder event."""

    def __init__(self):
        super().__init__(name='dummy_event')


class WildcardEvent(Event):
    """Wildcard event. Can be used to match any event in a transition."""

    def __init__(self):
        super().__init__(name='any_event')


class ReceiveMessageEvent(Event):
    """This event checks if a message is received from the user.

    Args:
        message (str): The message to be checked

    Attributes:
        name (str): Inherited from Event, represents the name of the event.
        visibility (str): Inherited from Event, represents the visibility of the event.
        type (Type): Inherited from Event, represents the type of the event.
        is_abstract (bool): Inherited from Event, indicates if the event is abstract.
        parameters (set[structural.Parameter]): Inherited from Event, the set of parameters for the event.
        owner (Type): Inherited from Event, the type that owns the property.
        code (str): Inherited from Event, code of the event.
    """

    def __init__(self, message: str):
        super().__init__('receive_message')
        self.message: Any = message


class ReceiveTextEvent(ReceiveMessageEvent):
    """Event for receiving text messages. Supports intent prediction.

    Args:
        text (str): the received message content
        session_id (str): the id of the session the event was sent to (can be none)
        human (bool): indicates if the sender is human. Defaults to True

    Attributes:
        _name (str): the name of the event
        predicted_intent (IntentClassifierPrediction): the predicted intent for the event message
    """

    def __init__(self, text: str = None):
        super().__init__(message=text)
        self._name = 'receive_message_text'
        self.predicted_intent: IntentClassifierPrediction = None

    def log(self):
        return f'{self._name} ({self.message})'


class ReceiveJSONEvent(ReceiveMessageEvent):
    """Event for receiving JSON messages.

    Args:
        payload (dict): the received message content
        session_id (str): the id of the session the event was sent to (can be none)
        human (bool): indicates if the sender is human. Defaults to False

    Attributes:
        _name (str): the name of the event
    """

    def __init__(self, payload: dict = None):
        if payload is None:
            payload = {}
        super().__init__(message=json.dumps(payload))
        self._name = 'receive_message_json'


class ReceiveFileEvent(Event):
    """Event for receiving files.

    Args:
        file (File): the received file
        session_id (str): the id of the session the event was sent to (can be none)
        human (bool): indicates if the sender is human. Defaults to True

    Attributes:
        file (File): the received file
        human (bool): indicates if the sender is human. Defaults to True
    """

    def __init__(self, file: File = None):
        super().__init__(name='receive_file')
        self.file: File = file


class GUIEvent(Event):
    """Event triggered by user interaction with a GUI component (e.g. button click, form submit).

    Args:
        message_id (str, optional): The id of the AgentGUI chat message that originated this event.
            When set, only interactions from the GUI with that id trigger this event.

    Attributes:
        message_id (str | None): The AgentGUI message id filter.
    """

    def __init__(self, message_id: Optional[str] = None):
        super().__init__(name='gui_event')
        self.message_id: Optional[str] = message_id


class FormSubmitMatcher(Condition):
    """Condition that matches a GUI form submission event, optionally filtered to a specific form.

    Args:
        form_id (str, optional): The gui_id of the AgentGUI form whose submissions should trigger
            this transition. If None, any form submission matches.

    Attributes:
        form_id (str | None): The form GUI id filter.
    """

    def __init__(self, form_id: Optional[str] = None):
        super().__init__('form_submitted', None)
        self.form_id: Optional[str] = form_id


class IntentMatcher(Condition):
    """This event checks if 2 intents are the same (returning True, and False otherwise), used for intent matching
    checking.

    Args:
        intent (Intent): The reference intent to compare with the target intent

    Attributes:
        name (str): Inherited from Event, represents the name of the event.
        visibility (str): Inherited from Event, represents the visibility of the event.
        type (Type): Inherited from Event, represents the type of the event.
        is_abstract (bool): Inherited from Event, indicates if the event is abstract.
        parameters (set[structural.Parameter]): Inherited from Event, the set of parameters for the event.
        owner (Type): Inherited from Event, the type that owns the property.
        code (str): Inherited from Event, code of the event.
        intent (Intent): The reference intent to compare with the target intent
    """

    def __init__(self, intent: Intent):
        super().__init__('intent_matched', None)
        self.intent: Intent = intent


class VariableOperationMatcher(Condition):
    """This event checks if for a specific comparison operation, using a stored session value
    and a given target value, returns true (e.g., 'temperature' > 30, where var_name = 'temperature',
    operation = `op.greater` and target = 30)

    Args:
        var_name (str): The variable name (stored in the user session)
        operation (Callable[[Any, Any], bool]): The operation function
        target (Any): The target value

    Attributes:
        name (str): Inherited from Event, represents the name of the event.
        visibility (str): Inherited from Event, represents the visibility of the event.
        type (Type): Inherited from Event, represents the type of the event.
        is_abstract (bool): Inherited from Event, indicates if the event is abstract.
        parameters (set[structural.Parameter]): Inherited from Event, the set of parameters for the event.
        owner (Type): Inherited from Event, the type that owns the property.
        code (str): Inherited from Event, code of the event.
        var_name (str): The variable name (stored in the user session)
        operation (Callable[[Any, Any], bool]): The operation function
        target (Any): The target value
    """

    def __init__(self, var_name: str, operation: Callable[[Any, Any], bool], target: Any):
        super().__init__('variable_matches_operation', None)
        self.var_name: str = var_name
        self.operation: Callable[[Any, Any], bool] = operation
        self.target: Any = target


class FileTypeMatcher(Condition):
    """This event only returns True if a user just sent a file.

    Args:
        allowed_types (list[str]): The file types that will be considered in the event

    Attributes:
        name (str): Inherited from Event, represents the name of the event.
        visibility (str): Inherited from Event, represents the visibility of the event.
        type (Type): Inherited from Event, represents the type of the event.
        is_abstract (bool): Inherited from Event, indicates if the event is abstract.
        parameters (set[structural.Parameter]): Inherited from Event, the set of parameters for the event.
        owner (Type): Inherited from Event, the type that owns the property.
        code (str): Inherited from Event, code of the event.
        allowed_types (list[str]): The file types that will be considered in the event
    """

    def __init__(self, allowed_types: list[str] or str = None):
        super().__init__('file_matches_types', None)
        self.allowed_types: list[str] or str = allowed_types


# should this not be an event?
class Auto(Condition):
    """This condition always returns True.

    Attributes:
        name (str): Inherited from Event, represents the name of the event.
        visibility (str): Inherited from Event, represents the visibility of the event.
        type (Type): Inherited from Event, represents the type of the event.
        is_abstract (bool): Inherited from Event, indicates if the event is abstract.
        parameters (set[structural.Parameter]): Inherited from Event, the set of parameters for the event.
        owner (Type): Inherited from Event, the type that owns the property.
        code (str): Inherited from Event, code of the event.
    """

    def __init__(self):
        super().__init__('auto', None)


class AgentState(State):
    """A agent state.

    Args:
        agent (Agent): the agent the state belongs to
        name (str): the state name
        initial (bool): whether the state is initial or not

    Attributes:
        name (str): Inherited from State, the state name
        visibility (str): Inherited from State, determines the kind of visibility of the state (public as default).
        sm (StateMachine): Inherited from State, the state machine the state belongs to
        initial (bool): Inherited from State, whether the state is initial or not
        transitions (list[Transition]): Inherited from State, the state's transitions to other states
        body (Body): Inherited from State, the body of the state
        fallback_body (Body): Inherited from State, the fallback body of the state
        _transition_counter (int): Inherited from State, count the number of transitions of this state. Used to name the transitions.
    """

    def __init__(
            self,
            agent: 'Agent',
            name: str,
            initial: bool = False,
            ic_config: IntentClassifierConfiguration or None = None
    ):
        super().__init__(agent, name, initial)
        self.agent: 'Agent' = agent
        self.ic_config: IntentClassifierConfiguration = ic_config
        self.intents: list[Intent] = []

    def set_global(self, intent: Intent):
        """Set state as globally accessible state.

        Args:
            intent (Intent): the intent that should trigger the jump to the global state
        """
        self.agent.global_initial_states.append((self, intent))

    def go_to(self, dest: 'AgentState') -> None:
        """Create a new `auto` transition on this state.

        This transition needs no event to be triggered, which means that when the agent moves to a state
        that has an `auto` transition, the agent will move to the transition's destination state
        unconditionally without waiting for user input. This transition cannot be combined with other
        transitions.

        Args:
            dest (AgentState): the destination state
        """
        transition_builder: TransitionBuilder = TransitionBuilder(source=self, event=None, conditions=[Auto()])
        transition_builder.go_to(dest)

    def when_intent_matched(self, intent: Intent) -> TransitionBuilder:
        """Start the definition of an "intent matching" transition on this state.

        Args:
            intent (Intent): the target intent for the transition to be triggered

        Returns:
            TransitionBuilder: the transition builder
        """
        if intent in self.intents:
            raise ValueError(f"Duplicated intent matching transition in a state ({intent.name}).")
        if intent not in self.agent.intents:
            raise ValueError(f"Intent {intent.name} not found")
        self.intents.append(intent)
        event: ReceiveTextEvent = ReceiveTextEvent()
        condition: Condition = IntentMatcher(intent)
        transition_builder: TransitionBuilder = TransitionBuilder(source=self, event=event, conditions=[condition])
        return transition_builder

    def when_no_intent_matched(self) -> TransitionBuilder:
        event: ReceiveTextEvent = ReceiveTextEvent()
        condition: Condition = IntentMatcher(Intent("fallback_intent"))
        transition_builder: TransitionBuilder = TransitionBuilder(source=self, event=event, conditions=[condition])
        return transition_builder

    def when_variable_matches_operation(
            self,
            var_name: str,
            operation: Callable[[Any, Any], bool],
            target: Any,
    ) -> TransitionBuilder:
        """Start the definition of a "variable matching operator" transition on this state.

        This transition evaluates if (variable operator target_value) is satisfied. For instance, "age > 18".

        Args:
            var_name (str): the name of the variable to evaluate. The variable must exist in the user session
            operation (Callable[[Any, Any], bool]): the operation to apply to the variable and the target value. It
                gets as arguments the variable and the target value, and returns a boolean value
            target (Any): the target value to compare with the variable

        Returns:
            TransitionBuilder: the transition builder
        """
        condition: Condition = VariableOperationMatcher(var_name, operation, target)
        transition_builder: TransitionBuilder = TransitionBuilder(source=self, conditions=[condition])
        return transition_builder

    def when_file_received(self, allowed_types: list[str] or str = None) -> TransitionBuilder:
        """Start the definition of a "file received" transition on this state.

        Args:
            allowed_types (list[str] or str): the file types to consider for this transition. List of strings or just 1
                string are valid values

        Returns:
            TransitionBuilder: the transition builder
        """
        event = ReceiveFileEvent()
        transition_builder: TransitionBuilder = TransitionBuilder(source=self, event=event, conditions=[FileTypeMatcher(allowed_types)])
        return transition_builder

    def when_form_submitted(self, form_id: Optional[str] = None) -> TransitionBuilder:
        """Start the definition of a "form submitted" transition on this state.

        Triggered when the user submits a GUI form. If ``form_id`` is provided, only submissions
        from the GUI with that id will trigger the transition.

        Args:
            form_id (str, optional): The gui_id of the AgentGUI form whose submissions should trigger
                this transition. If None, any form submission triggers this transition.

        Returns:
            TransitionBuilder: the transition builder
        """
        event: GUIEvent = GUIEvent(message_id=form_id)
        condition: FormSubmitMatcher = FormSubmitMatcher(form_id)
        return TransitionBuilder(source=self, event=event, conditions=[condition])

    def when_event(self, event: Event) -> TransitionBuilder:
        """Start the definition of a transition triggered by a custom event.

        Args:
            event (Event): Event instance used to trigger the transition.

        Returns:
            TransitionBuilder: the transition builder
        """
        return TransitionBuilder(source=self, event=event)

    def when_condition(self, condition: Condition) -> TransitionBuilder:
        """Start the definition of a transition triggered by a custom condition.

        Args:
            condition (Condition): Condition instance evaluated by the transition.

        Returns:
            TransitionBuilder: the transition builder
        """
        return TransitionBuilder(source=self, conditions=[condition])


class ReasoningState(AgentState):
    """A predefined state whose body runs an LLM-driven plan→act→observe loop.

    The body is supplied automatically at code-generation time (via the
    BAF ``new_reasoning_state(...)`` factory) — this metamodel class only
    captures the configuration knobs that flow into that factory plus the
    LLM driving the loop.

    Args:
        agent (Agent): the agent the state belongs to.
        name (str): the state name.
        llm (str | None): the name of the LLM that drives the reasoning
            loop. This is a free-form identifier — the state does not
            require the LLM to be registered on the agent's ``llms`` list;
            code generation will instantiate an LLM with this name.
            May be ``None`` during incremental model construction (e.g.
            while the diagram is being built).
        initial (bool): whether this is the agent's initial state.
        max_steps (int): maximum LLM turns per user message.
        enable_task_planning (bool): when True, expose the built-in
            ``add_tasks`` / ``complete_task`` / ``skip_task`` tools and
            require all tasks to be resolved before a final answer is
            accepted.
        stream_steps (bool): forward intermediate step events to the
            session's platform (if it supports
            ``reply_reasoning_step``).
        system_prompt (str | None): optional override for the base system
            prompt. ``None`` keeps the BAF default.
        fallback_message (str | None): optional override for the message
            sent when ``max_steps`` is exhausted. ``None`` keeps the BAF
            default.

    Attributes:
        llm (str | None): name of the LLM driving the loop.
        max_steps (int): maximum LLM turns per user message.
        enable_task_planning (bool): whether to expose the planning tools.
        stream_steps (bool): whether to stream intermediate events.
        system_prompt (str | None): optional system prompt override.
        fallback_message (str | None): optional fallback override.
    """

    def __init__(
        self,
        agent: 'Agent',
        name: str,
        llm: Optional[str] = None,
        initial: bool = False,
        max_steps: int = 8,
        enable_task_planning: bool = True,
        stream_steps: bool = True,
        system_prompt: Optional[str] = None,
        fallback_message: Optional[str] = None,
    ):
        super().__init__(agent, name, initial)
        if llm is not None and not isinstance(llm, str):
            llm = getattr(llm, "name", None)
        self.llm: Optional[str] = llm
        self.max_steps: int = int(max_steps)
        self.enable_task_planning: bool = bool(enable_task_planning)
        self.stream_steps: bool = bool(stream_steps)
        self.system_prompt: Optional[str] = system_prompt
        self.fallback_message: Optional[str] = fallback_message

    def set_body(self, body):
        """Reasoning states use the predefined :func:`new_reasoning_state`
        body — a hand-written body would be ignored at generation time."""
        raise ValueError(
            f"ReasoningState '{self.name}' does not accept a hand-written "
            f"body; the body is provided by new_reasoning_state(...) at "
            f"code-generation time."
        )

    def set_fallback_body(self, body):
        """ReasoningState does not accept a fallback body either — the
        reasoning loop has its own ``fallback_message`` knob."""
        raise ValueError(
            f"ReasoningState '{self.name}' does not accept a fallback "
            f"body; configure ``fallback_message`` instead."
        )

    def __repr__(self):
        return (f"ReasoningState(name={self.name!r}, llm={self.llm!r}, "
                f"max_steps={self.max_steps}, "
                f"enable_task_planning={self.enable_task_planning})")


class Agent(StateMachine):
    """A agent model.

    Args:
        name (str): the agent name
        metadata (Metadata): Metadata information for the agent, such as its description (None as default).

    Attributes:
        name (str): Inherited from StateMachine, represents the name of the agent.
        metadata (Metadata): Inherited from StateMachine, metadata information for the agent (None as default).
        visibility (str): Inherited from StateMachine, determines the kind of visibility of the agent (public as default).
        states (list[state_machine.State]): Inherited from StateMachine, the states of the agent
        properties (list[ConfigProperty]): Inherited from StateMachine, the configuration properties of the agent.
        platforms (list[Platform]): The agent platforms.
        default_ic_config (IntentClassifierConfiguration): the intent classifier configuration used by default for the
            agent states.
        intents (list[Intent]): The agent intents.
        entities (list[Entity]): The agent entities.
        global_initial_states (list[state_machine.State, Intent]): List of tuples of initial global states and their
            triggering intent
        gui_models (dict[str, GUIModel]): The GUIs the agent can send as chat replies, keyed by gui id. A
            :class:`GUIReplyAction` references one of these keys through its ``gui_id``.
    """

    def __init__(self, name: str, metadata: Metadata = None):
        super().__init__(name, metadata=metadata)
        self.platforms: list[Platform] = []
        self.default_ic_config: IntentClassifierConfiguration = None
        self.intents: list[Intent] = []
        self.entities: list[Entity] = []
        self.global_initial_states: list[tuple[AgentState, Intent]] = []
        self.llms: list[LLMWrapper] = []
        self.default_llm_name: Optional[str] = None
        self.rags: list[RAG] = []
        # Reasoning extension primitives — see baf.reasoning at runtime.
        self.tools: list[Tool] = []
        self.skills: list[Skill] = []
        self.workspaces: list[Workspace] = []
        self.gui_models: dict[str, GUIModel] = {}

    @property
    def gui_models(self) -> dict[str, GUIModel]:
        """dict[str, GUIModel]: The agent GUIs keyed by gui id (referenced by ``GUIReplyAction.gui_id``)."""
        return self._gui_models

    @gui_models.setter
    def gui_models(self, gui_models: dict[str, GUIModel]):
        """dict[str, GUIModel]: Replace the agent GUIs. Keys must be non-empty strings, values GUIModels."""
        if not isinstance(gui_models, dict):
            raise TypeError(f"gui_models must be a dict[str, GUIModel], got {type(gui_models).__name__}.")
        for gui_id, gui_model in gui_models.items():
            self._check_gui_entry(gui_id, gui_model)
        self._gui_models = dict(gui_models)

    @staticmethod
    def _check_gui_entry(gui_id: str, gui_model: GUIModel) -> None:
        if not isinstance(gui_id, str) or not gui_id.strip():
            raise ValueError(f"A GUI id must be a non-empty string, got {gui_id!r}.")
        if not isinstance(gui_model, GUIModel):
            raise TypeError(
                f"The GUI registered under '{gui_id}' must be a GUIModel, got {type(gui_model).__name__}."
            )

    def add_gui_model(self, gui_id: str, gui_model: GUIModel) -> GUIModel:
        """Register a GUI the agent can send as a chat reply.

        Args:
            gui_id (str): The id :class:`GUIReplyAction` uses to reference this GUI.
            gui_model (GUIModel): The GUI definition.

        Returns:
            GUIModel: the registered GUI model.
        """
        self._check_gui_entry(gui_id, gui_model)
        if gui_id in self._gui_models:
            raise ValueError(f"A GUI with id '{gui_id}' is already registered on agent '{self.name}'.")
        self._gui_models[gui_id] = gui_model
        return gui_model

    def validate(self, raise_exception: bool = True, check_auto_transitions: bool = True) -> dict:
        """
        Validate the agent model according to agent constraints.

        Args:
            raise_exception (bool): If True, raise ValueError when validation fails.
            check_auto_transitions (bool): If False, leave out the rule of
                :meth:`auto_transition_problems`, for a model that is exported or
                converted rather than run.

        Returns:
            dict: Validation result with success flag, errors, and warnings.
        """
        errors: list[str] = []
        warnings: list[str] = []

        self._validate_state_intent_name_collisions(errors)
        self._validate_transition_intent_references(errors)
        if check_auto_transitions:
            errors.extend(self.auto_transition_problems())
        self._validate_reasoning_primitives(errors, warnings)
        self._validate_llm_references(errors, warnings)
        self._validate_gui_references(errors)

        result = {"success": len(errors) == 0, "errors": errors, "warnings": warnings}
        if errors and raise_exception:
            raise ValueError("\n".join(errors))
        return result

    def _validate_state_intent_name_collisions(self, errors: list[str]):
        """Ensure state names and intent names do not overlap in the same agent."""
        state_names: dict[str, str] = {}
        intent_names: dict[str, str] = {}

        for state in self.states:
            if not isinstance(state.name, str):
                continue
            normalized_name = state.name.strip()
            if not normalized_name:
                continue
            state_names.setdefault(normalized_name.casefold(), normalized_name)

        for intent in self.intents:
            if not isinstance(intent.name, str):
                continue
            normalized_name = intent.name.strip()
            if not normalized_name:
                continue
            intent_names.setdefault(normalized_name.casefold(), normalized_name)

        overlapping_names = sorted(set(state_names.keys()) & set(intent_names.keys()))
        for overlap_name in overlapping_names:
            display_name = state_names.get(overlap_name) or intent_names.get(overlap_name) or overlap_name
            errors.append(
                f"State and intent names must be different. '{display_name}' is used by both a state and an intent."
            )

    def auto_transition_problems(self) -> list[str]:
        """An `auto` transition must be the only transition of its state (BAF raises
        ``ConflictingAutoTransitionError`` otherwise): it fires unconditionally, so a second
        one could not be told apart from the first and any other transition could never run.
        A state shared by several flows should use conditional transitions (e.g. a custom
        condition) instead. Returns one message per state that breaks the rule."""
        errors: list[str] = []
        for state in self.states:
            auto_destinations = []
            for transition in state.transitions:
                conditions = transition.conditions
                condition_items = conditions if isinstance(conditions, list) else [conditions]
                if any(isinstance(condition, Auto) for condition in condition_items):
                    auto_destinations.append(transition.dest.name)
            other_transitions = len(state.transitions) - len(auto_destinations)
            if len(auto_destinations) > 1:
                errors.append(
                    f"State '{state.name}' has {len(auto_destinations)} 'auto' transitions "
                    f"(to {', '.join(repr(name) for name in auto_destinations)}); a state can have only one. "
                    "Use transitions with a condition instead, e.g. a custom condition that checks a "
                    "session variable set by the state you came from."
                )
            elif auto_destinations and other_transitions:
                errors.append(
                    f"State '{state.name}' has an 'auto' transition (to {auto_destinations[0]!r}) next to "
                    f"{other_transitions} other transition(s); an 'auto' transition fires at once, so it must be "
                    "the only transition of its state. Use 'when_no_intent_matched' for \"anything else\", "
                    "or remove the 'auto' transition."
                )
        return errors

    def _validate_transition_intent_references(self, errors: list[str]):
        """Ensure intent-matching transitions only reference intents defined in the agent."""
        defined_intents = {
            intent.name.strip().casefold()
            for intent in self.intents
            if isinstance(intent.name, str) and intent.name.strip()
        }

        for state in self.states:
            for transition in state.transitions:
                conditions = transition.conditions
                if conditions is None:
                    continue

                if isinstance(conditions, list):
                    condition_items = conditions
                else:
                    condition_items = [conditions]

                for condition in condition_items:
                    if not isinstance(condition, IntentMatcher):
                        continue

                    intent = getattr(condition, "intent", None)
                    intent_name = getattr(intent, "name", None)
                    if not isinstance(intent_name, str):
                        continue

                    normalized_intent_name = intent_name.strip().casefold()
                    if not normalized_intent_name:
                        continue

                    if normalized_intent_name == "fallback_intent":
                        continue

                    if normalized_intent_name not in defined_intents:
                        errors.append(
                            f"Transition from '{state.name}' to '{transition.dest.name}' references intent "
                            f"'{intent_name}' which is not defined in agent '{self.name}'."
                        )

    def new_state(self,
                  name: str,
                  initial: bool = False,
                  ic_config: IntentClassifierConfiguration or None = None
                  ) -> AgentState:
        """Create a new state in the agent.

        Args:
            name (str): the state name. It must be unique in the agent.
            initial (bool): whether the state is initial or not. A agent must have 1 initial state.
            ic_config (IntentClassifierConfiguration or None): the intent classifier configuration for the state.
                If None is provided, the agent's default one will be assigned to the state.

        Returns:
            AgentState: the state
        """
        new_state = AgentState(self, name, initial, ic_config)
        if new_state in self.states:
            raise ValueError(f"Duplicated state in agent ({new_state.name})")
        if initial and self.initial_state():
            raise ValueError("A agent must have exactly 1 initial state")
        if not initial and not self.states:
            raise ValueError("The first state of a agent must be initial")
        self.states.append(new_state)
        return new_state

    def add_intent(self, intent: Intent) -> Intent:
        """Add an intent to the agent.

        Args:
            intent (Intent): the intent to add

        Returns:
            Intent: the added intent
        """
        if intent in self.intents:
            raise ValueError(f"A agent cannot have two intents with the same name ({intent.name}).")
        self.intents.append(intent)
        return intent

    def new_intent(self,
                   name: str,
                   training_sentences: list[str] or None = None,
                   parameters: list[IntentParameter] or None = None,
                   description: str or None = None,
                   ) -> Intent:
        """Create a new intent in the agent.

        Args:
            name (str): the intent name. It must be unique in the agent
            training_sentences (list[str] or None): the intent's training sentences
            parameters (list[IntentParameter] or None): the intent parameters, optional
            description (str or None): a description of the intent, optional

        Returns:
            Intent: the intent
        """
        new_intent = Intent(name, training_sentences, parameters, description)
        if new_intent in self.intents:
            raise ValueError(f"A agent cannot have two intents with the same name ({new_intent.name}).")
        self.intents.append(new_intent)
        return new_intent

    def add_entity(self, entity: Entity) -> Entity:
        """Add an entity to the agent.

        Args:
            entity (Entity): the entity to add

        Returns:
            Entity: the added entity
        """
        if entity in self.entities:
            raise ValueError(f"A agent cannot have two entities with the same name ({entity.name}).")
        self.entities.append(entity)
        return entity

    def new_entity(self,
                   name: BaseEntityImpl or str,
                   base_entity: bool = False,
                   entries: dict[str, list[str]] or None = None,
                   description: str or None = None
                   ) -> Entity:
        """Create a new entity in the agent.

        Args:
            name (str): the entity name. It must be unique in the agent
            base_entity (bool): whether the entity is a base entity or not (i.e. a custom entity)
            entries (dict[str, list[str]] or None): the entity entries
            description (str or None): a description of the entity, optional

        Returns:
            Entity: the entity
        """
        if base_entity:
            new_entity = BaseEntity(name)
        else:
            entity_entries = []
            for value, synonyms in entries.items():
                entity_entries.append(EntityEntry(value, synonyms))
            new_entity = CustomEntity(name, description, entity_entries)
        if new_entity in self.entities:
            raise ValueError(f"A agent cannot have two entities with the same name ({new_entity.name}).")
        self.entities.append(new_entity)
        return new_entity

    # Mapping from the public ``provider`` keyword (used in the WME and the
    # generator template) to the matching :class:`LLMWrapper` subclass.
    _LLM_PROVIDERS: dict[str, type] = {}  # populated below the class definition

    def new_llm(
            self,
            name: str,
            provider: str = "openai",
            parameters: Optional[dict] = None,
            num_previous_messages: int = 1,
            global_context: Optional[str] = None,
    ) -> 'LLMWrapper':
        """Register an LLM on the agent and return the :class:`LLMWrapper` instance.

        ``provider`` selects the concrete :class:`LLMWrapper` subclass via
        :attr:`Agent._LLM_PROVIDERS`; ``sorted(Agent._LLM_PROVIDERS)`` is the
        authoritative list of accepted keys (the :class:`ValueError` raised below
        reports it). Names must be unique on the agent so other elements
        (reasoning states, RAG, replies, intent classifiers) can reference the
        LLM by ``llm_name``.
        """
        if any(existing.name == name for existing in self.llms):
            raise ValueError(
                f"An agent cannot have two LLMs with the same name ({name})."
            )
        provider_key = (provider or "openai").strip().lower()
        llm_cls = self._LLM_PROVIDERS.get(provider_key)
        if llm_cls is None:
            raise ValueError(
                f"Unsupported LLM provider '{provider}'. Expected one of "
                f"{sorted(self._LLM_PROVIDERS)}."
            )
        # Each subclass auto-appends to ``self.llms`` via LLMWrapper.__init__.
        llm = llm_cls(
            agent=self,
            name=name,
            parameters=parameters if parameters is not None else {},
            num_previous_messages=num_previous_messages,
            global_context=global_context,
        )
        # First registered LLM becomes the default unless one is set already.
        if self.default_llm_name is None:
            self.default_llm_name = name
        return llm

    def set_default_llm(self, name: str) -> None:
        """Mark the LLM with the given name as the agent's default.

        The default LLM is the one used by every consumer (``LLMReply``,
        ``DBReply``, RAG, intent classifier) that does not specify its own
        ``llm_name``. The named LLM must already be registered on the
        agent via :meth:`new_llm`.
        """
        if not any(existing.name == name for existing in self.llms):
            raise ValueError(
                f"Cannot set default LLM to '{name}': no LLM with that "
                f"name is registered on agent '{self.name}'."
            )
        self.default_llm_name = name

    def new_rag(
            self,
            name: str,
            vector_store: RAGVectorStore,
            splitter: RAGTextSplitter,
            llm_name: str,
            llm_prompt: Optional[str] = None,
            k: int = 4,
            num_previous_messages: int = 0,
            use_hybrid_rag: bool = False,
            bm25_weight: float = 0.6,
    ) -> RAG:
        """Register a Retrieval-Augmented Generation configuration on the agent."""

        if any(existing.name == name for existing in self.rags):
            raise ValueError(f"A agent cannot have two RAG configurations with the same name ({name}).")
        rag = RAG(
            name=name,
            agent=self,
            vector_store=vector_store,
            splitter=splitter,
            llm_name=llm_name,
            llm_prompt=llm_prompt,
            k=k,
            num_previous_messages=num_previous_messages,
            use_hybrid_rag=use_hybrid_rag,
            bm25_weight=bm25_weight,
        )
        self.rags.append(rag)
        return rag

    def use_websocket_platform(self) -> WebSocketPlatform:
        """Use the WebSocketPlatform on this agent.

        Returns:
            WebSocketPlatform: the websocket platform
        """
        websocket_platform = WebSocketPlatform()
        for platform in self.platforms:
            if isinstance(platform, WebSocketPlatform):
                return None  # Only 1 platform max of each kind
        self.platforms.append(websocket_platform)
        return websocket_platform

    def use_telegram_platform(self) -> TelegramPlatform:
        """Use the TelegramPlatform on this agent.

        Returns:
            TelegramPlatform: the telegram platform
        """
        telegram_platform = TelegramPlatform()
        for platform in self.platforms:
            if isinstance(platform, TelegramPlatform):
                return None  # Only 1 platform max of each kind
        self.platforms.append(telegram_platform)
        return telegram_platform

    # ─── Reasoning extension builders ─────────────────────────────────── #

    def add_tool(self, tool: Tool) -> Tool:
        """Add a pre-built :class:`Tool` to the agent.

        Mirrors :meth:`add_intent` — the caller constructs the wrapper, this
        method registers it. Use :meth:`new_tool` to skip the explicit
        ``Tool(...)`` construction.

        Args:
            tool (Tool): the tool to register.

        Returns:
            Tool: the registered tool.
        """
        if any(t.name == tool.name for t in self.tools):
            raise ValueError(
                f"A agent cannot have two tools with the same name ({tool.name})."
            )
        self.tools.append(tool)
        return tool

    def new_tool(self, name: str, description: str = "", code: str = "") -> Tool:
        """Build a :class:`Tool` and register it on the agent."""
        return self.add_tool(Tool(name=name, description=description, code=code))

    def add_skill(self, skill: Skill) -> Skill:
        """Add a pre-built :class:`Skill` to the agent."""
        if any(s.name == skill.name for s in self.skills):
            raise ValueError(
                f"A agent cannot have two skills with the same name ({skill.name})."
            )
        self.skills.append(skill)
        return skill

    def new_skill(
        self,
        name: str,
        content: str = "",
        description: Optional[str] = None,
    ) -> Skill:
        """Build a :class:`Skill` and register it on the agent."""
        return self.add_skill(Skill(name=name, content=content, description=description))

    def add_workspace(self, workspace: Workspace) -> Workspace:
        """Add a pre-built :class:`Workspace` to the agent."""
        if any(w.name == workspace.name for w in self.workspaces):
            raise ValueError(
                f"A agent cannot have two workspaces with the same name "
                f"({workspace.name})."
            )
        self.workspaces.append(workspace)
        return workspace

    def new_workspace(
        self,
        name: str,
        path: str = "",
        description: Optional[str] = None,
        writable: bool = True,
        max_read_bytes: int = 200_000,
    ) -> Workspace:
        """Build a :class:`Workspace` and register it on the agent."""
        return self.add_workspace(Workspace(
            name=name,
            path=path,
            description=description,
            writable=writable,
            max_read_bytes=max_read_bytes,
        ))

    def add_reasoning_state(self, state: ReasoningState) -> ReasoningState:
        """Add a pre-built :class:`ReasoningState` to the agent's state list."""
        if any(s.name == state.name for s in self.states):
            raise ValueError(f"Duplicated state in agent ({state.name})")
        if state.initial and self.initial_state():
            raise ValueError("A agent must have exactly 1 initial state")
        if not state.initial and not self.states:
            raise ValueError("The first state of a agent must be initial")
        self.states.append(state)
        return state

    def new_reasoning_state(
        self,
        name: str,
        llm: Optional[str] = None,
        initial: bool = False,
        max_steps: int = 8,
        enable_task_planning: bool = True,
        stream_steps: bool = True,
        system_prompt: Optional[str] = None,
        fallback_message: Optional[str] = None,
    ) -> ReasoningState:
        """Create a new :class:`ReasoningState` on the agent.

        Mirrors :meth:`new_state` for non-reasoning states. The ``llm``
        argument may be omitted during incremental model construction
        (e.g. while the diagram is being built); it must be set before
        code generation.
        """
        return self.add_reasoning_state(ReasoningState(
            agent=self,
            name=name,
            llm=llm,
            initial=initial,
            max_steps=max_steps,
            enable_task_planning=enable_task_planning,
            stream_steps=stream_steps,
            system_prompt=system_prompt,
            fallback_message=fallback_message,
        ))

    # ─── LLM-reference validation ────────────────────────────────────── #

    def _validate_llm_references(
        self,
        errors: list[str],
        warnings: list[str],
    ) -> None:
        """Validate that every ``llm_name`` reference resolves to a registered LLM."""
        registered = {llm.name for llm in self.llms}

        def _check(label: str, value: Optional[str]) -> None:
            if value is None or not str(value).strip():
                return
            if value not in registered:
                errors.append(
                    f"{label} references LLM '{value}' which is not "
                    f"registered on agent '{self.name}'. Define it via "
                    f"agent.new_llm(...) first."
                )

        # ReasoningState.llm
        for state in self.states:
            if isinstance(state, ReasoningState):
                _check(f"ReasoningState '{state.name}'", state.llm)

        # State bodies / fallback bodies referencing LLMs.
        for state in self.states:
            for body, label in (
                (getattr(state, "body", None), "body"),
                (getattr(state, "fallback_body", None), "fallback_body"),
            ):
                if body is None or not getattr(body, "actions", None):
                    continue
                for action in body.actions:
                    if isinstance(action, (LLMReply, LLMChatReply, WebCrawlLLMReply)):
                        _check(
                            f"State '{state.name}' {label} {action.__class__.__name__}",
                            action.llm_name,
                        )
                    elif isinstance(action, DBReply) and action.db_query_mode == "llm_query":
                        _check(
                            f"State '{state.name}' {label} DBReply",
                            action.llm_name,
                        )

        # RAG configurations.
        for rag in self.rags:
            _check(f"RAG '{rag.name}'", rag.llm_name)

        # Default IC config (LLM-based).
        ic = self.default_ic_config
        if isinstance(ic, LLMIntentClassifierConfiguration):
            _check("Default LLMIntentClassifierConfiguration", ic.llm_name)

        # Per-state IC configs (LLM-based).
        for state in self.states:
            ic = getattr(state, "ic_config", None)
            if isinstance(ic, LLMIntentClassifierConfiguration):
                _check(
                    f"State '{state.name}' LLMIntentClassifierConfiguration",
                    ic.llm_name,
                )

        # Default LLM pointer.
        if self.default_llm_name is not None:
            _check("Agent.default_llm_name", self.default_llm_name)

    def _validate_gui_references(self, errors: list[str]) -> None:
        """Validate that every ``GUIReplyAction.gui_id`` is a key of :attr:`gui_models`."""
        for state in self.states:
            for body, label in ((state.body, "body"), (state.fallback_body, "fallback_body")):
                if body is None:
                    continue
                for action in body.actions:
                    if isinstance(action, GUIReplyAction) and action.gui_id not in self.gui_models:
                        errors.append(
                            f"State '{state.name}' {label} GUIReplyAction references GUI "
                            f"'{action.gui_id}' which is not registered on agent '{self.name}'. "
                            f"Register it via agent.add_gui_model(...) first."
                        )

    # ─── Reasoning validation ─────────────────────────────────────────── #

    def _validate_reasoning_primitives(
        self,
        errors: list[str],
        warnings: list[str],
    ) -> None:
        """Validate the reasoning extension's metamodel constraints."""
        # Tool: code must define a top-level def matching the tool name.
        # (Best-effort regex — the runtime will catch real-world failures.)
        import re
        for tool in self.tools:
            code = (tool.code or "").strip()
            if not code:
                errors.append(
                    f"Tool '{tool.name}' has empty code. Provide the "
                    f"Python source of the callable."
                )
                continue
            if not re.search(r"^\s*def\s+\w+\s*\(", code, re.MULTILINE):
                errors.append(
                    f"Tool '{tool.name}' code must contain at least one "
                    f"top-level 'def' definition."
                )
            # The tool name is emitted as a bare function reference in the
            # generated agent (``agent.new_tool(<name>, ...)``), so it must be
            # a valid Python identifier matching the callable defined in code.
            if not (isinstance(tool.name, str) and tool.name.isidentifier()):
                errors.append(
                    f"Tool name '{tool.name}' must be a valid Python "
                    f"identifier matching the function defined in its code."
                )

        # Skill: must have non-empty content.
        for skill in self.skills:
            if not (skill.content or "").strip():
                errors.append(
                    f"Skill '{skill.name}' has empty content."
                )

        # Workspace: must have a non-empty path.
        for ws in self.workspaces:
            if not (ws.path or "").strip():
                errors.append(
                    f"Workspace '{ws.name}' has empty path."
                )
            if ws.max_read_bytes <= 0:
                errors.append(
                    f"Workspace '{ws.name}' must have max_read_bytes > 0 "
                    f"(got {ws.max_read_bytes})."
                )

        # ReasoningState: empty llm signals "use the agent's default_llm at
        # codegen time"; runtime fails loudly if no default is registered.
        for state in self.states:
            if not isinstance(state, ReasoningState):
                continue
            if state.max_steps <= 0:
                errors.append(
                    f"ReasoningState '{state.name}' must have max_steps > 0."
                )

        # Recommend descriptions for workspaces and tools (warning only).
        for ws in self.workspaces:
            if not (ws.description or "").strip():
                warnings.append(
                    f"Workspace '{ws.name}' has no description; the LLM "
                    f"only sees the name and root path and may not "
                    f"realise it should browse it."
                )
        for tool in self.tools:
            if not (tool.description or "").strip():
                warnings.append(
                    f"Tool '{tool.name}' has no description; the LLM may "
                    f"not pick it up reliably."
                )


# Register the concrete LLM wrappers against the public ``provider`` keys
# used by :meth:`Agent.new_llm`, the WME, and the BAF generator.
Agent._LLM_PROVIDERS = {
    "openai": LLMOpenAI,
    "huggingface": LLMHuggingFace,
    "huggingface_api": LLMHuggingFaceAPI,
    "replicate": LLMReplicate,
    "ollama": LLMOllama,
    "mistral": LLMMistral,
    "deepseek": LLMDeepSeek,
    "google": LLMGoogle,
    "meta": LLMMeta,
    "anthropic": LLMAnthropic,
    "qwen": LLMQwen,
    "xai": LLMxAI,
    "groq": LLMGroq,
    "together": LLMTogether,
    "openrouter": LLMOpenRouter,
}


def llm_provider_key(llm: 'LLMWrapper') -> str:
    """Reverse-lookup the ``provider`` keyword for an existing LLM instance."""
    for key, cls in Agent._LLM_PROVIDERS.items():
        if isinstance(llm, cls):
            return key
    return "openai"


class MatchedParameter:
    """A matched parameter in a user input (i.e. an entity that is found in a user message, which is an intent
    parameter).

    Args:
        name (str): the parameter name
        value (object or None): the parameter value
        info (dict or None): extra parameter information

    Attributes:
        name (str): The parameter name
        value (object or None): The parameter value
        info (dict): Extra parameter information
    """

    def __init__(self,
                 name: str,
                 value: object or None = None,
                 info: dict or None = None):
        if info is None:
            info = {}
        self.name: str = name
        self.value: object or None = value
        self.info: dict = info


class IntentClassifierPrediction:
    """The prediction result of an Intent Classifier for a specific intent.

    The intent classifier tries to determine the intent of a user message. For each possible intent, it will return
    an IntentClassifierPrediction containing the results, that include the probability itself and other information.

    Args:
        intent (Intent): the target intent of the prediction
        score (float): the probability that this is the actual intent of the user message
        matched_sentence (str): the sentence used in the intent classifier (the original user message is previously
            processed, is modified by the NER, etc.)
        matched_parameters (list[MatchedParameter]): the list of parameters (i.e. entities) found in the user message

    Attributes:
        intent (Intent): The target intent of the prediction
        score (float): The probability that this is the message intent
        matched_sentence (str): The sentence used in the intent classifier (the original user message is previously
            processed, is modified by the NER, etc.)
        matched_parameters (list[MatchedParameter]): The list of parameters (i.e. entities) found in the user message
    """

    def __init__(
            self,
            intent: Intent,
            score: float = None,
            matched_sentence: str = None,
            matched_parameters: list[MatchedParameter] = None
    ):
        self.intent: Intent = intent
        self.score: float = score
        self.matched_sentence: str = matched_sentence
        self.matched_parameters: list[MatchedParameter] = matched_parameters

    def get_parameter(self, name: str) -> MatchedParameter or None:
        """Get a parameter from the intent classifier prediction.

        Args:
            name (str): the name of the parameter to get

        Returns:
            MatchedParameter or None: the parameter if it exists, None otherwise
        """
        for parameter in self.matched_parameters:
            if parameter.name == name:
                return parameter
        return None
