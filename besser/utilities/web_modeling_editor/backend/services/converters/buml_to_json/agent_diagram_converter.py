"""
Agent BUML -> v4 JSON converter.

The agent code is parsed (``ast``) straight into the v4 wire shape: canvas
``nodes`` (states with their action rows, comments) / ``edges`` built with
``make_node`` / ``make_edge``, plus the off-canvas ``components`` map.
``AgentStateTransition`` edges are emitted in the canonical form
(``transitionType + predefined|custom``); legacy variants are an *input*
concern handled by the agent processor's ``_normalise_agent_transitions``.
"""

import ast
import logging
import textwrap
from typing import Any, Dict, Iterator, List, Optional, Tuple

from besser.utilities.web_modeling_editor.backend.services.converters.minted_values import new_id
from besser.utilities.buml_code_builder.agent_model_builder import GUI_BUILDER_FUNCTION_PREFIX
from besser.utilities.buml_code_builder.common import sole_function_name
from ..json_to_buml.a2a_tags import format_a2a_line
from .gui_diagram_converter import gui_buml_to_json
from ._node_builders import make_edge, make_node
from ...utils.layout_calculator import determine_connection_direction

logger = logging.getLogger(__name__)


def _extract_agent_guis(
    tree: ast.Module, content: str, warnings: Optional[List[str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Pull the agent GUIs out of the parsed agent module.

    ``agent_model_builder`` emits each GUI as a builder function followed by
    ``agent.add_gui_model('<gui_id>', <builder>())``. Each function body is GUI B-UML code
    (the ``gui_model_to_code`` output) and is converted with :func:`gui_buml_to_json`.
    The function definitions and ``add_gui_model`` statements are removed from ``tree``
    so the agent passes below never walk the GUI code. A GUI that cannot be read is
    empty, because the agent's replies refer to it, and is reported in ``warnings``.

    Returns:
        dict: gui id -> GrapesJS JSON of the GUI.
    """
    builders = {
        node.name: node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith(GUI_BUILDER_FUNCTION_PREFIX)
    }
    gui_jsons: Dict[str, Dict[str, Any]] = {}
    consumed: List[ast.stmt] = []
    for node in tree.body:
        call = node.value if isinstance(node, ast.Expr) else None
        if not (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "add_gui_model"
            and len(call.args) == 2
            and isinstance(call.args[0], ast.Constant)
            and isinstance(call.args[0].value, str)
            and isinstance(call.args[1], ast.Call)
            and isinstance(call.args[1].func, ast.Name)
            and call.args[1].func.id in builders
        ):
            continue
        builder = builders[call.args[1].func.id]
        statements = [stmt for stmt in builder.body if not isinstance(stmt, ast.Return)]
        lines = content.splitlines()[statements[0].lineno - 1:statements[-1].end_lineno] if statements else []
        gui_id = call.args[0].value
        try:
            gui_jsons[gui_id] = gui_buml_to_json(textwrap.dedent("\n".join(lines)))
        except ValueError as e:
            gui_jsons[gui_id] = gui_buml_to_json("")
            _note_unread(warnings, f"the content of the GUI {gui_id!r}", e)
        consumed.extend((node, builder))
    tree.body = [node for node in tree.body if all(node is not done for done in consumed)]
    return gui_jsons


def analyze_function_node(node: ast.FunctionDef, source_code: str) -> Dict[str, Any]:
    """
    Analyze a function node to determine its reply type and content.

    Args:
        node: AST function definition node
        source_code: Source code of the function

    Returns:
        Dictionary with reply type and content information
    """
    body = node.body

    # Case 1: Only session.reply("constant")
    replies = []
    if all(
        isinstance(stmt, ast.Expr) and
        isinstance(stmt.value, ast.Call) and
        isinstance(stmt.value.func, ast.Attribute) and
        stmt.value.func.attr == 'reply' and
        isinstance(stmt.value.func.value, ast.Name) and
        stmt.value.func.value.id == 'session' and
        len(stmt.value.args) == 1 and
        isinstance(stmt.value.args[0], ast.Constant) and
        isinstance(stmt.value.args[0].value, str)
        for stmt in body
    ):
        for stmt in body:
            replies.append(stmt.value.args[0].value)
        return {
            "replyType": "text",
            "replies": replies
        }

    # Case 2: One line session.reply(llm.predict(session.event.message))
    if len(body) == 1:
        stmt = body[0]
        if (
            isinstance(stmt, ast.Expr) and
            isinstance(stmt.value, ast.Call) and
            isinstance(stmt.value.func, ast.Attribute) and
            stmt.value.func.attr == 'reply' and
            isinstance(stmt.value.func.value, ast.Name) and
            stmt.value.func.value.id == 'session' and
            len(stmt.value.args) == 1
        ):
            arg = stmt.value.args[0]
            if (
                isinstance(arg, ast.Call) and
                isinstance(arg.func, ast.Attribute) and
                arg.func.attr == 'predict' and
                isinstance(arg.func.value, ast.Name) and
                arg.func.value.id == 'llm' and
                len(arg.args) == 1
            ):
                msg_arg = arg.args[0]
                if (
                    isinstance(msg_arg, ast.Attribute) and
                    msg_arg.attr == 'message' and
                    isinstance(msg_arg.value, ast.Attribute) and
                    msg_arg.value.attr == 'event' and
                    isinstance(msg_arg.value.value, ast.Name) and
                    msg_arg.value.value.id == 'session'
                ):
                    return {
                        "replyType": "llm"
                    }

    # Case 3: Default fallback
    return {
        "replyType": "code",
        "code": source_code
    }


def _note_unread(warnings: Optional[List[str]], what: str, error: Exception) -> None:
    """Record that ``what`` was left out of the diagram because reading it failed."""
    if warnings is not None:
        warnings.append(f"Left out {what} of the agent file that could not be read ({type(error).__name__}: {error}).")


# replyType (editor key) -> actionType (metamodel class name). Body rows carry both.
REPLY_TYPE_TO_ACTION_TYPE = {
    "text": "TextReplyAction",
    "llm": "LLMReplyAction",
    "llm_chat": "LLMChatAction",
    "rag": "RAGReplyAction",
    "db_reply": "DBAction",
    "code": "CustomCodeAction",
    "web_crawl_llm": "WebCrawlLLMAction",
    "ws_markdown": "WebSocketReplyMarkdownAction",
    "ws_html": "WebSocketReplyHTMLAction",
    "ws_speech": "WebSocketReplySpeechAction",
    "ws_options": "WebSocketReplyOptionsAction",
    "ws_location": "WebSocketReplyLocationAction",
    "ws_file": "WebSocketReplyFileAction",
    "ws_image": "WebSocketReplyImageAction",
    "ws_dataframe": "WebSocketReplyDataframeAction",
    "ws_plotly": "WebSocketReplyPlotlyAction",
    "gui_reply": "GUIReplyAction",
}

# Row label of the websocket replies that carry no text of their own.
_WS_ROW_NAMES = {
    "ws_markdown": "Reply Markdown",
    "ws_html": "Reply HTML",
    "ws_speech": "Reply Speech",
    "ws_options": "Reply Options",
    "ws_location": "Reply Location",
    "ws_file": "Reply File",
    "ws_image": "Reply Image",
    "ws_dataframe": "Reply Dataframe",
    "ws_plotly": "Reply Plotly",
}

# Predefined transitions whose value travels under its own key instead of ``conditionValue``.
_PREDEFINED_VALUE_KEYS = {
    "when_intent_matched": "intentName",
    "when_file_received": "fileType",
    "when_form_submitted": "formGuiId",
}

_DIAGRAM_SIZE = {"width": 1980, "height": 640}


def _row(reply_type: str, name: str, **fields: Any) -> Dict[str, Any]:
    """One ``data.bodies`` row (``AgentActionRow``) with a fresh id.

    A code row also carries its source on ``code`` (``name`` doubles as label).
    """
    row = {"id": new_id(), "name": name, "actionType": REPLY_TYPE_TO_ACTION_TYPE[reply_type], **fields,
           "replyType": reply_type}
    if reply_type == "code":
        row["code"] = name
    return row


def _action_rows(action_data: Any) -> Iterator[Dict[str, Any]]:
    """Yield the body rows of a ``Body`` built with ``add_action`` (parsed into action dicts)."""
    if not isinstance(action_data, list):
        return
    for action in action_data:
        if not isinstance(action, dict):
            continue
        action_type = action.get("type")
        if action_type == "code":
            yield _row("code", action.get("code") or "")
        elif action_type == "text":
            yield _row("text", action.get("message") or "", useSessionVars=bool(action.get("useSessionVars", False)))
        elif action_type == "llm":
            yield _row(
                "llm", "LLM Reply",
                system_message=action.get("prompt") or "",
                llm_name=action.get("llm_name", "") or "",
                inputPromptMode=action.get("inputPromptMode", "last_user_message") or "last_user_message",
                customInputPrompt=action.get("customInputPrompt", "") or "",
                customInputPromptUseSessionVars=bool(action.get("customInputPromptUseSessionVars", False)),
                systemPromptUseSessionVars=bool(action.get("systemPromptUseSessionVars", False)),
                storeInSession=action.get("storeInSession", "") or "",
                sendReply=bool(action.get("sendReply", True)),
            )
        elif action_type == "llm_chat":
            yield _row(
                "llm_chat", "LLM Chat",
                system_message=action.get("prompt") or "",
                llm_name=action.get("llm_name", "") or "",
                systemPromptUseSessionVars=bool(action.get("systemPromptUseSessionVars", False)),
                storeInSession=action.get("storeInSession", "") or "",
                sendReply=bool(action.get("sendReply", True)),
            )
        elif action_type == "rag":
            rag_db_name = action.get("ragDatabaseName") or ""
            yield _row(
                "rag", f"RAG reply using {rag_db_name} database" if rag_db_name else "RAG reply",
                ragDatabaseName=rag_db_name,
                prompt=action.get("prompt") or "",
                inputPromptMode=action.get("inputPromptMode", "last_user_message") or "last_user_message",
                customInputPrompt=action.get("customInputPrompt", "") or "",
                customInputPromptUseSessionVars=bool(action.get("customInputPromptUseSessionVars", False)),
                promptUseSessionVars=bool(action.get("promptUseSessionVars", False)),
                storeInSession=action.get("storeInSession", "") or "",
                sendReply=bool(action.get("sendReply", True)),
            )
        elif action_type == "db_reply":
            db_selection_type = action.get("dbSelectionType") or "default"
            db_custom_name = action.get("dbCustomName") or ""
            db_query_mode = action.get("dbQueryMode") or "llm_query"
            db_operation = action.get("dbOperation") or "any"
            database_label = db_custom_name if db_selection_type == "custom" and db_custom_name else "Default database"
            mode_label = "SQL" if db_query_mode == "sql" else "LLM query"
            operation_label = "Any" if db_operation == "any" else db_operation.upper()
            yield _row(
                "db_reply", f"DB action using {database_label} ({mode_label}, {operation_label})",
                dbSelectionType=db_selection_type,
                dbCustomName=db_custom_name,
                dbQueryMode=db_query_mode,
                dbOperation=db_operation,
                dbSqlQuery=action.get("dbSqlQuery") or "",
                llm_name=action.get("llm_name", "") or "",
                inputPromptMode=action.get("inputPromptMode", "last_user_message") or "last_user_message",
                customInputPrompt=action.get("customInputPrompt", "") or "",
                customInputPromptUseSessionVars=bool(action.get("customInputPromptUseSessionVars", False)),
                storeInSession=action.get("storeInSession", "") or "",
                sendReply=bool(action.get("sendReply", True)),
            )
        elif action_type == "web_crawl_llm":
            initial_url = action.get("initial_url") or ""
            yield _row(
                "web_crawl_llm", f"Web Crawl + LLM: {initial_url}" if initial_url else "Web Crawl + LLM Reply",
                initial_url=initial_url,
                max_depth=action.get("max_depth", 2),
                max_pages=action.get("max_pages", 20),
                crawl_format=action.get("crawl_format", "markdown"),
                base_url_prefix=action.get("base_url_prefix", ""),
                run_crawl=action.get("run_crawl", True),
                no_crawl_error_message=action.get("no_crawl_error_message", "No web crawl data is available yet."),
                system_message_prefix=action.get("system_message_prefix", ""),
                systemMessagePrefixUseSessionVars=bool(action.get("systemMessagePrefixUseSessionVars", False)),
                llm_name=action.get("llm_name", "") or "",
                storeInSession=action.get("storeInSession", "") or "",
                sendReply=bool(action.get("sendReply", True)),
            )
        elif action_type in ("ws_markdown", "ws_html", "ws_speech"):
            fields: Dict[str, Any] = {"ws_message": action.get("ws_message") or action.get("message") or ""}
            if action_type == "ws_speech":
                fields["ws_audio_speed"] = action.get("ws_audio_speed")
            fields["useSessionVars"] = bool(action.get("useSessionVars", False))
            yield _row(action_type, _WS_ROW_NAMES[action_type], **fields)
        elif action_type == "ws_options":
            opts = action.get("ws_options") or action.get("options") or ""
            if isinstance(opts, list):
                opts = "\n".join(opts)
            yield _row("ws_options", _WS_ROW_NAMES["ws_options"], ws_options=opts,
                       ws_options_label=action.get("ws_options_label") or "")
        elif action_type == "ws_location":
            yield _row(
                "ws_location", _WS_ROW_NAMES["ws_location"],
                ws_latitude=float(action.get("ws_latitude") or action.get("latitude") or 0.0),
                ws_longitude=float(action.get("ws_longitude") or action.get("longitude") or 0.0),
            )
        elif action_type in ("ws_file", "ws_image", "ws_dataframe", "ws_plotly"):
            yield _row(action_type, _WS_ROW_NAMES[action_type])
        elif action_type == "gui_reply":
            yield _row("gui_reply", f"GUI Reply: {action['guiId']}", guiId=action["guiId"])


def _bounds(node: Dict[str, Any]) -> Dict[str, Any]:
    """A node's absolute box, the shape ``determine_connection_direction`` reads."""
    return {"x": node["position"]["x"], "y": node["position"]["y"], "width": node["width"], "height": node["height"]}


def _advance(x: int, y: int, step_x: int, step_y: int) -> Tuple[int, int]:
    """Next slot of the fallback layout: ``step_x`` right, or a new row ``step_y`` down past x = 200."""
    if x < 200:
        return x + step_x, y
    return -280, y + step_y


def _parse_agent(content: str, warnings: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Parse an agent Python file into the v4 AgentDiagram (before the a2a tags are restored).

    Args:
        content: Agent model Python code as string
        warnings: Receives a message for every part of the file that could not be read

    Returns:
        ``{version, type, title, size, nodes, edges, components, interactive, assessments[, config]}``
    """
    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []
    components: Dict[str, Dict[str, Any]] = {}
    state_nodes: Dict[str, Dict[str, Any]] = {}  # state id -> its node
    # state id -> its body rows. A state's ``data.bodies`` is its ``actions`` then its
    # ``bodies`` (set_body naming an unknown function); likewise for the fallback body.
    # A reasoning state has no lists, so a body set on it fails with KeyError and is
    # reported as unread.
    state_rows: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}

    def model(config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """The diagram read so far, each state's rows moved into its ``data``."""
        for state_id, rows in state_rows.items():
            if rows:
                state_nodes[state_id]["data"]["bodies"] = rows["actions"] + rows["bodies"]
                state_nodes[state_id]["data"]["fallbackBodies"] = rows["fallbackActions"] + rows["fallbackBodies"]
        result: Dict[str, Any] = {
            "version": "4.0.0",
            "type": "AgentDiagram",
            "title": "",
            "size": dict(_DIAGRAM_SIZE),
            "nodes": nodes,
            "edges": edges,
            "components": components,
            "interactive": {"elements": {}, "relationships": {}},
            "assessments": {},
        }
        if config:
            result["config"] = config
        return result

    # Track positions for layout
    states_x = -550
    states_y = -300

    # Parse the Python code
    tree = ast.parse(content)
    gui_jsons = _extract_agent_guis(tree, content, warnings)
    # gui id -> AgentGUI settings (persist/width/is_form) read from the GUIReplyAction calls
    gui_settings: Dict[str, Dict[str, Any]] = {}
    # Track states and functions
    states = {}  # name -> state_id mapping
    functions = {}  # name -> function_node mapping
    intents = {}  # name -> intent_id mapping
    # Map Python variable identifier -> declared intent/state name. Needed because
    # ``agent_model_builder`` emits lowercased identifiers (``muscles_intent``) that
    # bind to the original PascalCase name passed as the first positional arg
    # (``agent.new_intent('Muscles_intent', ...)``). Transitions reference the
    # variable, so without these maps we'd round-trip the slug back to the
    # frontend as the canonical intent/state name and break casing.
    intent_var_to_name = {}
    state_var_to_name = {}

    # Track metadata for comments
    state_comments = {}  # state_var -> comment_text
    agent_comment = None  # Agent metadata comment

    def _set_body(node: ast.Expr, fallback: bool) -> None:
        """Add the rows of ``state.set_body(...)`` / ``state.set_fallback_body(...)``."""
        function_name = None
        # Extract function name from Body('function_name', function_name) pattern
        if isinstance(node.value.args[0], ast.Name):
            function_name = node.value.args[0].id
        else:
            body_args = node.value.args[0].args
            if len(body_args) >= 2:
                if isinstance(body_args[1], ast.Name):
                    function_name = body_args[1].id
                elif isinstance(body_args[0], ast.Constant) and isinstance(body_args[0].value, str):
                    function_name = body_args[0].value
            if not function_name:
                return

        state_name = node.value.func.value.id
        if state_name not in states:
            return
        rows = state_rows[states[state_name]["id"]]
        resolved = "fallbackActions" if fallback else "actions"

        mapped_action = actions.get(function_name)
        if function_name in functions or (isinstance(mapped_action, str) and mapped_action in functions):
            if isinstance(mapped_action, str) and mapped_action in functions:
                function_name = mapped_action
            result = analyze_function_node(functions[function_name]["node"], functions[function_name]["source"])
            if result["replyType"] == "text":
                for reply in result["replies"]:
                    rows[resolved].append(_row("text", reply))
            elif result["replyType"] == "llm":
                rows[resolved].append(_row("llm", "LLM Reply", system_message=""))
            elif result["replyType"] == "code":
                rows[resolved].append(_row("code", result["code"]))
        elif function_name in actions:
            if mapped_action == 'LLMReply':
                rows[resolved].append(_row("llm", "LLM Reply", system_message=""))
            elif isinstance(mapped_action, list):
                for row in _action_rows(mapped_action):
                    rows[resolved].append(row)
            elif fallback:
                rows[resolved].append(_row("text", mapped_action))
            else:
                # A body whose only action names a missing function: one row per character.
                for message in mapped_action:
                    rows[resolved].append(_row("text", message))
        else:
            # Fallback if function not found
            rows["fallbackBodies" if fallback else "bodies"].append(_row("text", function_name))

    try:
        # Pre-pass: collect RAGVectorStore variable bindings (var_name → {embedding_provider, ...})
        # so they can be emitted back onto AgentRagElement when found in new_rag() calls.
        rag_vector_store_vars: Dict[str, Dict] = {}
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "RAGVectorStore"
            ):
                vs_info: Dict = {}
                for kw in node.value.keywords:
                    try:
                        vs_info[kw.arg] = ast.literal_eval(kw.value)
                    except (ValueError, SyntaxError):
                        pass
                rag_vector_store_vars[node.targets[0].id] = vs_info

        # First pass: collect all intents and Agent metadata
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                if isinstance(node.value, ast.Call):
                    # Check for Agent instantiation with metadata
                    if isinstance(node.value.func, ast.Name) and node.value.func.id == "Agent":
                        for kw in node.value.keywords:
                            if kw.arg == "metadata":
                                if isinstance(kw.value, ast.Call):
                                    for meta_kw in kw.value.keywords:
                                        if meta_kw.arg == "description":
                                            agent_comment = ast.literal_eval(meta_kw.value)
                    elif (
                        isinstance(node.value.func, ast.Attribute)
                        and node.value.func.attr == "new_intent"
                    ):
                        intent_id = new_id()
                        intent_name = None
                        sentences = []
                        intent_description = ""

                        args = node.value.args
                        intent_name = ast.literal_eval(args[0])

                        for kw in node.value.keywords:
                            if kw.arg == "description":
                                intent_description = ast.literal_eval(kw.value)

                        if len(args) >= 2 and isinstance(args[1], ast.List):
                            for elt in args[1].elts:
                                if isinstance(elt, ast.Constant) and isinstance(
                                    elt.value, str
                                ):
                                    sentence_id = new_id()
                                    components[sentence_id] = {
                                        "id": sentence_id,
                                        "name": elt.value,
                                        "type": "AgentIntentBody",
                                        "owner": intent_id,
                                    }
                                    sentences.append(sentence_id)

                        if intent_name:
                            intents[intent_name] = {
                                "id": intent_id,
                                "name": intent_name,
                            }
                            if (
                                node.targets
                                and isinstance(node.targets[0], ast.Name)
                            ):
                                intent_var_to_name[node.targets[0].id] = intent_name

                            components[intent_id] = {
                                "id": intent_id,
                                "name": intent_name,
                                "type": "AgentIntent",
                                "owner": None,
                                "bodies": sentences,
                                "intent_description": intent_description,
                            }
                            states_x, states_y = _advance(states_x, states_y, 300, 220)
                    elif (
                        isinstance(node.value.func, ast.Attribute)
                        and node.value.func.attr == "new_rag"
                    ):
                        rag_name = None
                        rag_llm_name = ""
                        rag_llm_prompt = ""
                        rag_k = 4
                        rag_num_previous_messages = 0
                        rag_use_hybrid_rag = False
                        rag_bm25_weight = 0.6
                        rag_vector_store_var = None
                        if (
                            node.value.args
                            and isinstance(node.value.args[0], ast.Constant)
                            and isinstance(node.value.args[0].value, str)
                        ):
                            rag_name = node.value.args[0].value

                        for kw in node.value.keywords:
                            if (
                                kw.arg == "name"
                                and isinstance(kw.value, ast.Constant)
                                and isinstance(kw.value.value, str)
                            ):
                                rag_name = kw.value.value
                            elif (
                                kw.arg == "llm_name"
                                and isinstance(kw.value, ast.Constant)
                                and isinstance(kw.value.value, str)
                            ):
                                rag_llm_name = kw.value.value
                            elif kw.arg == "llm_prompt":
                                if isinstance(kw.value, ast.Constant):
                                    rag_llm_prompt = kw.value.value or ""
                            elif kw.arg == "k":
                                if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, int):
                                    rag_k = kw.value.value
                            elif kw.arg == "num_previous_messages":
                                if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, int):
                                    rag_num_previous_messages = kw.value.value
                            elif kw.arg == "use_hybrid_rag":
                                if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, bool):
                                    rag_use_hybrid_rag = kw.value.value
                            elif kw.arg == "bm25_weight":
                                if (
                                    isinstance(kw.value, ast.Constant)
                                    and isinstance(kw.value.value, (int, float))
                                    and not isinstance(kw.value.value, bool)
                                ):
                                    rag_bm25_weight = float(kw.value.value)
                            elif kw.arg == "vector_store" and isinstance(kw.value, ast.Name):
                                rag_vector_store_var = kw.value.id

                        vs_info = rag_vector_store_vars.get(rag_vector_store_var or "", {})
                        rag_embedding_provider = vs_info.get("embedding_provider", "openai")
                        rag_embedding_params = vs_info.get("embedding_parameters") or {}
                        rag_embedding_base_url = rag_embedding_params.get("base_url", "")
                        rag_embedding_model = rag_embedding_params.get("model", "")

                        if isinstance(rag_name, str) and rag_name.strip():
                            rag_id = new_id()
                            components[rag_id] = {
                                "id": rag_id,
                                "name": rag_name,
                                "type": "AgentRagElement",
                                "owner": None,
                                "llm_name": rag_llm_name,
                                "llm_prompt": rag_llm_prompt,
                                "k": rag_k,
                                "num_previous_messages": rag_num_previous_messages,
                                "use_hybrid_rag": rag_use_hybrid_rag,
                                "bm25_weight": rag_bm25_weight,
                                "embedding_provider": rag_embedding_provider,
                                "embedding_base_url": rag_embedding_base_url,
                                "embedding_model": rag_embedding_model,
                            }
                            states_x, states_y = _advance(states_x, states_y, 300, 220)

        # Collect Tool/Skill/Workspace primitives. The model_builder emits
        # them as bare expression statements (``agent.new_tool(...)``), not
        # assignments, so this scan is separate from the Assign-based loop
        # above and walks every Call node.
        primitive_factories = {"new_tool", "new_skill", "new_workspace"}
        seen_primitive_calls: set = set()
        for call_node in ast.walk(tree):
            if not (
                isinstance(call_node, ast.Call)
                and isinstance(call_node.func, ast.Attribute)
                and call_node.func.attr in primitive_factories
            ):
                continue
            if id(call_node) in seen_primitive_calls:
                continue
            seen_primitive_calls.add(id(call_node))

            builder_attr = call_node.func.attr
            primitive_kwargs: Dict[str, Any] = {}
            for kw in call_node.keywords:
                try:
                    primitive_kwargs[kw.arg] = ast.literal_eval(kw.value)
                except (ValueError, SyntaxError):
                    continue
            positional = call_node.args or []
            if positional and "name" not in primitive_kwargs:
                try:
                    primitive_kwargs["name"] = ast.literal_eval(positional[0])
                except (ValueError, SyntaxError):
                    pass

            primitive_name = primitive_kwargs.get("name")
            if not isinstance(primitive_name, str) or not primitive_name.strip():
                continue

            primitive_id = new_id()
            if builder_attr == "new_tool":
                primitive = {
                    "id": primitive_id,
                    "name": primitive_name,
                    "type": "AgentTool",
                    "owner": None,
                    "description": primitive_kwargs.get("description", "") or "",
                    "code": primitive_kwargs.get("code", "") or "",
                }
            elif builder_attr == "new_skill":
                primitive = {
                    "id": primitive_id,
                    "name": primitive_name,
                    "type": "AgentSkill",
                    "owner": None,
                    "content": primitive_kwargs.get("content", "") or "",
                    "description": primitive_kwargs.get("description"),
                }
            else:  # new_workspace
                primitive = {
                    "id": primitive_id,
                    "name": primitive_name,
                    "type": "AgentWorkspace",
                    "owner": None,
                    "path": primitive_kwargs.get("path", "") or "",
                    "description": primitive_kwargs.get("description"),
                    "writable": bool(primitive_kwargs.get("writable", True)),
                    "max_read_bytes": int(primitive_kwargs.get("max_read_bytes", 200_000)),
                }
            components[primitive_id] = primitive
            states_x, states_y = _advance(states_x, states_y, 300, 220)

        # Second pass: collect all functions
        states_x = -280
        states_y += 220
        module_functions = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
        for node in ast.walk(tree):
            # A function inside another one does not replace a module-level function of its name.
            if isinstance(node, ast.FunctionDef) and (node in tree.body or node.name not in module_functions):
                function_name = node.name
                function_source = ast.get_source_segment(content, node)
                functions[function_name] = {
                    "node": node,
                    "source": function_source,
                }
        custom_code_actions = {}
        custom_code_sources = {}  # action variable -> the text of CustomCodeAction(source=...)
        custom_condition_callables = {}
        custom_condition_texts = {}  # condition variable -> its source=..., else its name
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                var_name = node.targets[0].id
                if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == 'CustomCodeAction':
                    # Check for 'callable' keyword argument
                    callable_name = None
                    for kw in node.value.keywords:
                        if kw.arg == 'callable' and isinstance(kw.value, ast.Name):
                            callable_name = kw.value.id
                        elif kw.arg == 'source' and isinstance(kw.value, ast.Constant):
                            source = kw.value.value or ""
                            if sole_function_name(source):
                                # Read like a function of the file, under the name of its action.
                                functions[var_name] = {"node": ast.parse(source).body[0], "source": source}
                                callable_name = var_name
                            else:
                                custom_code_sources[var_name] = source
                    if callable_name:
                        custom_code_actions[var_name] = callable_name  # e.g., 'CustomCodeAction_initial' -> 'action_name'
                elif isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == 'Condition':
                    # Map condition object variable names (e.g., condition_6_1) to their callable function names.
                    callable_name = None
                    if node.value.args and isinstance(node.value.args[0], ast.Constant):
                        custom_condition_texts[var_name] = node.value.args[0].value
                    for kw in node.value.keywords:
                        if kw.arg == 'callable' and isinstance(kw.value, ast.Name):
                            callable_name = kw.value.id
                        elif kw.arg == 'source' and isinstance(kw.value, ast.Constant):
                            custom_condition_texts[var_name] = kw.value.value
                    if (
                        callable_name is None
                        and len(node.value.args) >= 2
                        and isinstance(node.value.args[1], ast.Name)
                    ):
                        callable_name = node.value.args[1].id
                    if callable_name:
                        custom_condition_callables[var_name] = callable_name

        def _resolve_condition_source(condition_ref_name: str) -> str:
            condition_source = functions.get(condition_ref_name, {}).get("source")
            if condition_source:
                return condition_source
            callable_name = custom_condition_callables.get(condition_ref_name)
            if callable_name:
                callable_source = functions.get(callable_name, {}).get("source")
                if callable_source:
                    return callable_source
            return custom_condition_texts.get(condition_ref_name, condition_ref_name)

        # Third pass collect all actions
        actions = {}
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Expr) and
                isinstance(node.value, ast.Call) and
                isinstance(node.value.func, ast.Attribute) and
                node.value.func.attr == 'add_action' and
                isinstance(node.value.func.value, ast.Name) and
                len(node.value.args) == 1
                ):
                body_var = node.value.func.value.id  # e.g., 'initial_body'
                if (
                    isinstance(node.value.args[0], ast.Call) and
                    isinstance(node.value.args[0].func, ast.Name)
                    ):
                    if (node.value.args[0].func.id == 'AgentReply' and
                        len(node.value.args[0].args) == 1 and
                        isinstance(node.value.args[0].args[0], ast.Constant) and
                        isinstance(node.value.args[0].args[0].value, str)
                        ):
                        text_action: Dict[str, Any] = {
                            "type": "text",
                            "message": node.value.args[0].args[0].value,
                            "useSessionVars": False,
                        }
                        for kw in node.value.args[0].keywords:
                            if (
                                kw.arg == 'use_session_vars'
                                and isinstance(kw.value, ast.Constant)
                                and isinstance(kw.value.value, bool)
                            ):
                                text_action["useSessionVars"] = kw.value.value
                        if body_var not in actions:
                            actions[body_var] = [text_action]
                        else:
                            actions[body_var].append(text_action)
                    elif node.value.args[0].func.id == 'LLMReply':
                        llm_action: Dict[str, Any] = {
                            "type": "llm",
                            "inputPromptMode": "last_user_message",
                            "customInputPrompt": "",
                            "customInputPromptUseSessionVars": False,
                            "systemPromptUseSessionVars": False,
                            "storeInSession": "",
                            "sendReply": True,
                        }
                        for kw in node.value.args[0].keywords:
                            if not isinstance(kw.value, ast.Constant):
                                continue
                            val = kw.value.value
                            if kw.arg == 'llm_name' and isinstance(val, str):
                                llm_action["llm_name"] = val
                            elif kw.arg == 'prompt' and isinstance(val, str):
                                llm_action["prompt"] = val
                            elif kw.arg == 'input_prompt_mode' and isinstance(val, str):
                                llm_action["inputPromptMode"] = val
                            elif kw.arg == 'custom_input_prompt' and isinstance(val, str):
                                llm_action["customInputPrompt"] = val
                            elif kw.arg == 'custom_input_prompt_use_session_vars' and isinstance(val, bool):
                                llm_action["customInputPromptUseSessionVars"] = val
                            elif kw.arg == 'system_prompt_use_session_vars' and isinstance(val, bool):
                                llm_action["systemPromptUseSessionVars"] = val
                            elif kw.arg == 'store_in_session' and isinstance(val, str):
                                llm_action["storeInSession"] = val
                            elif kw.arg == 'send_reply' and isinstance(val, bool):
                                llm_action["sendReply"] = val
                        if body_var not in actions:
                            actions[body_var] = [llm_action]
                        else:
                            actions[body_var].append(llm_action)
                    elif node.value.args[0].func.id == 'LLMChatReply':
                        llm_chat_action: Dict[str, Any] = {
                            "type": "llm_chat",
                            "systemPromptUseSessionVars": False,
                            "storeInSession": "",
                            "sendReply": True,
                        }
                        for kw in node.value.args[0].keywords:
                            if not isinstance(kw.value, ast.Constant):
                                continue
                            val = kw.value.value
                            if kw.arg == 'llm_name' and isinstance(val, str):
                                llm_chat_action["llm_name"] = val
                            elif kw.arg == 'prompt' and isinstance(val, str):
                                llm_chat_action["prompt"] = val
                            elif kw.arg == 'system_prompt_use_session_vars' and isinstance(val, bool):
                                llm_chat_action["systemPromptUseSessionVars"] = val
                            elif kw.arg == 'store_in_session' and isinstance(val, str):
                                llm_chat_action["storeInSession"] = val
                            elif kw.arg == 'send_reply' and isinstance(val, bool):
                                llm_chat_action["sendReply"] = val
                        if body_var not in actions:
                            actions[body_var] = [llm_chat_action]
                        else:
                            actions[body_var].append(llm_chat_action)
                    elif node.value.args[0].func.id == 'RAGReply':
                        rag_db_name = ""
                        rag_prompt = ""
                        if (
                            len(node.value.args[0].args) >= 1
                            and isinstance(node.value.args[0].args[0], ast.Constant)
                            and isinstance(node.value.args[0].args[0].value, str)
                        ):
                            rag_db_name = node.value.args[0].args[0].value
                        rag_action: Dict[str, Any] = {
                            "type": "rag",
                            "inputPromptMode": "last_user_message",
                            "customInputPrompt": "",
                            "customInputPromptUseSessionVars": False,
                            "promptUseSessionVars": False,
                            "storeInSession": "",
                            "sendReply": True,
                        }
                        for kw in node.value.args[0].keywords:
                            if not isinstance(kw.value, ast.Constant):
                                continue
                            val = kw.value.value
                            if kw.arg == 'rag_db_name' and isinstance(val, str):
                                rag_db_name = val
                            elif kw.arg == 'prompt' and isinstance(val, str):
                                rag_prompt = val
                            elif kw.arg == 'input_prompt_mode' and isinstance(val, str):
                                rag_action["inputPromptMode"] = val
                            elif kw.arg == 'custom_input_prompt' and isinstance(val, str):
                                rag_action["customInputPrompt"] = val
                            elif kw.arg == 'custom_input_prompt_use_session_vars' and isinstance(val, bool):
                                rag_action["customInputPromptUseSessionVars"] = val
                            elif kw.arg == 'prompt_use_session_vars' and isinstance(val, bool):
                                rag_action["promptUseSessionVars"] = val
                            elif kw.arg == 'store_in_session' and isinstance(val, str):
                                rag_action["storeInSession"] = val
                            elif kw.arg == 'send_reply' and isinstance(val, bool):
                                rag_action["sendReply"] = val
                        rag_action["ragDatabaseName"] = rag_db_name
                        rag_action["prompt"] = rag_prompt
                        if body_var not in actions:
                            actions[body_var] = [rag_action]
                        else:
                            actions[body_var].append(rag_action)
                    elif node.value.args[0].func.id == 'DBReply':
                        db_action = {
                            "type": "db_reply",
                            "dbSelectionType": "default",
                            "dbCustomName": "",
                            "dbQueryMode": "llm_query",
                            "dbOperation": "any",
                            "dbSqlQuery": "",
                            "llm_name": "",
                            "inputPromptMode": "last_user_message",
                            "customInputPrompt": "",
                            "customInputPromptUseSessionVars": False,
                            "storeInSession": "",
                            "sendReply": True,
                        }
                        for kw in node.value.args[0].keywords:
                            if not isinstance(kw.value, ast.Constant):
                                continue
                            val = kw.value.value
                            if kw.arg == 'db_selection_type' and isinstance(val, str):
                                db_action["dbSelectionType"] = val
                            elif kw.arg == 'db_custom_name' and isinstance(val, str):
                                db_action["dbCustomName"] = val
                            elif kw.arg == 'db_query_mode' and isinstance(val, str):
                                db_action["dbQueryMode"] = val
                            elif kw.arg == 'db_operation' and isinstance(val, str):
                                db_action["dbOperation"] = val
                            elif kw.arg == 'db_sql_query' and isinstance(val, str):
                                db_action["dbSqlQuery"] = val
                            elif kw.arg == 'llm_name' and isinstance(val, str):
                                db_action["llm_name"] = val
                            elif kw.arg == 'input_prompt_mode' and isinstance(val, str):
                                db_action["inputPromptMode"] = val
                            elif kw.arg == 'custom_input_prompt' and isinstance(val, str):
                                db_action["customInputPrompt"] = val
                            elif kw.arg == 'custom_input_prompt_use_session_vars' and isinstance(val, bool):
                                db_action["customInputPromptUseSessionVars"] = val
                            elif kw.arg == 'store_in_session' and isinstance(val, str):
                                db_action["storeInSession"] = val
                            elif kw.arg == 'send_reply' and isinstance(val, bool):
                                db_action["sendReply"] = val

                        if body_var not in actions:
                            actions[body_var] = [db_action]
                        else:
                            actions[body_var].append(db_action)
                    elif node.value.args[0].func.id == 'WebCrawlLLMReply':
                        web_crawl_action: Dict[str, Any] = {
                            "type": "web_crawl_llm",
                            "initial_url": "",
                            "max_depth": 2,
                            "max_pages": 20,
                            "crawl_format": "markdown",
                            "base_url_prefix": "",
                            "run_crawl": True,
                            "no_crawl_error_message": "No web crawl data is available yet.",
                            "system_message_prefix": "",
                            "systemMessagePrefixUseSessionVars": False,
                            "llm_name": "",
                            "storeInSession": "",
                            "sendReply": True,
                        }
                        for kw in node.value.args[0].keywords:
                            if not isinstance(kw.value, ast.Constant):
                                continue
                            val = kw.value.value
                            if kw.arg == 'initial_url' and isinstance(val, str):
                                web_crawl_action["initial_url"] = val
                            elif kw.arg == 'max_depth' and isinstance(val, int) and not isinstance(val, bool):
                                web_crawl_action["max_depth"] = val
                            elif kw.arg == 'max_pages' and isinstance(val, int) and not isinstance(val, bool):
                                web_crawl_action["max_pages"] = val
                            elif kw.arg == 'crawl_format' and isinstance(val, str):
                                web_crawl_action["crawl_format"] = val
                            elif kw.arg == 'base_url_prefix':
                                web_crawl_action["base_url_prefix"] = val if isinstance(val, str) else ""
                            elif kw.arg == 'run_crawl' and isinstance(val, bool):
                                web_crawl_action["run_crawl"] = val
                            elif kw.arg == 'no_crawl_error_message' and isinstance(val, str):
                                web_crawl_action["no_crawl_error_message"] = val
                            elif kw.arg == 'system_message_prefix':
                                web_crawl_action["system_message_prefix"] = val if isinstance(val, str) else ""
                            elif kw.arg == 'system_message_prefix_use_session_vars' and isinstance(val, bool):
                                web_crawl_action["systemMessagePrefixUseSessionVars"] = val
                            elif kw.arg == 'llm_name' and isinstance(val, str):
                                web_crawl_action["llm_name"] = val
                            elif kw.arg == 'store_in_session' and isinstance(val, str):
                                web_crawl_action["storeInSession"] = val
                            elif kw.arg == 'send_reply' and isinstance(val, bool):
                                web_crawl_action["sendReply"] = val
                        if body_var not in actions:
                            actions[body_var] = [web_crawl_action]
                        else:
                            actions[body_var].append(web_crawl_action)
                    elif node.value.args[0].func.id in (
                        'WebSocketReplyMarkdown', 'WebSocketReplyHTML', 'WebSocketReplySpeech',
                        'WebSocketReplyOptions', 'WebSocketReplyLocation',
                        'WebSocketReplyFile', 'WebSocketReplyImage',
                        'WebSocketReplyDataframe', 'WebSocketReplyPlotly',
                    ):
                        cls_name = node.value.args[0].func.id
                        type_map = {
                            'WebSocketReplyMarkdown': 'ws_markdown',
                            'WebSocketReplyHTML': 'ws_html',
                            'WebSocketReplySpeech': 'ws_speech',
                            'WebSocketReplyOptions': 'ws_options',
                            'WebSocketReplyLocation': 'ws_location',
                            'WebSocketReplyFile': 'ws_file',
                            'WebSocketReplyImage': 'ws_image',
                            'WebSocketReplyDataframe': 'ws_dataframe',
                            'WebSocketReplyPlotly': 'ws_plotly',
                        }
                        ws_action: Dict[str, Any] = {"type": type_map[cls_name], "useSessionVars": False}
                        for kw in node.value.args[0].keywords:
                            if kw.arg == 'options' and isinstance(kw.value, ast.List):
                                opts = [elt.value for elt in kw.value.elts if isinstance(elt, ast.Constant) and isinstance(elt.value, str)]
                                ws_action["ws_options"] = "\n".join(opts)
                                continue
                            if not isinstance(kw.value, ast.Constant):
                                continue
                            val = kw.value.value
                            if kw.arg == 'message' and isinstance(val, str):
                                ws_action["ws_message"] = val
                            elif kw.arg == 'label' and isinstance(val, str):
                                ws_action["ws_options_label"] = val
                            elif kw.arg == 'audio_speed' and isinstance(val, (int, float)) and not isinstance(val, bool):
                                ws_action["ws_audio_speed"] = float(val)
                            elif kw.arg == 'latitude' and isinstance(val, (int, float)) and not isinstance(val, bool):
                                ws_action["ws_latitude"] = float(val)
                            elif kw.arg == 'longitude' and isinstance(val, (int, float)) and not isinstance(val, bool):
                                ws_action["ws_longitude"] = float(val)
                            elif kw.arg == 'use_session_vars' and isinstance(val, bool):
                                ws_action["useSessionVars"] = val
                        if body_var not in actions:
                            actions[body_var] = [ws_action]
                        else:
                            actions[body_var].append(ws_action)
                    elif (
                        node.value.args[0].func.id == 'GUIReplyAction'
                        and node.value.args[0].args
                        and isinstance(node.value.args[0].args[0], ast.Constant)
                        and isinstance(node.value.args[0].args[0].value, str)
                    ):
                        gui_id = node.value.args[0].args[0].value
                        settings = gui_settings.setdefault(gui_id, {"persist": True, "width": "", "is_form": False})
                        for kw in node.value.args[0].keywords:
                            if not isinstance(kw.value, ast.Constant):
                                continue
                            val = kw.value.value
                            if kw.arg in ('persist', 'is_form') and isinstance(val, bool):
                                settings[kw.arg] = val
                            elif kw.arg == 'width' and isinstance(val, str):
                                settings["width"] = val
                        actions.setdefault(body_var, []).append({"type": "gui_reply", "guiId": gui_id})
                elif isinstance(node.value.args[0], ast.Name):
                    # Handle references to CustomCodeAction variables
                    action_var = node.value.args[0].id  # e.g., 'CustomCodeAction_initial'
                    if action_var in custom_code_actions:
                        function_name = custom_code_actions[action_var]  # e.g., 'action_name'
                        actions.setdefault(body_var, []).append({
                            "type": "code",
                            "function": function_name,
                            "code": functions.get(function_name, {}).get("source", ""),
                        })
                    elif action_var in custom_code_sources:
                        actions.setdefault(body_var, []).append({
                            "type": "code",
                            "function": None,
                            "code": custom_code_sources[action_var],
                        })

        # A body that is a single code action keeps its function name, the
        # form the state-body pass analyzes; code mixed with other replies
        # stays a row in the list.
        for body_var, body_actions in actions.items():
            if (
                isinstance(body_actions, list)
                and len(body_actions) == 1
                and body_actions[0].get("type") == "code"
                and body_actions[0]["function"]
            ):
                actions[body_var] = body_actions[0]["function"]




        # Build a var-name -> LLM name map so reasoning states can resolve
        # their ``llm=...`` kwarg back to the registered LLM name.
        # Also collects full LLM definitions so we can emit AgentLLM elements
        # for each registered LLM.
        llm_var_to_name: Dict[str, str] = {}
        # name -> {provider, parameters, num_previous_messages, global_context}
        llm_definitions: Dict[str, Dict[str, Any]] = {}

        _direct_llm_class_to_provider = {
            "LLMOpenAI": "openai",
            "LLMHuggingFace": "huggingface",
            "LLMHuggingFaceAPI": "huggingface_api",
            "LLMReplicate": "replicate",
            "LLMOllama": "ollama",
            "LLMMistral": "mistral",
            "LLMDeepSeek": "deepseek",
            "LLMGoogle": "google",
            "LLMMeta": "meta",
            "LLMAnthropic": "anthropic",
            "LLMQwen": "qwen",
            "LLMxAI": "xai",
            "LLMGroq": "groq",
            "LLMTogether": "together",
            "LLMOpenRouter": "openrouter",
        }

        def _collect_llm_kwargs(call: ast.Call) -> Dict[str, Any]:
            collected: Dict[str, Any] = {}
            for kw in call.keywords:
                if kw.arg is None:
                    continue
                try:
                    collected[kw.arg] = ast.literal_eval(kw.value)
                except (ValueError, SyntaxError):
                    continue
            return collected

        for node in ast.walk(tree):
            # Legacy direct constructor: ``LLMOpenAI(agent=..., name=..., parameters=...)``
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id in _direct_llm_class_to_provider
            ):
                llm_kwargs = _collect_llm_kwargs(node.value)
                resolved_name = llm_kwargs.get("name")
                if isinstance(resolved_name, str) and resolved_name:
                    var_id = node.targets[0].id
                    llm_var_to_name[var_id] = resolved_name
                    llm_definitions.setdefault(resolved_name, {
                        "provider": _direct_llm_class_to_provider[node.value.func.id],
                        "parameters": llm_kwargs.get("parameters") or {},
                        "num_previous_messages": llm_kwargs.get("num_previous_messages", 1),
                        "global_context": llm_kwargs.get("global_context"),
                    })
            # New canonical form: ``agent.new_llm(name='...', provider='...', parameters=..., ...)``
            elif (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)
                and node.value.func.attr == "new_llm"
            ):
                llm_kwargs = _collect_llm_kwargs(node.value)
                resolved_name = llm_kwargs.get("name")
                if isinstance(resolved_name, str) and resolved_name:
                    var_id = node.targets[0].id
                    llm_var_to_name[var_id] = resolved_name
                    llm_definitions.setdefault(resolved_name, {
                        "provider": (llm_kwargs.get("provider") or "openai"),
                        "parameters": llm_kwargs.get("parameters") or {},
                        "num_previous_messages": llm_kwargs.get("num_previous_messages", 1),
                        "global_context": llm_kwargs.get("global_context"),
                    })

        # Detect ``agent.set_default_llm('...')`` so we can round-trip the
        # default-LLM choice through a ``config.default_llm_name`` payload
        # (the LLM list itself is not rendered on the canvas).
        default_llm_name_value: str | None = None
        for call_node in ast.walk(tree):
            if (
                isinstance(call_node, ast.Call)
                and isinstance(call_node.func, ast.Attribute)
                and call_node.func.attr == "set_default_llm"
                and call_node.args
                and isinstance(call_node.args[0], ast.Constant)
                and isinstance(call_node.args[0].value, str)
            ):
                default_llm_name_value = call_node.args[0].value
                break
        # Fallback: when no explicit set_default_llm is present, the agent's
        # default is the first registered LLM (mirroring the metamodel).
        if default_llm_name_value is None and llm_definitions:
            default_llm_name_value = next(iter(llm_definitions))

        # Emit AgentLLM components (one per registered LLM) so the WME
        # round-trips the LLM list defined in the agent customization tab.
        for llm_name, llm_def in llm_definitions.items():
            llm_id = new_id()
            components[llm_id] = {
                "id": llm_id,
                "name": llm_name,
                "type": "AgentLLM",
                "owner": None,
                "provider": llm_def.get("provider", "openai"),
                "parameters": llm_def.get("parameters") or {},
                "num_previous_messages": llm_def.get("num_previous_messages", 1),
                "global_context": llm_def.get("global_context"),
            }
            states_x, states_y = _advance(states_x, states_y, 240, 130)

        # Second pass: collect states and their configurations
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                var_name = node.targets[0].id
                if (
                    isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Attribute)
                    and node.value.func.attr == "new_reasoning_state"
                ):
                    state_id = new_id()
                    state_name = var_name
                    is_initial = False
                    rs_kwargs: Dict[str, Any] = {}
                    llm_var_ref = None
                    llm_literal_name: str | None = None

                    if (
                        node.value.args
                        and isinstance(node.value.args[0], ast.Constant)
                        and isinstance(node.value.args[0].value, str)
                    ):
                        state_name = node.value.args[0].value

                    for kw in node.value.keywords:
                        if kw.arg == "name" and isinstance(kw.value, ast.Constant):
                            state_name = kw.value.value
                        elif kw.arg == "initial" and isinstance(kw.value, ast.Constant):
                            is_initial = bool(kw.value.value)
                        elif kw.arg == "llm":
                            if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                                llm_literal_name = kw.value.value
                            elif isinstance(kw.value, ast.Name):
                                llm_var_ref = kw.value.id
                        else:
                            try:
                                rs_kwargs[kw.arg] = ast.literal_eval(kw.value)
                            except (ValueError, SyntaxError):
                                continue

                    state_var_to_name[var_name] = state_name

                    state_obj = {
                        "id": state_id,
                        "name": state_name,
                        "is_initial": is_initial,
                        "bodies": [],
                        "fallback_bodies": [],
                    }
                    states[var_name] = state_obj
                    # The name is no variable: it must not hide a state whose variable it is.
                    states.setdefault(state_name, state_obj)

                    if llm_literal_name is not None:
                        llm_name_resolved = llm_literal_name
                    elif llm_var_ref:
                        llm_name_resolved = llm_var_to_name.get(llm_var_ref)
                    else:
                        llm_name_resolved = None

                    data = {
                        "name": state_name,
                        "initial": False,
                        "stateType": "reasoning",
                        "bodies": [],
                        "fallbackBodies": [],
                        "llm_name": llm_name_resolved or "",
                        "max_steps": int(rs_kwargs.get("max_steps", 8)),
                        "enable_task_planning": bool(rs_kwargs.get("enable_task_planning", True)),
                        "stream_steps": bool(rs_kwargs.get("stream_steps", True)),
                        "system_prompt": rs_kwargs.get("system_prompt") or "",
                        "fallback_message": rs_kwargs.get("fallback_message") or "",
                    }
                    state_nodes[state_id] = make_node(
                        node_id=state_id, type_="AgentState", data=data,
                        position={"x": states_x, "y": states_y}, width=200, height=110,
                    )
                    nodes.append(state_nodes[state_id])
                    state_rows[state_id] = {}

                    states_x, states_y = _advance(states_x, states_y, 490, 220)
                    continue

                if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == "new_state":
                    state_id = new_id()
                    state_name = var_name  # Default to variable name
                    is_initial = False

                    # ``agent.new_state('Idle')`` passes the name as a positional
                    # arg; the builder emits this form, so check positional args
                    # before falling back to the variable name. Without this,
                    # round-trips lose the original casing because the builder's
                    # ``safe_var_name`` lowercases identifiers (``Idle`` -> ``idle``).
                    if (
                        node.value.args
                        and isinstance(node.value.args[0], ast.Constant)
                        and isinstance(node.value.args[0].value, str)
                    ):
                        state_name = node.value.args[0].value

                    # Try to extract state name and initial flag from keywords
                    for kw in node.value.keywords:
                        if kw.arg == "name" and isinstance(kw.value, ast.Constant):
                            state_name = kw.value.value
                        elif kw.arg == "initial" and isinstance(kw.value, ast.Constant):
                            is_initial = kw.value.value

                    state_var_to_name[var_name] = state_name

                    # Create the state object
                    state_obj = {
                        "id": state_id,
                        "name": state_name,
                        "is_initial": is_initial,
                        "bodies": [],
                        "fallback_bodies": [],
                    }

                    # Store by variable name for transitions
                    states[var_name] = state_obj
                    state_nodes[state_id] = make_node(
                        node_id=state_id, type_="AgentState",
                        data={"name": state_name, "initial": False, "stateType": "standard",
                              "bodies": [], "fallbackBodies": []},
                        position={"x": states_x, "y": states_y}, width=160, height=100,
                    )
                    nodes.append(state_nodes[state_id])
                    state_rows[state_id] = {"actions": [], "fallbackActions": [], "bodies": [], "fallbackBodies": []}

                    # Update position for next element
                    states_x, states_y = _advance(states_x, states_y, 490, 220)
            # Check for state.metadata = Metadata(...) patterns
            elif isinstance(node, ast.Assign):
                if len(node.targets) == 1:
                    target = node.targets[0]
                    if isinstance(target, ast.Attribute) and target.attr == "metadata":
                        state_var = target.value.id if isinstance(target.value, ast.Name) else None
                        if state_var and isinstance(node.value, ast.Call):
                            for kw in node.value.keywords:
                                if kw.arg == "description":
                                    state_comments[state_var] = ast.literal_eval(kw.value)

        # The initial state: the first one marked initial, else the first state.
        initial_state = None
        for state_key, state_info in states.items():
            if state_info["is_initial"]:
                initial_state = state_info
                break
        if not initial_state and states:
            initial_state = states[next(iter(states))]
        if initial_state:
            state_nodes[initial_state["id"]]["data"]["initial"] = True

        # Third pass: process state bodies and transitions
        for node in ast.walk(tree):
            try:
                if (
                    isinstance(node, ast.Expr)
                    and isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Attribute)
                ):
                    if node.value.func.attr == "go_to":
                        source_state = node.value.func.value.id if isinstance(node.value.func.value, ast.Name) else None
                        rel_id = new_id()
                        condition_name = "auto"
                        transition_payload = ""
                        event_name = None
                        target_state = node.value.args[0].id if node.value.args and isinstance(node.value.args[0], ast.Name) else None

                        call_chain = node.value.func.value
                        custom_conditions: list[str] = []
                        unread_conditions = False

                        while isinstance(call_chain, ast.Call) and isinstance(call_chain.func, ast.Attribute):
                            chain_attr = call_chain.func.attr

                            if chain_attr == "with_condition":
                                if call_chain.args and isinstance(call_chain.args[0], ast.Name):
                                    condition_func_name = call_chain.args[0].id
                                    custom_conditions.insert(0, _resolve_condition_source(condition_func_name))
                                else:
                                    unread_conditions = True
                                call_chain = call_chain.func.value
                                continue

                            if isinstance(call_chain.func.value, ast.Name):
                                source_state = call_chain.func.value.id

                            if chain_attr == "when_intent_matched":
                                condition_name = "when_intent_matched"
                                if call_chain.args and isinstance(call_chain.args[0], ast.Name):
                                    intent_var = call_chain.args[0].id
                                    # Resolve the variable back to its declared
                                    # intent name. The builder emits lowercased
                                    # variable identifiers, so without this lookup
                                    # the round-tripped intentName would not match
                                    # the intent definition's name and downstream
                                    # generation would emit an undefined reference.
                                    transition_payload = intent_var_to_name.get(intent_var, intent_var)
                            elif chain_attr == "when_no_intent_matched":
                                condition_name = "when_no_intent_matched"
                            elif chain_attr == "when_variable_matches_operation":
                                condition_name = "when_variable_operation_matched"
                                transition_payload = {}
                                for kw in call_chain.keywords:
                                    if kw.arg == "operation" and isinstance(kw.value, ast.Attribute):
                                        operator_name = kw.value.attr
                                        operator_map = {
                                            "eq": "==",
                                            "lt": "<",
                                            "le": "<=",
                                            "ge": ">=",
                                            "gt": ">",
                                            "ne": "!=",
                                        }
                                        transition_payload["operator"] = operator_map.get(operator_name, operator_name)
                                    elif kw.arg == "var_name" and isinstance(kw.value, ast.Constant):
                                        transition_payload["variable"] = kw.value.value
                                    elif kw.arg == "target":
                                        # The editor keeps the target as text and blanks any other type.
                                        transition_payload["targetValue"] = (
                                            str(kw.value.value) if isinstance(kw.value, ast.Constant)
                                            else ast.unparse(kw.value)
                                        )
                            elif chain_attr == "when_file_received":
                                condition_name = "when_file_received"
                                _reverse_mime = {
                                    "application/pdf": "pdf",
                                    "text/plain": "txt",
                                    "application/json": "json",
                                    "text/csv": "csv",
                                    "text/xml": "xml",
                                    "image/png": "png",
                                    "image/jpeg": "jpg",
                                    "image/gif": "gif",
                                    "audio/mpeg": "mp3",
                                    "video/mp4": "mp4",
                                }
                                if call_chain.args:
                                    arg = call_chain.args[0]
                                    if isinstance(arg, ast.Constant):
                                        raw = arg.value
                                        transition_payload = _reverse_mime.get(raw, raw)
                                    elif isinstance(arg, ast.List):
                                        values = [elt.value for elt in arg.elts if isinstance(elt, ast.Constant)]
                                        transition_payload = ", ".join(_reverse_mime.get(v, v) for v in values)
                            elif chain_attr == "when_form_submitted":
                                condition_name = "when_form_submitted"
                                form_id = None
                                for kw in call_chain.keywords:
                                    if kw.arg == "form_id" and isinstance(kw.value, ast.Constant):
                                        form_id = kw.value.value
                                if form_id is None and call_chain.args:
                                    arg0 = call_chain.args[0]
                                    if isinstance(arg0, ast.Constant):
                                        form_id = arg0.value
                                transition_payload = form_id or ""
                            elif chain_attr == "when_event":
                                condition_name = "custom_transition"
                                selected_event = "None"
                                gui_event_message_id = None
                                if call_chain.args:
                                    event_arg = call_chain.args[0]
                                    if isinstance(event_arg, ast.Call) and isinstance(event_arg.func, ast.Name):
                                        event_name = event_arg.func.id
                                        selected_event = event_name
                                        # Extract GUIEvent(message_id=...) keyword arg
                                        if event_name == "GUIEvent":
                                            for kw in event_arg.keywords:
                                                if kw.arg == "message_id" and isinstance(kw.value, ast.Constant):
                                                    gui_event_message_id = kw.value.value
                                    elif isinstance(event_arg, ast.Name):
                                        event_name = event_arg.id
                                        selected_event = event_name

                                transition_payload = {
                                    "event": selected_event,
                                    "conditions": custom_conditions,
                                }
                                if gui_event_message_id is not None:
                                    transition_payload["guiEventGuiId"] = gui_event_message_id
                            elif chain_attr == "when_condition":
                                condition_name = "custom_transition"
                                if call_chain.args and isinstance(call_chain.args[0], ast.Name):
                                    condition_func_name = call_chain.args[0].id
                                    custom_conditions.insert(0, _resolve_condition_source(condition_func_name))
                                else:
                                    unread_conditions = True

                                transition_payload = {
                                    "event": "None",
                                    "conditions": custom_conditions,
                                }

                            break

                        if source_state in states and target_state in states:
                            source_id = states[source_state]["id"]
                            target_id = states[target_state]["id"]
                            source_dir, target_dir = determine_connection_direction(
                                _bounds(state_nodes[source_id]), _bounds(state_nodes[target_id])
                            )

                            transition_type = "custom" if condition_name == "custom_transition" else "predefined"
                            if warnings is not None and (
                                unread_conditions or (custom_conditions and transition_type == "predefined")
                            ):
                                warnings.append(
                                    f"The transition from '{states[source_state]['name']}' to "
                                    f"'{states[target_state]['name']}' combines a predefined condition with others, "
                                    "which the diagram cannot show; only part of its conditions was imported."
                                )
                            edge_data: Dict[str, Any] = {"name": event_name or "", "transitionType": transition_type}
                            if transition_type == "custom":
                                custom_block = {
                                    "event": event_name or "None",
                                    "condition": (
                                        transition_payload.get("conditions", [])
                                        if isinstance(transition_payload, dict)
                                        else []
                                    ),
                                }
                                # Preserve GUIEvent.message_id so the round-trip is lossless.
                                if isinstance(transition_payload, dict) and transition_payload.get("guiEventGuiId"):
                                    custom_block["guiEventGuiId"] = transition_payload["guiEventGuiId"]
                                edge_data["custom"] = custom_block
                            else:
                                predefined_block = {"predefinedType": condition_name}
                                value_key = _PREDEFINED_VALUE_KEYS.get(condition_name)
                                if value_key:
                                    predefined_block[value_key] = (
                                        transition_payload if isinstance(transition_payload, str) else ""
                                    )
                                elif transition_payload not in (None, ""):
                                    predefined_block["conditionValue"] = transition_payload
                                edge_data["predefined"] = predefined_block
                            edges.append(make_edge(
                                rel_id, source_id, target_id, "AgentStateTransition", edge_data,
                                source_handle=source_dir, target_handle=target_dir,
                            ))

                    # Handle set_body
                    elif node.value.func.attr == "set_body":
                        try:
                            _set_body(node, fallback=False)
                        except Exception as e:
                            logger.error("Error processing agent body: %s", e, exc_info=True)
                            _note_unread(warnings, "a state body", e)
                            continue

                    # Add handling for fallback bodies
                    elif node.value.func.attr == "set_fallback_body":
                        try:
                            _set_body(node, fallback=True)
                        except Exception as e:
                            logger.warning("Error processing agent fallback body: %s", e, exc_info=True)
                            _note_unread(warnings, "a fallback body", e)
                            continue
            except Exception as e:
                logger.error("Error processing agent state machine: %s", e, exc_info=True)
                _note_unread(warnings, "a statement", e)
                continue

        # Position for comments
        comment_x = -970
        comment_y = -300

        # Create comment nodes from metadata
        # 1. Agent comment (unlinked)
        if agent_comment:
            nodes.append(make_node(
                node_id=new_id(), type_="comment", data={"name": agent_comment},
                position={"x": comment_x, "y": comment_y}, width=200, height=100,
            ))
            comment_y += 130

        # 2. State comments (linked to states)
        for state_var, comment_text in state_comments.items():
            if state_var in states:
                state_id = states[state_var]["id"]
                comment = make_node(
                    node_id=new_id(), type_="comment", data={"name": comment_text},
                    position={"x": comment_x, "y": comment_y}, width=200, height=100,
                )
                nodes.append(comment)
                source_dir, target_dir = determine_connection_direction(
                    _bounds(comment), _bounds(state_nodes[state_id])
                )
                edges.append(make_edge(
                    new_id(), comment["id"], state_id, "CommentLink", {},
                    source_handle=source_dir, target_handle=target_dir,
                ))
                comment_y += 130

        # AgentGUI components: the GUI design plus the settings carried by its replies.
        for gui_id, gui_json in gui_jsons.items():
            gui_element_id = new_id()
            settings = gui_settings.get(gui_id, {"persist": True, "width": "", "is_form": False})
            components[gui_element_id] = {
                "id": gui_element_id,
                "name": gui_id,
                "type": "AgentGUI",
                "owner": None,
                "gui_id": gui_id,
                "persist": settings["persist"],
                "width": settings["width"],
                "is_form": settings["is_form"],
                "guiModel": gui_json,
            }

        return model({"default_llm_name": default_llm_name_value} if default_llm_name_value else None)

    except Exception as e:
        logger.exception("Error converting agent BUML to JSON; returning partial diagram")
        if warnings is not None:
            warnings.append(
                f"The agent file could be read only up to an unsupported statement ({type(e).__name__}: {e}); "
                "the diagram holds what was read before it, the rest of the file is not imported."
            )
        return model()


def agent_buml_to_json(content: str, warnings: Optional[List[str]] = None) -> Dict[str, Any]:
    """Convert agent B-UML Python code to the v4 AgentDiagram wire shape.

    Canvas: ``AgentState`` nodes (inline ``data.bodies`` / ``data.fallbackBodies``
    action rows, ``data.initial``, reasoning states as ``data.stateType ==
    'reasoning'``), ``comment`` nodes, ``AgentStateTransition`` and
    ``CommentLink`` edges. Off-canvas: intents (+ ``AgentIntentBody`` entries),
    LLMs, RAG databases, tools, skills, workspaces and GUIs in the top-level
    ``components`` map.

    ``warnings`` receives a message for every part of the file that could not
    be read and is missing from the diagram (the parser recognises the forms
    the B-UML exporter writes, not every way to build an agent).
    """
    model = _parse_agent(content, warnings)
    _restore_a2a_tags(model, _read_a2a(content))
    return model


def _read_a2a(content: str) -> Dict[str, Any]:
    """The ``<agent>._a2a = {...}`` literal ``agent_model_to_code`` writes, or {}."""
    for node in ast.parse(content).body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Attribute) and node.targets[0].attr == "_a2a"):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                return {}
            return value if isinstance(value, dict) else {}
    return {}


def _restore_a2a_tags(model: Dict[str, Any], a2a: Dict[str, Any]) -> None:
    """Put the a2a tags back where the editor keeps them: ``a2a:out`` lines on the
    state's ``data.description``, ``a2a:in`` on the transition's ``data.name``."""
    states = {n["id"]: n["data"] for n in model["nodes"] if n["type"] == "AgentState"}
    by_name = {data.get("name"): data for data in states.values()}
    if not all(isinstance(a2a.get(key) or [], list) for key in ("outbound", "inbound")):
        return
    for edge in a2a.get("outbound") or []:
        line = format_a2a_line(edge)
        data = by_name.get(edge.get("state")) if line else None
        if data is not None:
            data["description"] = f"{data['description']}\n{line}" if data.get("description") else line
    for edge in a2a.get("inbound") or []:
        line = format_a2a_line(edge)
        if not line:
            continue
        for transition in model["edges"]:
            data = transition["data"]
            if (transition["type"] == "AgentStateTransition"
                    and not str(data.get("name", "")).startswith("a2a:")
                    and (states.get(transition["source"]) or {}).get("name") == edge.get("source_state")
                    and (states.get(transition["target"]) or {}).get("name") == edge.get("target_state")
                    and (data.get("predefined") or {}).get("intentName", "") == edge.get("intent", "")):
                data["name"] = line
                break
