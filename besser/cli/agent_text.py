"""What a conversational agent or a state machine holds, in the words of ``besser info`` and of the ``besser model``
answers."""

from __future__ import annotations

import re
from typing import Any, Callable

from besser.BUML.metamodel.state_machine.agent import (
    Agent,
    AgentReply,
    Auto,
    DBReply,
    FileTypeMatcher,
    FormSubmitMatcher,
    GUIReplyAction,
    IntentMatcher,
    LLMChatReply,
    LLMReply,
    RAGReply,
    ReasoningState,
    VariableOperationMatcher,
    WebCrawlLLMReply,
    WebSocketReplyHTML,
    WebSocketReplyMarkdown,
    WebSocketReplyOptions,
    WebSocketReplySpeech,
    llm_provider_key,
)
from besser.BUML.metamodel.state_machine.state_machine import CustomCodeAction, Event, StateMachine

# The intent the metamodel matches when no other does (AgentState.when_no_intent_matched).
_FALLBACK_INTENT = "fallback_intent"
WORDS_FOR_FALLBACK = "when no intent matches"
_SYMBOLS = {"eq": "==", "ne": "!=", "gt": ">", "ge": ">=", "lt": "<", "le": "<="}
# The replies that are a text -> how they are called, when they are not plain text.
_TEXT_REPLIES = {AgentReply: "", WebSocketReplyMarkdown: "markdown ", WebSocketReplyHTML: "html ",
                 WebSocketReplySpeech: "speech "}


def variable_condition(name: str, operation: str, target: Any) -> str:
    """``age >= 18``: a comparison of the ``operator`` module on a session variable."""
    return f"{name} {_SYMBOLS.get(operation, operation)} {target!r}"


def trigger_text(transition: Any) -> str:
    """What makes the model take ``transition``: ``on greeting``, ``when age >= 18``, ``on event paid when
    in_stock()``, ``at once``."""
    words = []
    for condition in transition.conditions or []:
        if isinstance(condition, IntentMatcher):
            words.append(WORDS_FOR_FALLBACK if condition.intent.name == _FALLBACK_INTENT
                         else f"on {condition.intent.name}")
        elif isinstance(condition, VariableOperationMatcher):
            words.append("when " + variable_condition(
                condition.var_name, getattr(condition.operation, "__name__", "?"), condition.target))
        elif isinstance(condition, FileTypeMatcher):
            types = condition.allowed_types
            types = [types] if isinstance(types, str) else types
            words.append(f"on a file{' of type ' + ', '.join(types) if types else ''}")
        elif isinstance(condition, FormSubmitMatcher):
            words.append(f"on form {condition.form_id}" if condition.form_id else "on a form")
        elif not isinstance(condition, Auto):
            words.append(f"when {condition.name}()")
    # An event of the agent metamodel says no more than its condition.
    if transition.event is not None and (type(transition.event) is Event or not words):
        return " ".join([f"on event {transition.event.name}", *([" and ".join(words)] if words else [])])
    return " and ".join(words) or "at once"


def action_text(action: Any) -> str:
    """One action of a body: ``"Hello!"``, ``llm "Answer briefly" (gpt-4o-mini), saved as tip``, ``code greet()``."""
    saved = getattr(action, "store_in_session", None)
    return _action_text(action) + (f", saved as {saved}" if saved else "")


def _action_text(action: Any) -> str:
    for kind, word in _TEXT_REPLIES.items():
        if isinstance(action, kind):
            return f'{word}"{action.message}"'
    if isinstance(action, (LLMReply, LLMChatReply)):
        return _asks("llm" if isinstance(action, LLMReply) else "chat", action.prompt, action.llm_name)
    if isinstance(action, RAGReply):
        return _asks("rag", action.prompt, action.rag_db_name)
    if isinstance(action, DBReply):
        return _asks("db", action.db_sql_query or action.custom_input_prompt, action.llm_name)
    if isinstance(action, WebCrawlLLMReply):
        return _asks("web", action.initial_url, action.llm_name)
    if isinstance(action, WebSocketReplyOptions):
        return "options " + (f'"{action.label}" ' if action.label else "") + " | ".join(map(str, action.options))
    if isinstance(action, GUIReplyAction):
        return f"gui {action.gui_id}"
    if isinstance(action, CustomCodeAction):
        name = action.code.partition("def ")[2].partition("(")[0].strip()
        return f"code {name}()" if name else "code"
    return type(action).__name__


def _asks(word: str, text: str | None, source: str | None) -> str:
    return word + (f' "{text}"' if text else "") + (f" ({source})" if source else "")


def describe_agent(agent: Agent) -> dict[str, Any]:
    """The content of an agent as ``besser info --json`` gives it."""
    return {
        "intents": [{"name": intent.name, "training_sentences": list(intent.training_sentences),
                     "description": intent.description} for intent in agent.intents],
        "llms": [{"name": llm.name, "provider": llm_provider_key(llm), "parameters": dict(llm.parameters or {}),
                  "default": llm.name == agent.default_llm_name} for llm in agent.llms],
        "tools": [{"name": tool.name, "description": tool.description} for tool in agent.tools],
        "skills": [{"name": skill.name, "description": skill.description} for skill in agent.skills],
        "workspaces": [{"name": workspace.name, "path": workspace.path, "writable": workspace.writable}
                       for workspace in agent.workspaces],
        "rags": [{"name": rag.name, "llm": rag.llm_name} for rag in agent.rags],
        "states": [_describe_state(state, agent) for state in agent.states],
    }


def describe_state_machine(machine: StateMachine) -> dict[str, Any]:
    """The content of a state machine as ``besser info --json`` gives it."""
    return {"states": [{"name": state.name, "initial": state.initial, "final": state.final, "body": _actions(state.body),
                        "fallback": _actions(state.fallback_body), "transitions": _transitions(state)}
                       for state in machine.states]}


def _actions(body: Any) -> list[str]:
    return [action_text(action) for action in (body.actions if body else [])]


def _transitions(state: Any) -> list[dict[str, str]]:
    return [{"to": transition.dest.name, "trigger": trigger_text(transition)} for transition in state.transitions]


def _describe_state(state: Any, agent: Agent) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "name": state.name,
        "initial": state.initial,
        "replies": _actions(state.body),
        "fallback": _actions(state.fallback_body),
        "transitions": _transitions(state),
    }
    if isinstance(state, ReasoningState):
        entry["reasoning"] = {"llm": state.llm or agent.default_llm_name, "max_steps": state.max_steps,
                              "system_prompt": state.system_prompt}
    return entry


# A custom condition: the editor gives it a name of its own.
_CONDITION_NAME = re.compile(r"\bwhen \w+\(\)")
# The editor keeps a target as text; the generated agent compares '18' as the number 18, and 'True' is True.
_NUMBER = r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?"
_VALUE_AS_TEXT = re.compile(rf"( [<>]=? (?='{_NUMBER}')| [=!]= (?='(?:{_NUMBER}|True|False)'))'([^']*)'")


def lost_in(before: StateMachine, after: StateMachine) -> list[str]:
    """What the states of ``before`` do and those of ``after``, the same model read back from another format, do
    not: ``state hours: code log()``."""
    describe = describe_agent if isinstance(before, Agent) else describe_state_machine
    body = "replies" if isinstance(before, Agent) else "body"
    kept = {state["name"]: state for state in describe(after)["states"]}
    lost = []
    for state in describe(before)["states"]:
        new = kept.get(state["name"], {body: [], "fallback": [], "transitions": []})
        missing = [text for key in (body, "fallback") for text in state[key] if text not in new[key]]
        ways = {_way(transition) for transition in new["transitions"]}
        missing += [_way(transition) for transition in state["transitions"] if _way(transition) not in ways]
        if missing:
            lost.append(f"state {state['name']}: {', '.join(_short(text) for text in missing)}")
    return lost


def _way(transition: dict[str, str]) -> str:
    trigger = _VALUE_AS_TEXT.sub(r"\1\2", _CONDITION_NAME.sub("when a condition holds", transition["trigger"]))
    return f"-> {transition['to']} {trigger}"


def _short(text: str, width: int = 100) -> str:
    """``text`` on one line, cut at ``width`` characters."""
    text = text.replace("\n", "\\n")
    return text if len(text) <= width else f"{text[:width - 3]}..."


def agent_lines(entry: dict[str, Any], full: bool = False) -> list[str]:
    """The lines of the text report for the ``describe_agent`` keys of ``entry``; long texts (an LLM's
    instructions) are cut unless ``full``."""
    def shown(text: str) -> str:
        return text if full else _short(text)

    lines = []
    for intent in entry["intents"]:
        sentences = ", ".join(f'"{sentence}"' for sentence in intent["training_sentences"])
        description = f" ({intent['description']})" if intent["description"] else ""
        lines.append(f"intent {intent['name']}{description}: {sentences or 'no training sentences'}")
    for llm in entry["llms"]:
        lines.append(f"llm {llm['name']} ({llm['provider']}{', default' if llm['default'] else ''})"
                     + "".join(f" {name}={value}" for name, value in llm["parameters"].items()))
    for kind in ("tool", "skill"):
        for item in entry[f"{kind}s"]:
            lines.append(f"{kind} {item['name']}" + (f": {item['description']}" if item["description"] else ""))
    for workspace in entry["workspaces"]:
        lines.append(f"workspace {workspace['name']}: {workspace['path']}"
                     + ("" if workspace["writable"] else " (read only)"))
    for rag in entry["rags"]:
        lines.append(f"rag {rag['name']} ({rag['llm']})")
    lines += state_lines(entry, shown)
    return lines


def state_lines(entry: dict[str, Any], shown: Callable[[str], str] = _short) -> list[str]:
    """The lines of the text report for the states of ``entry`` and their transitions."""
    lines = []
    for state in entry["states"]:
        does = [shown(reply) for reply in state.get("replies", state.get("body"))]
        reasoning = state.get("reasoning")
        if reasoning:
            prompt = f' "{shown(reasoning["system_prompt"])}"' if reasoning["system_prompt"] else ""
            does.append(f"reasoning{prompt} ({reasoning['llm']}, at most {reasoning['max_steps']} steps)")
        if state["fallback"]:
            does.append(f"else {' + '.join(map(shown, state['fallback']))}")
        marks = ", ".join(mark for mark in ("initial", "final") if state.get(mark))
        lines.append(f"state {state['name']}{f' ({marks})' if marks else ''}"
                     + (f": {'; '.join(does)}" if does else ""))
        lines += [f"  -> {transition['to']} {transition['trigger']}" for transition in state["transitions"]]
    return lines
