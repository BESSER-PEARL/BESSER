"""Pydantic models of the v4 diagram wire format (React Flow ``{nodes, edges}``).

The one machine-readable description of the UML diagram JSON that the web editor saves and sends,
that ``services/converters/json_to_buml`` reads and that ``services/converters/buml_to_json`` writes.
``scripts/export_diagram_schema.py`` exports it to ``schemas/diagram-v4.schema.json``, from which the
editor generates its TypeScript types and against which the modeling agent checks what it emits.
The prose companion, with the v3 history and the mapping rules, is
``docs/source/migrations/uml-v4-shape.md``; the decision record is
``docs/source/contributing/adr-diagram-json-contract.rst``.

Scope: the nine UML diagram types the backend converts. GUI (GrapesJS), quantum-circuit and
knowledge-graph models keep formats of their own and are not described here, nor are the other
diagram types the editor library can draw but BESSER does not convert.

How open it is: every node ``type`` and edge ``type`` a diagram may hold is listed (the backend skips
or rejects anything else), and the fields the converters read or write are typed. Unknown *extra*
fields are allowed everywhere (``extra="allow"``): React Flow adds its own (``selected``,
``zIndex``, ...), and the editor keeps presentation fields the backend ignores. Optional fields are
optional because the backend accepts their absence; ``buml_to_json`` writes the full node envelope
(``position``, ``width``, ``height``, ``measured``) and edge envelope (handles, ``data.points``).

The backend does not validate requests against these models yet (``DiagramInput.model`` stays a
``dict``); the tests check that the converters' input fixtures and output match them.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, RootModel

# Version of the schema file, not of the model format (that is ``version`` = "4.x.y" on a model).
# Bump the major on a change that rejects JSON the previous schema accepted, else the minor.
DIAGRAM_SCHEMA_VERSION = "1.4.0"

V4_MODEL_VERSION_PATTERN = r"^4\."


class _Open(BaseModel):
    """Unknown fields are kept and allowed; no coercion (a "false" string is not a boolean), as in the
    exported JSON Schema."""

    model_config = ConfigDict(extra="allow", strict=True)


# ---------------------------------------------------------------------------
# Geometry and the node / edge envelope
# ---------------------------------------------------------------------------

class Point(_Open):
    x: float
    y: float


class Size(_Open):
    width: float
    height: float


class Measured(_Open):
    """React Flow's measured size; either side may be missing."""

    width: float | None = None
    height: float | None = None


class _Node(_Open):
    """A React Flow node. ``parentId`` is the containment (v3 ``owner``); a child's position is
    relative to its parent."""

    id: str
    position: Point
    width: float | None = None
    height: float | None = None
    measured: Measured | None = None
    parentId: str | None = None
    locked: bool | None = Field(
        default=None,
        description="Editor state, not B-UML: cannot be moved, resized, edited or deleted; absent when unlocked. "
                    "The backend neither reads nor writes it.",
    )


class _Edge(_Open):
    """A React Flow edge between two node ids; the handles encode the attachment side."""

    id: str
    source: str
    target: str
    sourceHandle: str | None = None
    targetHandle: str | None = None
    locked: bool | None = Field(
        default=None,
        description="Editor state, not B-UML: cannot be reconnected, edited or deleted; absent when unlocked. "
                    "The backend neither reads nor writes it.",
    )


class _Data(_Open):
    """Presentation fields every element may carry."""

    fillColor: str | None = None
    strokeColor: str | None = None
    textColor: str | None = None
    highlight: str | None = None
    description: str | None = None
    assessmentNote: str | None = None


class _NamedData(_Data):
    name: str


class EdgeData(_Open):
    """``data`` of an edge: the label and the bend points."""

    name: str | None = None
    label: str | None = None
    points: list[Point] = Field(default_factory=list)
    isManuallyLayouted: bool | None = None


# ---------------------------------------------------------------------------
# Elements every diagram type may hold
# ---------------------------------------------------------------------------

class NoteData(_Data):
    name: str | None = None


class NoteNode(_Node):
    """A free note (``comment``, linked to elements by ``CommentLink`` edges) or one of the editor's
    title / colour-legend boxes, which the backend ignores."""

    type: Literal["comment", "colorDescription", "titleAndDesctiption"]
    data: NoteData = Field(default_factory=NoteData)


class CommentLinkEdge(_Edge):
    type: Literal["CommentLink"]
    data: EdgeData = Field(default_factory=EdgeData)


# ---------------------------------------------------------------------------
# ClassDiagram
# ---------------------------------------------------------------------------

Visibility = Literal["public", "private", "protected", "package"]


class MethodParameter(_Open):
    id: str
    name: str
    parameterType: str | None = None
    defaultValue: Any = None


class ClassifierMember(_Open):
    """An attribute row, a method row or an enumeration literal of a ``class`` node."""

    id: str
    name: str
    attributeType: str | None = Field(
        default=None, description="'str', 'int', 'float', 'bool', 'date', 'datetime', 'time', 'any' or a type name; "
                          "on a method row the return type ('any' = untyped).")
    visibility: Visibility | None = None
    code: str | None = None
    implementationType: Literal[
        "none", "code", "bal", "state_machine", "quantum_circuit", "neural_network"] | None = None
    stateMachineId: str | None = None
    quantumCircuitId: str | None = None
    neuralNetworkId: str | None = None
    isOptional: bool | None = None
    isDerived: bool | None = None
    isId: bool | None = None
    isExternalId: bool | None = None
    defaultValue: Any = None
    parameters: list[MethodParameter] | None = None
    returnType: str | None = None
    timestamp: str | None = None


class OCLConstraintRow(_Open):
    id: str
    name: str | None = None
    expression: str
    kind: Literal["invariant", "precondition", "postcondition"] | None = None
    constraintName: str | None = None
    targetMethodId: str | None = None


class ClassData(_NamedData):
    stereotype: str | None = Field(
        default=None, description="null for a class, else 'Abstract', 'Interface' or 'Enumeration' "
                          "(read case-insensitively).")
    attributes: list[ClassifierMember] = Field(default_factory=list)
    methods: list[ClassifierMember] = Field(default_factory=list)
    oclConstraints: list[OCLConstraintRow] | None = None
    icon: str | None = None
    uri: str | None = None
    timestamp: str | None = None


class ClassNode(_Node):
    type: Literal["class"]
    data: ClassData


class PackageNode(_Node):
    type: Literal["package"]
    data: _NamedData


class OCLConstraintData(_Data):
    name: str | None = None
    expression: str | None = Field(default=None, description="The full 'context ...' OCL text.")
    kind: Literal["invariant", "precondition", "postcondition"] | None = None
    constraintName: str | None = None
    targetMethodId: str | None = None
    timestamp: str | None = None


class OCLConstraintNode(_Node):
    type: Literal["ClassOCLConstraint"]
    data: OCLConstraintData


class AssociationData(EdgeData):
    sourceRole: str | None = None
    sourceMultiplicity: str | None = None
    targetRole: str | None = None
    targetMultiplicity: str | None = None
    sourceNavigable: bool | None = None
    targetNavigable: bool | None = None
    timestamp: str | None = None
    sourceTimestamp: str | None = None
    targetTimestamp: str | None = None


class AssociationEdge(_Edge):
    """``ClassUnidirectional`` is legacy input, read as a bidirectional association whose source end is
    not navigable; the backend writes ``ClassBidirectional`` / ``ClassComposition``."""

    type: Literal["ClassBidirectional", "ClassUnidirectional", "ClassAggregation", "ClassComposition",
                  "ClassDependency"]
    data: AssociationData = Field(default_factory=AssociationData)


class ClassLinkEdge(_Edge):
    type: Literal["ClassInheritance", "ClassRealization", "ClassOCLLink", "ClassLinkRel"]
    data: AssociationData = Field(default_factory=AssociationData)


class _Diagram(_Open):
    """The model envelope shared by every diagram type."""

    version: str = Field(pattern=V4_MODEL_VERSION_PATTERN, description="'4.x.y'.")
    id: str | None = None
    title: str | None = None
    size: Size | None = None
    interactive: dict[str, Any] | None = None
    assessments: dict[str, Any] | None = None
    locked: bool | None = Field(
        default=None,
        description="Editor state, not B-UML: the whole diagram is read-only; absent when unlocked. "
                    "The backend neither reads nor writes it.",
    )


class ClassDiagram(_Diagram):
    type: Literal["ClassDiagram"]
    timestamp: str | None = None
    nodes: list[Annotated[ClassNode | PackageNode | OCLConstraintNode | NoteNode, Field(discriminator="type")]]
    edges: list[Annotated[AssociationEdge | ClassLinkEdge | CommentLinkEdge, Field(discriminator="type")]]


# ---------------------------------------------------------------------------
# ObjectDiagram and UserDiagram
# ---------------------------------------------------------------------------

class PersonalizationSpec(_Open):
    """UserDiagram personalization rules of a profile box or an attribute row. Each part is an open
    object of the editor's choices (e.g. ``presentation.language``, ``presentation.conversationalTone``,
    ``modality.outputModalities``, ``content.adaptContentToUserProfile``, ``gui.modality.readAloud``)."""

    presentation: dict[str, Any] | None = None
    modality: dict[str, Any] | None = None
    content: dict[str, Any] | None = None
    gui: dict[str, Any] | None = None


class ProfilePersonalizationRule(_Open):
    """One rule set of a ``User`` profile, captured by the editor before it merges boxes."""

    source: Literal["profile", "box", "attribute"] | None = None
    elementId: str | None = Field(default=None, description="Id of the box or row the rules were set on.")
    className: str | None = None
    attribute: str | None = Field(default=None, description="source 'attribute' only: the row's text.")
    rules: PersonalizationSpec | None = None


class ObjectSlot(_Open):
    id: str
    name: str
    attributeId: str | None = None
    attributeType: str | None = None
    value: Any = None
    defaultValue: Any = None
    visibility: Visibility | None = None
    attributeOperator: str | None = Field(default=None, description="UserDiagram rows; the backend writes '=='.")
    personalization: PersonalizationSpec | None = Field(
        default=None, description="UserDiagram rows: rules that apply when this criterion matches.")


class ObjectData(_NamedData):
    classId: str | None = Field(default=None, description="Id of the class node in the referenced ClassDiagram.")
    className: str | None = None
    attributes: list[ObjectSlot] = Field(default_factory=list)
    methods: list[ObjectSlot] = Field(default_factory=list)
    icon: str | None = None
    displayLabel: str | None = Field(
        default=None, description="UserDiagram: header shown instead of the name (attribute palette chips).")
    personalization: PersonalizationSpec | None = Field(
        default=None, description="UserDiagram: profile-level rules (on the root ``User`` box) or box-level rules.")
    profilePersonalizationRules: list[ProfilePersonalizationRule] | None = Field(
        default=None, description="UserDiagram, root ``User`` box: every rule of the profile, captured before the "
                                  "editor merges boxes; read instead of walking the boxes when present.")


class ObjectNode(_Node):
    """An object (``objectName``) or a user-model object (``UserModelName``); the object processor
    reads both."""

    type: Literal["objectName", "UserModelName"]
    data: ObjectData


class ObjectLinkData(EdgeData):
    associationId: str | None = None
    sourceRole: str | None = None
    sourceMultiplicity: str | None = None
    targetRole: str | None = None
    targetMultiplicity: str | None = None


class ObjectLinkEdge(_Edge):
    type: Literal["ObjectLink", "UserModelLink"]
    data: ObjectLinkData = Field(default_factory=ObjectLinkData)


class ObjectDiagram(_Diagram):
    type: Literal["ObjectDiagram"]
    referenceDiagramData: dict[str, Any] | None = Field(
        default=None, description="The ClassDiagram model the objects instantiate.")
    nodes: list[Annotated[ObjectNode | NoteNode, Field(discriminator="type")]]
    edges: list[Annotated[ObjectLinkEdge | CommentLinkEdge, Field(discriminator="type")]]


class UserDiagram(_Diagram):
    type: Literal["UserDiagram"]
    nodes: list[Annotated[ObjectNode | NoteNode, Field(discriminator="type")]]
    edges: list[Annotated[ObjectLinkEdge | CommentLinkEdge, Field(discriminator="type")]]


# ---------------------------------------------------------------------------
# StateMachineDiagram
# ---------------------------------------------------------------------------

class StateBodyRow(_Open):
    id: str
    name: str


class StateData(_NamedData):
    stereotype: str | None = None
    italic: bool | None = None
    underline: bool | None = None
    bodies: list[StateBodyRow] = Field(default_factory=list)
    fallbackBodies: list[StateBodyRow] = Field(default_factory=list)


class StateNode(_Node):
    type: Literal["State"]
    data: StateData


class StateMarkerData(_Data):
    name: str | None = None
    classId: str | None = Field(default=None, description="StateObjectNode only.")


class StateMarkerNode(_Node):
    type: Literal["StateActionNode", "StateObjectNode", "StateInitialNode", "StateFinalNode", "StateMergeNode",
                  "StateForkNode", "StateForkNodeHorizontal"]
    data: StateMarkerData = Field(default_factory=StateMarkerData)


class StateCodeBlockData(_Data):
    name: str | None = None
    code: str
    language: str | None = Field(default=None, description="'python' or 'bal'.")


class StateCodeBlockNode(_Node):
    type: Literal["StateCodeBlock"]
    data: StateCodeBlockData


class StateTransitionData(EdgeData):
    guard: str | None = None
    params: list[str] | dict[str, str] | None = Field(
        default=None, description="The event's parameters, in order; older files hold a {'0': ..., '1': ...} dict.")


class StateTransitionEdge(_Edge):
    type: Literal["StateTransition"]
    data: StateTransitionData = Field(default_factory=StateTransitionData)


_StateNodes = StateNode | StateMarkerNode | StateCodeBlockNode


class StateMachineDiagram(_Diagram):
    type: Literal["StateMachineDiagram"]
    nodes: list[Annotated[_StateNodes | NoteNode, Field(discriminator="type")]]
    edges: list[Annotated[StateTransitionEdge | CommentLinkEdge, Field(discriminator="type")]]


# ---------------------------------------------------------------------------
# AgentDiagram
# ---------------------------------------------------------------------------

ReplyType = Literal[
    "text", "llm", "llm_chat", "rag", "db_reply", "code", "web_crawl_llm", "ws_markdown", "ws_html",
    "ws_speech", "ws_options", "ws_location", "ws_file", "ws_image", "ws_dataframe", "ws_plotly", "gui_reply",
]


class AgentActionRow(_Open):
    """One action of a state body, executed in list order. Only the fields of its action type apply."""

    id: str
    name: str
    replyType: ReplyType | None = None
    actionType: str | None = Field(default=None, description="Metamodel class, e.g. 'LLMReplyAction'; the reader "
                                                      "prefers it over replyType.")
    code: str | None = None
    llm_name: str | None = None
    system_message: str | None = None
    ragDatabaseName: str | None = None
    prompt: str | None = None
    dbSelectionType: str | None = None
    dbCustomName: str | None = None
    dbQueryMode: str | None = None
    dbOperation: str | None = None
    dbSqlQuery: str | None = None
    inputPromptMode: Literal["last_user_message", "custom"] | None = None
    customInputPrompt: str | None = None
    customInputPromptUseSessionVars: bool | None = None
    systemPromptUseSessionVars: bool | None = None
    promptUseSessionVars: bool | None = None
    useSessionVars: bool | None = None
    storeInSession: str | None = None
    sendReply: bool | None = None
    initial_url: str | None = None
    max_depth: int | None = None
    max_pages: int | None = None
    crawl_format: str | None = None
    base_url_prefix: str | None = None
    run_crawl: bool | None = None
    no_crawl_error_message: str | None = None
    system_message_prefix: str | None = None
    systemMessagePrefixUseSessionVars: bool | None = None
    ws_message: str | None = None
    ws_audio_speed: float | None = None
    ws_options: str | None = None
    ws_options_label: str | None = Field(default=None, description="ws_options: the text shown above the "
                                         "buttons (BAF's ws_options label); blank means BAF's default.")
    ws_latitude: float | None = None
    ws_longitude: float | None = None
    guiId: str | None = None


class AgentStateData(_NamedData):
    initial: bool | None = Field(default=None, description="Exactly one state carries true.")
    stateType: Literal["standard", "reasoning"] | None = None
    bodies: list[AgentActionRow] = Field(default_factory=list)
    fallbackBodies: list[AgentActionRow] = Field(default_factory=list)
    fallbackBodyEnabled: bool | None = Field(default=None, description="Absent means true.")
    llm_name: str | None = None
    max_steps: int | None = None
    enable_task_planning: bool | None = None
    stream_steps: bool | None = None
    system_prompt: str | None = None
    fallback_message: str | None = None


class AgentStateNode(_Node):
    """``AgentReasoningState`` is legacy input, read as ``AgentState`` with ``stateType: 'reasoning'``."""

    type: Literal["AgentState", "AgentReasoningState"]
    data: AgentStateData


AgentComponentType = Literal[
    "AgentLLM", "AgentIntent", "AgentIntentBody", "AgentRagElement", "AgentTool", "AgentSkill",
    "AgentWorkspace", "AgentGUI",
]


class LegacyAgentComponentNode(_Node):
    """Legacy input only: a component drawn as a node before the Components page. The editor and the
    backend move it into ``components``; the backend never writes one."""

    type: Literal["AgentIntent", "AgentRagElement", "AgentLLM", "AgentTool", "AgentSkill", "AgentWorkspace",
                  "AgentGUI"]
    data: _NamedData


class AgentComponent(_Open):
    """An off-canvas agent component (no geometry), keyed by its id in ``components``. Canvas elements
    refer to it by name (``intentName``, ``llm_name``, ``ragDatabaseName``) or by ``gui_id``."""

    id: str
    type: AgentComponentType
    name: str
    owner: str | None = Field(default=None, description="AgentIntentBody: its intent's id.")
    # AgentLLM
    provider: str | None = None
    parameters: dict[str, Any] | None = None
    num_previous_messages: int | None = None
    global_context: str | None = None
    # AgentIntent
    intent_description: str | None = None
    bodies: list[str] | None = Field(default=None, description="AgentIntent: ordered AgentIntentBody ids.")
    # AgentRagElement
    llm_name: str | None = None
    llm_prompt: str | None = None
    k: int | None = None
    embedding_provider: str | None = None
    embedding_base_url: str | None = None
    embedding_model: str | None = None
    use_hybrid_rag: bool | None = None
    bm25_weight: float | None = None
    # AgentTool, AgentSkill, AgentWorkspace
    description: str | None = None
    code: str | None = None
    content: str | None = None
    path: str | None = None
    writable: bool | None = None
    max_read_bytes: int | None = None
    # AgentGUI
    gui_id: str | None = None
    persist: bool | None = None
    width: str | None = None
    is_form: bool | None = None
    guiModel: dict[str, Any] | None = None


class VariableCondition(_Open):
    variable: str
    operator: str
    targetValue: str


class PredefinedTransition(_Open):
    predefinedType: str = Field(description="'when_intent_matched', 'when_no_intent_matched', 'auto', "
                                            "'when_variable_operation_matched', 'when_file_received' or "
                                            "'when_form_submitted'.")
    intentName: str | None = None
    fileType: str | None = None
    formGuiId: str | None = None
    conditionValue: str | VariableCondition | None = None


class CustomTransition(_Open):
    event: str = Field(description="'None', 'DummyEvent', 'WildcardEvent', 'ReceiveMessageEvent', "
                                   "'ReceiveTextEvent', 'ReceiveJSONEvent', 'ReceiveFileEvent' or 'GUIEvent'.")
    condition: list[str] = Field(default_factory=list)
    guiEventGuiId: str | None = None


class AgentTransitionData(EdgeData):
    """Canonical shape: ``predefined`` is set when ``transitionType`` is 'predefined', ``custom`` when it is
    'custom'. The backend still reads the legacy flat shapes listed in uml-v4-shape.md."""

    transitionType: Literal["predefined", "custom"] | None = None
    predefined: PredefinedTransition | None = None
    custom: CustomTransition | None = None
    params: dict[str, str] | None = None


class AgentTransitionEdge(_Edge):
    type: Literal["AgentStateTransition"]
    data: AgentTransitionData = Field(default_factory=AgentTransitionData)


class LegacyAgentInitEdge(_Edge):
    """Legacy input only: the initial state is now the state's ``data.initial`` flag."""

    type: Literal["AgentStateTransitionInit"]
    data: StateTransitionData = Field(default_factory=StateTransitionData)


class AgentDiagram(_Diagram):
    type: Literal["AgentDiagram"]
    components: dict[str, AgentComponent] | None = None
    config: dict[str, Any] | None = Field(
        default=None, description="Agent settings as buml_to_json returns them; the editor keeps them on the project "
                          "diagram envelope.")
    nodes: list[Annotated[AgentStateNode | LegacyAgentComponentNode | _StateNodes | NoteNode,
                          Field(discriminator="type")]]
    edges: list[Annotated[AgentTransitionEdge | LegacyAgentInitEdge | CommentLinkEdge, Field(discriminator="type")]]


# ---------------------------------------------------------------------------
# NNDiagram
# ---------------------------------------------------------------------------

class NNLayerData(_NamedData):
    attributes: dict[str, Any] = Field(
        default_factory=dict, description="Per-kind attributes keyed by snake_case name; numbers are strings, "
                                          "booleans are booleans (see the editor's nnAttributeWidgetConfig.ts).")


class NNLayerNode(_Node):
    type: Literal[
        "Conv1DLayer", "Conv2DLayer", "Conv3DLayer", "PoolingLayer", "RNNLayer", "LSTMLayer", "GRULayer",
        "LinearLayer", "FlattenLayer", "EmbeddingLayer", "DropoutLayer", "LayerNormalizationLayer",
        "BatchNormalizationLayer", "TensorOp", "Configuration", "TrainingDataset", "TestDataset",
    ]
    data: NNLayerData


class NNContainerData(_NamedData):
    input_var: str | None = None
    return_vars: list[str] | str | None = Field(default=None, description="A list; a comma-separated string is also read.")


class NNContainerNode(_Node):
    type: Literal["NNContainer"]
    data: NNContainerData


class NNReferenceData(_NamedData):
    referenceTarget: str | None = None


class NNReferenceNode(_Node):
    type: Literal["NNReference"]
    data: NNReferenceData


class NNEdge(_Edge):
    type: Literal["NNNext", "NNComposition", "NNAssociation"]
    data: EdgeData = Field(default_factory=EdgeData)


class NNDiagram(_Diagram):
    type: Literal["NNDiagram"]
    nodes: list[Annotated[NNLayerNode | NNContainerNode | NNReferenceNode | NoteNode, Field(discriminator="type")]]
    edges: list[Annotated[NNEdge | CommentLinkEdge, Field(discriminator="type")]]


# ---------------------------------------------------------------------------
# BPMNDiagram
# ---------------------------------------------------------------------------

class _AgenticData(_NamedData):
    isAgentic: bool | None = None
    trustScore: int | None = Field(default=None, description="0..100, clamped on read.")


class BPMNTaskData(_AgenticData):
    taskType: str | None = Field(default=None, description="'default', 'user', 'service', 'send', 'receive', 'manual', "
                                                   "'business-rule' or 'script'.")
    marker: str | None = None
    reflectionMode: str | None = Field(default=None, description="'none', 'self', 'cross' or 'human'.")
    agentDiagramRef: str | None = None
    reflectionReviewerLaneId: str | None = None


class BPMNTaskNode(_Node):
    type: Literal["bpmnTask"]
    data: BPMNTaskData


class BPMNActivityData(_NamedData):
    marker: str | None = None
    isExpanded: bool | None = None


class BPMNActivityNode(_Node):
    type: Literal["bpmnSubprocess", "bpmnTransaction", "bpmnCallActivity"]
    data: BPMNActivityData


class BPMNEventData(_NamedData):
    eventType: str | None = None


class BPMNEventNode(_Node):
    type: Literal["bpmnStartEvent", "bpmnIntermediateEvent", "bpmnEndEvent"]
    data: BPMNEventData


class BPMNGatewayData(_AgenticData):
    gatewayType: str | None = Field(default=None, description="'exclusive', 'parallel', 'inclusive', 'event-based' or "
                                                      "'complex'.")
    gatewayRole: str | None = Field(default=None, description="'diverging' or 'merging'.")
    governanceDsl: str | None = None


class BPMNGatewayNode(_Node):
    type: Literal["bpmnGateway"]
    data: BPMNGatewayData


class BPMNSwimlaneData(_AgenticData):
    role: str | None = Field(default=None, description="'solution', 'supervision', 'collaboration' or 'consensus'.")
    agentDiagramRef: str | None = None
    multiplicity: int | None = None


class BPMNSwimlaneNode(_Node):
    type: Literal["bpmnSwimlane"]
    data: BPMNSwimlaneData


class BPMNPlainNode(_Node):
    type: Literal["bpmnDataObject", "bpmnDataStore", "bpmnAnnotation", "bpmnGroup", "bpmnPool"]
    data: _NamedData


class BPMNFlowData(EdgeData):
    isDefault: bool | None = Field(default=None, description="BPMNSequenceFlow only.")


class BPMNFlowEdge(_Edge):
    type: Literal["BPMNSequenceFlow", "BPMNMessageFlow", "BPMNAssociationFlow", "BPMNDataAssociationFlow"]
    data: BPMNFlowData = Field(default_factory=BPMNFlowData)


class BPMNDiagram(_Diagram):
    """The model type is 'BPMNDiagram'; 'BPMN' is read as well. The project bucket key is 'BPMN'."""

    type: Literal["BPMNDiagram", "BPMN"]
    nodes: list[Annotated[BPMNTaskNode | BPMNActivityNode | BPMNEventNode | BPMNGatewayNode | BPMNSwimlaneNode
                          | BPMNPlainNode | NoteNode, Field(discriminator="type")]]
    edges: list[Annotated[BPMNFlowEdge | CommentLinkEdge, Field(discriminator="type")]]


# ---------------------------------------------------------------------------
# ComponentDiagram and DeploymentDiagram
# ---------------------------------------------------------------------------

class ComponentData(_NamedData):
    stereotype: str | None = Field(default=None, description="Free stereotype text; the backend tokenises it.")
    isComponentHeaderShown: bool | None = None
    realizes: list[str] | None = Field(default=None, description="Class node ids of a ClassDiagram.")
    processModelRefs: list[str] | None = Field(default=None, description="BPMN project-diagram ids.")
    agentModelRef: str | None = Field(default=None, description="AgentDiagram project-diagram id.")
    manifests: list[str] | None = Field(default=None, description="deploymentComponent: component node ids.")


class ComponentNode(_Node):
    type: Literal["component"]
    data: ComponentData


class SubsystemData(_NamedData):
    stereotype: str | None = None
    isComponentSubsystemHeaderShown: bool | None = None


class SubsystemNode(_Node):
    type: Literal["componentSubsystem"]
    data: SubsystemData


class InterfaceNode(_Node):
    type: Literal["componentInterface", "deploymentInterface"]
    data: _NamedData


class StereotypedEdgeData(EdgeData):
    stereotype: str | None = Field(default=None, description="e.g. 'supervises' or '«use»'.")


def _never_null(schema: dict[str, Any]) -> None:
    """``json_schema_extra`` of an optional field that may be omitted but not set to null."""
    branches = [branch for branch in schema.pop("anyOf", []) if branch.get("type") != "null"]
    if len(branches) == 1:
        schema.update(branches[0])
    elif branches:
        schema["anyOf"] = branches
    schema.pop("default", None)


class InterfaceBinding(_Open):
    """The interfaces a KNOWS / USES dependency connects: node ids of two ``componentInterface`` nodes."""

    required: str = Field(description="Interface the dependency's source requires.")
    provided: str = Field(description="Interface the dependency's target provides.")


class ComponentEdgeData(StereotypedEdgeData):
    """``stereotype`` holds a ComponentDependency's agentic kind: ``knows``, ``uses``, ``supervises``,
    ``submits`` or ``collaborates`` (the retired ``has`` / ``revises`` and a ``{permission: ...}`` suffix
    are still read)."""

    interfaceBinding: InterfaceBinding | None = Field(
        default=None, json_schema_extra=_never_null,
        description="ComponentDependency with kind knows or uses only; omit for the single-interface shorthand. "
                    "Never null: the backend refuses a null.")
    collaborationDirection: Literal["directed", "reciprocal"] | None = Field(
        default=None, json_schema_extra=_never_null,
        description="ComponentDependency with kind collaborates only; omitted means a legacy reciprocal "
                    "collaboration. Never null: the backend refuses a null.")


class ComponentEdge(_Edge):
    type: Literal["ComponentDependency", "ComponentProvidedInterface", "ComponentRequiredInterface",
                  "ComponentRequiredQuarterInterface", "ComponentRequiredThreeQuarterInterface"]
    data: ComponentEdgeData = Field(default_factory=ComponentEdgeData)


class ComponentDiagram(_Diagram):
    type: Literal["ComponentDiagram"]
    nodes: list[Annotated[ComponentNode | SubsystemNode | InterfaceNode | NoteNode, Field(discriminator="type")]]
    edges: list[Annotated[ComponentEdge | CommentLinkEdge, Field(discriminator="type")]]


class DeploymentNodeData(_NamedData):
    stereotype: str | None = Field(default=None, description="Kind and locality tokens, e.g. 'node', 'docker host'.")
    isComponentHeaderShown: bool | None = None


class DeploymentNodeNode(_Node):
    type: Literal["deploymentNode"]
    data: DeploymentNodeData


class DeploymentArtifactNode(_Node):
    """An artifact's name may end with its replica count, e.g. 'Coder [3]'."""

    type: Literal["deploymentArtifact", "deploymentComponent"]
    data: ComponentData


class DeploymentEdge(_Edge):
    type: Literal["DeploymentAssociation", "DeploymentDependency", "DeploymentProvidedInterface",
                  "DeploymentRequiredInterface", "DeploymentRequiredQuarterInterface",
                  "DeploymentRequiredThreeQuarterInterface"]
    data: StereotypedEdgeData = Field(default_factory=StereotypedEdgeData)


class DeploymentDiagram(_Diagram):
    type: Literal["DeploymentDiagram"]
    nodes: list[Annotated[DeploymentNodeNode | DeploymentArtifactNode | InterfaceNode | NoteNode,
                          Field(discriminator="type")]]
    edges: list[Annotated[DeploymentEdge | CommentLinkEdge, Field(discriminator="type")]]


# ---------------------------------------------------------------------------
# The model, by diagram type
# ---------------------------------------------------------------------------

UMLDiagramModel = Annotated[
    ClassDiagram | ObjectDiagram | StateMachineDiagram | AgentDiagram | UserDiagram | NNDiagram | BPMNDiagram
    | ComponentDiagram | DeploymentDiagram,
    Field(discriminator="type"),
]


class DiagramModelV4(RootModel[UMLDiagramModel]):
    """One v4 UML diagram model, as ``ProjectDiagram.model`` / ``DiagramInput.model`` holds it."""


def _without_discriminators(node: Any) -> Any:
    """Drop Pydantic's OpenAPI ``discriminator`` keyword: it is not JSON Schema, and validators such as
    ajv reject its ``mapping``. The ``oneOf`` branches still differ by their ``type`` constant."""
    if isinstance(node, dict):
        return {key: _without_discriminators(value) for key, value in node.items() if key != "discriminator"}
    if isinstance(node, list):
        return [_without_discriminators(item) for item in node]
    return node


def diagram_json_schema() -> dict[str, Any]:
    """The JSON Schema of :class:`DiagramModelV4`, with the schema version on top."""
    schema = _without_discriminators(DiagramModelV4.model_json_schema())
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["title"] = "BESSER UML diagram model (v4)"
    schema["diagramSchemaVersion"] = DIAGRAM_SCHEMA_VERSION
    return schema
