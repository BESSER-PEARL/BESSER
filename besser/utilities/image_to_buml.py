import base64
import warnings
from pathlib import Path

from besser.BUML.metamodel.structural import DomainModel
from besser.llm import DEFAULT_OPENAI_MODEL, LLMUpstreamError, post_openai_chat
from besser.BUML.notations.structuralPlantUML import read_plantuml_leniently

UNLIMITED_MULTIPLICITY = 9999

# The longest answer to accept: a diagram of about a hundred classes.
_MAX_ANSWER_TOKENS = 8000

# File suffix -> the media type the picture is sent as; any other is sent as JPEG.
_MEDIA_TYPES = {".png": "image/png", ".webp": "image/webp"}


def _describe_domain_model(dm: DomainModel) -> str:
    """Compact textual summary of a DomainModel for use in LLM prompts."""
    def _mult(m):
        if m is None:
            return ""
        hi = "*" if m.max == UNLIMITED_MULTIPLICITY else m.max
        return f"{m.min}..{hi}"

    classes = []
    for cls in sorted(dm.get_classes(), key=lambda c: c.name):
        attrs = ", ".join(
            f"{a.name}: {getattr(a.type, 'name', str(a.type))}"
            for a in sorted(cls.attributes, key=lambda p: p.name)
        )
        methods = ", ".join(f"{m.name}()" for m in sorted(cls.methods, key=lambda m: m.name))
        parts = [cls.name]
        if attrs:
            parts.append(f"attrs: {attrs}")
        if methods:
            parts.append(f"methods: {methods}")
        classes.append(" | ".join(parts))

    associations = []
    for assoc in sorted(dm.associations, key=lambda a: a.name or ""):
        ends = list(assoc.ends)
        if len(ends) == 2:
            a, b = ends
            associations.append(
                f"{a.type.name} {_mult(a.multiplicity)} <-> {_mult(b.multiplicity)} {b.type.name}"
                + (f" ({assoc.name})" if assoc.name else "")
            )

    generalizations = [
        f"{g.specific.name} --|> {g.general.name}" for g in dm.generalizations
    ]

    sections = []
    if classes:
        sections.append("Classes:\n  - " + "\n  - ".join(classes))
    if associations:
        sections.append("Associations:\n  - " + "\n  - ".join(associations))
    if generalizations:
        sections.append("Inheritance:\n  - " + "\n  - ".join(generalizations))
    return "\n".join(sections) if sections else "(empty model)"


def request_plantuml(image_path: str, openai_token: str, existing_model: DomainModel = None,
                     openai_model: str = DEFAULT_OPENAI_MODEL) -> str:
    """Asks an OpenAI model for the PlantUML class diagram drawn in an image.

    Args:
        image_path (str): the path of the image to transform.
        openai_token (str): the OpenAI token.
        existing_model (DomainModel, optional): a model to extend (see ``image_to_plantuml``).
        openai_model (str, optional): the OpenAI model. Defaults to "gpt-4o".

    Returns:
        str: the answer's text from ``@startuml`` to ``@enduml``.

    Raises:
        LLMUpstreamError: the request failed; the message holds neither the token nor the response.
        ValueError: the answer is empty or holds no complete PlantUML diagram.
    """
    media_type = _MEDIA_TYPES.get(Path(image_path).suffix.lower(), "image/jpeg")
    with open(image_path, "rb") as image_file:
        base64_image = base64.b64encode(image_file.read()).decode('utf-8')
    if existing_model is not None and existing_model.get_classes():
        text = (
            "I already have a UML class diagram and I want to extend it using the "
            "attached hand-drawn diagram. Produce ONE merged PlantUML class diagram "
            "that contains both sides.\n\n"
            "Merge rules:\n"
            "- For classes with the same name on both sides, keep the existing one. "
            "Only add attributes/methods/relationships that the image introduces and "
            "that are not already present.\n"
            "- Keep ALL existing classes, attributes, methods, and associations, even "
            "if they are not in the image.\n"
            "- Add every new class and relationship shown in the image.\n"
            "- Preserve original names exactly.\n"
            "- If an association end has two labels, omit one — PlantUML does not "
            "support naming both ends.\n\n"
            "Existing diagram:\n"
            f"{_describe_domain_model(existing_model)}"
        )
    else:
        text = (
            "Can you turn this drawn uml class diagram into the corresponding "
            "PlantUML class diagram? The diagram I sent might have some weird "
            "relations or classes, I want you to keep them as they are. If the "
            "ends of an association have two labels, omit one of the labels, as "
            "PlantUML does not support naming the ends."
        )
    payload = {
        "model": openai_model,
        "messages": [
        {
            "role": "user",
            "content": [
            {
                "type": "text",
                "text": text
            },
            {
                "type": "image_url",
                "image_url": {
                "url": f"data:{media_type};base64,{base64_image}"
                }
            }
            ]
        }
        ],
        "max_tokens": _MAX_ANSWER_TOKENS
    }

    message = post_openai_chat(openai_token, payload)
    if not message:
        raise ValueError("OpenAI returned an empty completion.")
    start = message.find("@startuml")
    if start == -1:
        raise ValueError("The model's answer holds no PlantUML diagram.")
    end = message.find("@enduml", start)
    if end == -1:
        raise ValueError("The model's answer was cut off before the end of the diagram "
                         f"(at most {_MAX_ANSWER_TOKENS} tokens).")
    return message[start:end + len("@enduml")]


def image_to_plantuml(image_path: str, openai_token: str, existing_model: DomainModel = None,
                      openai_model: str = DEFAULT_OPENAI_MODEL):
    """Transforms an image into a PlantUML model.

    Args:
        image_path (str): the path of the image to transform.
        openai_token (str): the OpenAI token.
        existing_model (DomainModel, optional): an existing B-UML model to extend.
            When provided, the LLM is instructed to produce a single merged PlantUML
            diagram that preserves the existing classes/associations and adds what
            the image introduces. Classes matched by name are kept; only new
            attributes/methods/relationships are appended.
        openai_model (str, optional): the OpenAI model. Defaults to "gpt-4o".

    Returns:
        plant_uml_chunk (str): the PlantUML code, or None (the reason is printed) when there is none.
    """
    try:
        return request_plantuml(image_path, openai_token, existing_model, openai_model)
    except (LLMUpstreamError, ValueError) as exc:
        # Keeps this function's contract: report and return None.
        print("An error took place during the request to transform your given image:")
        print(exc)
        return None


def image_to_buml(image_path: str, openai_token: str, existing_model: DomainModel = None,
                  openai_model: str = DEFAULT_OPENAI_MODEL, messages: list[str] = None):
    """Transforms an image into a B-UML model.

    A line of the model's answer that cannot be read is left out: the rest of the diagram is kept. With an
    ``existing_model`` it is an error instead: the line may hold a part of that model.

    Args:
        image_path (str): the path of the image to transform.
        openai_token (str): the OpenAI token.
        existing_model (DomainModel, optional): an existing B-UML model to extend
            with the classes and relationships shown in the image. Same-name classes
            are merged; new ones are added. When omitted, behaves like before and
            returns a fresh model from the image alone.
        openai_model (str, optional): the OpenAI model. Defaults to "gpt-4o".
        messages (list[str], optional): receives a message for each thing of the answer that is not in
            the model or was read as something else. Without it, each is a ``UserWarning``.

    Returns:
        domain (DomainModel): the B-UML model object.

    Raises:
        LLMUpstreamError: the request to OpenAI failed.
        ValueError: the answer holds no complete PlantUML diagram, no class or enumeration of it can be read, or
            a line of a diagram merged into ``existing_model`` cannot be read.
    """
    plant_uml_chunk = request_plantuml(image_path, openai_token, existing_model, openai_model)
    model, found = read_plantuml_leniently(plant_uml_chunk)
    if existing_model is not None and (lost := next((m for m in found if m.startswith("left out, ")), None)):
        raise ValueError(f"the picture was not merged, so that nothing of your diagram is lost: {lost}")
    if messages is None:
        for message in found:
            warnings.warn(message, UserWarning, stacklevel=2)
    else:
        messages.extend(found)
    return model
