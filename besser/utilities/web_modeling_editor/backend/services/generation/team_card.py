"""Generate team-only card documents from the web editor's Team Card model."""

from copy import deepcopy
from datetime import date
from typing import Any


AGGREGATIONS = {"observedValues", "range", "countDistribution", "percentageDistribution", "average"}


def _string(value: Any, path: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{path} must be a string")
    return value


def _dates(item: dict, path: str) -> None:
    dates = []
    for key in ("startDate", "endDate"):
        value = _string(item.get(key, ""), f"{path}.{key}")
        if value:
            try:
                dates.append(date.fromisoformat(value))
            except ValueError as exc:
                raise ValueError(f"{path}.{key} must be an ISO date") from exc
        else:
            dates.append(None)
    if all(dates) and dates[0] > dates[1]:
        raise ValueError(f"{path}.endDate must not precede startDate")


def _details(value: Any, path: str) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be an object")
    for key, entry in value.items():
        _string(key, f"{path} key")
        _string(entry, f"{path}.{key}")


def generate_team_card(name: str, description: str, card: Any) -> dict:
    """Return a portable, team-only document without guessing aggregate semantics."""
    _string(name, "name")
    _string(description, "description")
    if not isinstance(card, dict) or not isinstance(card.get("groups"), list):
        raise ValueError("teamCard.groups must be a list")
    groups = deepcopy(card["groups"])
    for i, group in enumerate(groups):
        path = f"teamCard.groups[{i}]"
        if not isinstance(group, dict):
            raise ValueError(f"{path} must be an object")
        for key in ("id", "name", "description", "kind", "size"):
            _string(group.get(key, ""), f"{path}.{key}")
        size = group.get("size", "")
        if size and (not size.isascii() or not size.isdigit()):
            raise ValueError(f"{path}.size must be a nonnegative integer")
        _dates(group, path)
        _details(group.get("details", {}), f"{path}.details")
        organization_ids = group.get("organizationIds", [])
        if not isinstance(organization_ids, list) or not all(isinstance(item, str) for item in organization_ids):
            raise ValueError(f"{path}.organizationIds must be a list of strings")
        for key in ("characteristics", "participants"):
            if not isinstance(group.get(key), list):
                raise ValueError(f"{path}.{key} must be a list")
            for j, entry in enumerate(group[key]):
                ep = f"{path}.{key}[{j}]"
                if not isinstance(entry, dict):
                    raise ValueError(f"{ep} must be an object")
                fields = ("id", "dimension", "aggregation", "values", "populationNote") if key == "characteristics" else ("id", "label", "roles")
                for field in fields:
                    _string(entry.get(field, ""), f"{ep}.{field}")
                if key == "characteristics" and entry.get("aggregation") not in AGGREGATIONS:
                    raise ValueError(f"{ep}.aggregation is invalid")
                if key == "participants":
                    _dates(entry, ep)
                    _details(entry.get("details", {}), f"{ep}.details")
    participants = deepcopy(card.get("participants", []))
    if not isinstance(participants, list):
        raise ValueError("teamCard.participants must be a list")
    for i, entry in enumerate(participants):
        path = f"teamCard.participants[{i}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{path} must be an object")
        for field in ("id", "label", "roles"):
            _string(entry.get(field, ""), f"{path}.{field}")
        _dates(entry, path)
        _details(entry.get("details", {}), f"{path}.details")
    return {"format": "besser-team-card", "version": 1, "name": name, "description": description, "groups": groups, "participants": participants}


def _text(value: Any) -> str:
    """Escape user content for a Markdown text node."""
    import re
    return re.sub(r"([\\`*_{}\[\]<>#!|])", r"\\\1", str(value)).replace("\r", " ").replace("\n", " ")


def _summary_values(group: dict) -> dict:
    """Collect only explicitly reported values for the demo-style summary."""
    summary = {"age": [], "ethnicity": [], "gender": [], "tenure": [], "location": []}
    ranges = {}
    for characteristic in group.get("characteristics", []):
        dimension = characteristic.get("dimension", "")
        value = characteristic.get("values", "")
        if not value:
            continue
        if dimension in ("Age_Range.minimum", "Age_Range.maximum"):
            node_id = characteristic.get("id", "").rsplit(":", 1)[0]
            ranges.setdefault(node_id, {})[dimension.rsplit(".", 1)[1]] = value
        elif dimension in ("Ethnicity.value", "ethnicity", "ethnicities"):
            summary["ethnicity"].append(value)
        elif dimension in ("gender", "Personal_Information.gender", "genders"):
            summary["gender"].append(value)
        elif dimension in ("Tenure.years", "tenure", "averageTenure"):
            summary["tenure"].append(value)
        elif dimension in ("Location.value", "location", "locations"):
            summary["location"].append(value)
    for bounds in ranges.values():
        minimum, maximum = bounds.get("minimum", ""), bounds.get("maximum", "")
        if minimum and maximum:
            summary["age"].append(f"{minimum}\u2013{maximum}")
        elif minimum:
            summary["age"].append(f"minimum {minimum}")
        elif maximum:
            summary["age"].append(f"maximum {maximum}")
    details = group.get("details", {})
    for key, name in (("ethnicities", "ethnicity"), ("genders", "gender"), ("locations", "location"), ("averageTenure", "tenure")):
        if details.get(key):
            summary[name].append(details[key])
    if details.get("startingAgeRange") or details.get("endingAgeRange"):
        minimum, maximum = details.get("startingAgeRange", ""), details.get("endingAgeRange", "")
        summary["age"].append(f"{minimum}\u2013{maximum}" if minimum and maximum else f"minimum {minimum}" if minimum else f"maximum {maximum}")
    return summary


def _summary_table(groups: list) -> list:
    headings = ["Name", "Type", "Age range", "Ethnicities", "Genders", "Team size", "Tenure (years)", "Start date", "Location"]
    lines = ["## Teams summary", "", "| " + " | ".join(headings) + " |", "| " + " | ".join(["---"] * len(headings)) + " |"]
    for group in groups:
        values = _summary_values(group)
        row = [group.get("name", ""), group.get("kind", ""), ', '.join(values['age']), ', '.join(values['ethnicity']), ', '.join(values['gender']), group.get("size", ""), ', '.join(values['tenure']), group.get("startDate", ""), ', '.join(values['location'])]
        lines.append("| " + " | ".join(_text(value) if value else "-" for value in row) + " |")
    return lines + [""]


def team_card_markdown(document: dict) -> str:
    lines = [f"# Team Card: {_text(document['name'])}", ""]
    if document["description"]:
        lines += [_text(document["description"]), ""]
    if document["groups"]:
        lines += _summary_table(document["groups"])
    lines += ["## Teams and stakeholder groups", ""]
    if not document["groups"]:
        lines += ["No groups recorded.", ""]
    for group in document["groups"]:
        lines += [f"### {_text(group.get('name') or 'Unnamed group')}", ""]
        for label, key in (("Type", "kind"), ("Description", "description"), ("Size", "size"), ("Start date", "startDate"), ("End date", "endDate")):
            if group.get(key) != "" and group.get(key) is not None:
                lines.append(f"- **{label}:** {_text(group[key])}")
        if group.get("organizationIds"):
            org_names = {item.get("id"): item.get("name") or item.get("id") for item in document["groups"] if item.get("kind") == "organization"}
            lines.append("- **Organizations:** " + ", ".join(_text(org_names.get(value, value)) for value in group["organizationIds"]))
        for key, value in group.get("details", {}).items():
            if value:
                lines.append(f"- **{_text(key)}:** {_text(value)}")
        lines.append("")
        if group["characteristics"]:
            lines += ["#### Group characteristics", ""]
            for c in group["characteristics"]:
                lines.append(f"- **{_text(c.get('dimension', ''))}** ({_text(c.get('aggregation', ''))}): {_text(c.get('values', ''))}")
                if c.get("populationNote"):
                    lines.append(f"  - Population: {_text(c['populationNote'])}")
            lines.append("")
        if group["participants"]:
            lines += ["#### Participants", ""]
            for p in group["participants"]:
                lines.append(f"- **{_text(p.get('label') or 'Unnamed participant')}**")
                for label, key in (("Project roles", "roles"), ("Start date", "startDate"), ("End date", "endDate")):
                    if p.get(key):
                        lines.append(f"  - {label}: {_text(p[key])}")
                for key, value in p.get("details", {}).items():
                    if value:
                        lines.append(f"  - {_text(key)}: {_text(value)}")
            lines.append("")
    if document.get("participants"):
        lines += ["## Other participants", ""]
        for participant in document["participants"]:
            lines.append(f"- **{_text(participant.get('label') or 'Unnamed participant')}**")
            for label, key in (("Project roles", "roles"), ("Start date", "startDate"), ("End date", "endDate")):
                if participant.get(key):
                    lines.append(f"  - {label}: {_text(participant[key])}")
            for key, value in participant.get("details", {}).items():
                if value:
                    lines.append(f"  - {_text(key)}: {_text(value)}")
        lines.append("")
    return "\n".join(lines)
