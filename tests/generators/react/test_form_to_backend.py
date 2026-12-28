"""What a person types into a generated form reaches the generated backend as typed, or is refused for its field.

One form end to end: drawn with a single input, completed by the generator, read by the app's own
``formPayload`` and posted to the backend generated for the same classes.
"""
import json

CLASSES = {"Event": [("title", "str"), ("seats", "int"), ("price", "float"), ("open", "bool")]}
FORM = {"type": "gui-form", "tagName": "form",
        "attributes": {"id": "event-form", "data-gui-type": "Form", "data-source": "cls-Event"},
        "components": [{"tagName": "input", "type": "input", "attributes": {"name": "title", "id": "in-title"}},
                       {"tagName": "button", "attributes": {"type": "submit"},
                        "components": [{"type": "textnode", "content": "Save"}]}]}


def test_a_form_saves_what_was_typed_or_names_the_field(build_app, run_ts, tmp_path, jsx):
    app = build_app(CLASSES, {"Events": [FORM]})
    block = jsx(app.page("Events"), "FormBlock")
    fields = json.JSONDecoder().raw_decode(block[block.index("fields={") + len("fields={"):])[0]
    assert [field["field"] for field in fields] == ["title", "seats", "price", "open"]  # three were added
    (tmp_path / "formData.ts").write_text(app.file("components", "runtime", "formData.ts"), encoding="utf-8")

    def sent(**typed):
        """The request body for what was typed into the control of each attribute; a box not named is not ticked."""
        entries = [[field["name"], typed[field["field"]]] for field in fields if field["field"] in typed]
        return run_ts('import { formPayload } from "./formData.ts";\nconst data = new FormData();\n'
                      f"{json.dumps(entries)}.forEach(([name, text]: string[]) => data.append(name, text));\n"
                      f"console.log(JSON.stringify(formPayload({json.dumps(fields)}, data)));")

    with app.backend() as client:
        def stored():
            return [(event["title"], event["seats"], event["price"], event["open"]) for event in client.get("/event/").json()]

        assert client.post("/event/", json=sent(title="Fair", seats="1e3", price="1.5", open="on")).status_code == 200
        assert client.post("/event/", json=sent(title="Talk", seats=" 12 ", price="2")).status_code == 200
        assert stored() == [("Fair", 1000, 1.5, True), ("Talk", 12, 2.0, False)]
        # A text that is no such number: nothing is saved, and the answer names the field
        for field, text in (("price", "1,5"), ("seats", "12 000"), ("seats", "2.5"), ("seats", "12abc")):
            answer = client.post("/event/", json=sent(**{"title": "Odd", "seats": "1", "price": "1", field: text}))
            assert answer.status_code == 422, (field, text, answer.json())
            assert [error["loc"][-1] for error in answer.json()["detail"]] == [field]
        assert client.post("/event/", json=sent(title="Left empty", price="1")).status_code == 422  # not saved as 0
        assert len(stored()) == 2
