"""A method button works on a class whose key is one of its own attributes.

It read the selected row's ``id``: with a product keyed by ``sku`` it answered "Selected row does not
have an ID" and sent nothing, and a parameter typed by such a class offered no record to choose.
"""
import os

from besser.generators.react import ReactGenerator
from besser.utilities.web_modeling_editor.backend.services.converters import (
    process_class_diagram,
    process_gui_diagram,
)
from tests.generators.react.conftest import GeneratedApp, class_diagram, function_source, gui_json, jsx_tag


def _build(tmp_path, key, method="attach", label="Attach", where="setting"):
    classes = class_diagram({"Product": [
        ("made_on", "date"), ("title", "str"), ("sku", "str", {"isId": key == "sku"}),
    ]})
    classes["nodes"][0]["data"]["methods"] = [{
        "id": "meth-attach", "name": method, "visibility": "public", "attributeType": "any",
        "code": f"def {method}(self, other: Product):\n    return 1\n", "implementationType": "code",
        "parameters": [{"id": "p-other", "name": "other", "parameterType": "Product"}],
    }]
    button = {
        "type": "action-button", "tagName": "button", "action-type": "run-method",
        "method-class": "cls-Product", "method": "meth-attach", "instance-source": "products",
        "attributes": {"id": "btn-attach"},
    }
    (button if where == "setting" else button["attributes"])["button-label"] = label
    table = {"type": "table", "attributes": {"id": "products", "data-source": "cls-Product"}}
    domain = process_class_diagram({"title": "Domain", "model": classes})
    gui_model = process_gui_diagram(gui_json({"Products": [table, button]}), classes, domain)
    ReactGenerator(model=domain, gui_model=gui_model, output_dir=str(tmp_path)).generate()
    return GeneratedApp(gui_model, os.path.join(str(tmp_path), "src"))


def _button(app):
    return " ".join(jsx_tag(app.page("Products"), "MethodButton").split())


def test_the_button_and_its_parameters_name_the_key(tmp_path):
    button = _button(_build(tmp_path, key="sku"))

    assert 'instanceKeyFields={["sku"]}' in button
    assert '"targetField": "sku", "targetType": "str"' in button
    # The record is shown by a readable attribute, not by the first one (a date).
    assert '"lookupField": "title"' in button


def test_a_class_without_a_key_of_its_own_is_addressed_by_id(tmp_path):
    button = _button(_build(tmp_path, key=None))

    assert "instanceKeyFields" not in button
    assert '"targetField": "id", "targetType": "int"' in button


def test_the_selected_row_is_addressed_by_its_key(tmp_path, run_ts):
    app = _build(tmp_path, key="sku")
    component = app.file("components", "MethodButton.tsx")
    setters = ("setLoading", "setError", "setResult", "setDeclined", "setResultMessage", "setShowResultModal",
               "setShowModal", "setShowSuccessToast", "setShowErrorToast", "notifyDataChanged")
    urls = run_ts("\n".join([
        app.file("components", "runtime", "recordPath.ts"),
        "const sent: string[] = []; const errors: string[] = []; let selectedRow: any = null;",
        "const axios = { post: async (url: string) => { sent.push(url); return { data: {} }; } };",
        *(f"const {setter} = (_?: any) => {{}};" for setter in setters if setter != "setError"),
        "const setError = (text: any) => { if (text) errors.push(text); };",
        'const confirmMessage = ""; const isInstanceMethod = true; const hasDialog = true;',
        'let onOpenRecord = false; let chosenPath = ""; const recordType = () => "";',
        'let tableOrOpenRecord: any = null; let chosenRecord: any = null; const instanceSourceTableId = "products"; const run = (record: any) => { chosenRecord = tableOrOpenRecord = selectedRow = record; return handleExecute(); };',
        'const entityLabel = "product"; let needsRecord = true;',
        "const isClassMethod = false; const paramValues = {}; const parameters: any[] = [{}];",
        'const entityType = "product"; const entityId = "A#1"; const methodName = "attach"; const label = "";',
        "const onSuccess: any = undefined; const onError: any = undefined; const formatMethodResult = () => '';",
        'const backendUrl = "http://api"; let endpointProp = "/product/{product_id}/methods/attach/";',
        'let instanceKeyFields: string[] | undefined = ["sku"];',
        "console.log = () => {}; console.error = () => {};",
        function_source(component, "  const handleExecute = async () => {"),
        'for (const row of [{ sku: "P1" }, { sku: "P#$&" }]) await run(row);',
        "instanceKeyFields = undefined;",
        "for (const row of [{ id: 0 }, { title: 'x' }]) await run(row);",
        # Without a table: the record the page shows, else the one chosen in the dialog, else nothing is sent.
        'selectedRow = undefined; onOpenRecord = true; chosenRecord = tableOrOpenRecord = { id: 7 }; await handleExecute();',
        'tableOrOpenRecord = null; await handleExecute(); onOpenRecord = false;',
        'chosenPath = "8"; chosenRecord = { id: 8 }; await handleExecute(); chosenPath = ""; chosenRecord = null; await handleExecute();',
        # A button configured by class and id, without an endpoint.
        'needsRecord = false; endpointProp = ""; await handleExecute();',
        "process.stdout.write(JSON.stringify({ sent, errors }));",
    ]), name="snippet.mts")

    assert urls == {
        "sent": ["http://api/product/P1/methods/attach/", "http://api/product/P%23%24%26/methods/attach/",
                 "http://api/product/0/methods/attach/", "http://api/product/7/methods/attach/",
                 "http://api/product/8/methods/attach/", "http://api/product/A%231/methods/attach/"],
        # The path placeholder {product_id} was sent as it is, and the backend answered with a technical message
        "errors": ["Selected row does not have an ID", "The record of this page is not loaded", "Select a product first"],
    }


def test_a_parameter_offers_the_records_by_their_key(tmp_path, run_ts):
    app = _build(tmp_path, key="sku")
    component = app.file("components", "MethodButton.tsx")
    lookup = app.file("components", "runtime", "lookup.ts")
    keys = run_ts("\n".join([
        lookup[lookup.index("export const coerceLookupTarget"):],
        function_source(component, "  const getLookupKey = "),
        function_source(component, "  const coerceLookupKey = "),
        'const bySku = { targetField: "sku", targetType: "str" }; const old = {};',
        'console.log(JSON.stringify([getLookupKey(bySku, { sku: "007" }), coerceLookupKey(bySku, "007"),'
        ' getLookupKey(old, { id: 7 }), coerceLookupKey(old, "7"), coerceLookupKey(old, "a7")]));',
    ]).replace(": LookupTarget", ": any").replace(": MethodParameter", ": any"))

    assert keys == ["007", "007", 7, 7, "a7"]
    assert "const key = getLookupKey(param, option);" in component
