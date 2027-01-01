"""A frontend holds the components, helpers, styles and packages that its pages, its shell or the user's code reach."""
import json
import logging
import os
import posixpath
import re

import pytest

from besser.generators.react import ReactGenerator, page_builder
from besser.generators.react.used_files import TEMPLATES, component_names, imported_files, library_templates
from besser.generators.regeneration import MergeNeedsPygit2Error, preview_regeneration, record_output
from besser.utilities import three_way_merge

CLASSES = {"Book": [("title", "str"), ("pages", "int")]}
TABLE = {"type": "table", "attributes": {"id": "books", "data-source": "cls-Book", "action-buttons": "true"}}
MAP = {"type": "map", "attributes": {"id": "shops", "map-title": "Shops"}}
MENU = {"tagName": "nav", "attributes": {"id": "menu"}, "components": [
    {"tagName": "a", "attributes": {"id": f"to-{name}", "href": f"/{name}"}, "components": [{"type": "textnode", "content": name}]}
    for name in ("books", "authors")]}
# What a package is there for when no file of the app imports it.
TOOLS = {"typescript", "vite", "@vitejs/plugin-react", "@types/node", "@types/react", "@types/react-dom", "tailwindcss",
         "@tailwindcss/vite"}


def chart(kind):
    return {"type": kind, "attributes": {"id": f"my-{kind}", "chart-title": "Pages", "series": [
        {"name": "Pages", "data-source": "cls-Book", "label-field": "attr-Book-title", "data-field": "attr-Book-pages"}]}}


def files(folder):
    found = {}
    for root, _, names in os.walk(folder):
        for name in names:
            path = os.path.join(root, name)
            rel = os.path.relpath(path, folder).replace(os.sep, "/")
            with open(path, "rb") as handle:
                found[rel] = handle.read().decode("utf-8", "replace")
    return found


def unreached(app):
    """The files under src/ and the packages that nothing reaches from src/index.tsx. A reader of its own: what the
    generator thinks of its imports is what is tested."""
    reached, waiting, packages = set(), ["src/index.tsx", "src/react-app-env.d.ts"], set()
    while waiting:
        rel = waiting.pop()
        if rel in reached:
            continue
        reached.add(rel)
        code = re.sub(r"/\*.*?\*/", "", app[rel], flags=re.S)
        for wanted in re.findall(
                r"""(?:^(?:import|export)\s(?:[^;"'=()]*\bfrom\s)?\s*|\bimport\(\s*)["']([^"']+)["']""", code, re.M):
            if not wanted.startswith("."):
                packages.add("/".join(wanted.split("/")[:2 if wanted.startswith("@") else 1]))
                continue
            path = posixpath.normpath(posixpath.join(posixpath.dirname(rel), wanted))
            found = [path + end for end in ("", ".ts", ".tsx", "/index.ts", "/index.tsx") if path + end in app]
            assert found, f"{rel} imports {wanted}, which is not there"
            waiting.append(found[0])
    manifest = json.loads(app["package.json"])
    declared = {*manifest["dependencies"], *manifest.get("devDependencies", {})}
    assert packages <= declared | {"csstype"}, "imported and not declared"  # that of @types/react
    left = {rel for rel in app if rel.startswith("src/") and rel not in reached}
    return left - {"src/fonts/OFL.txt"}, {
        name for name in declared - packages - TOOLS if name.removeprefix("@types/") not in packages}


@pytest.mark.parametrize("pages", [
    {"Books": [TABLE]},
    {"Books": []},
    {"Books": [TABLE, chart("bar-chart")], "Authors": [chart("pie-chart")]},
    {"Shops": [MAP]},
    {"Books": [MENU, TABLE], "Authors": [MENU]},
], ids=["a table", "an empty page", "two charts", "a map", "a menu"])
@pytest.mark.parametrize("accounts", [False, True], ids=["open", "accounts"])
def test_every_file_and_package_has_a_user(build_app, tmp_path, pages, accounts):
    app = build_app(CLASSES, pages)
    folder = str(tmp_path / "app")
    ReactGenerator(app.domain, app.gui_model, output_dir=folder, accounts=accounts).generate()
    assert unreached(files(folder)) == (set(), set())


def test_a_page_brings_the_charts_it_names_and_no_other(build_app, tmp_path):
    build_app(CLASSES, {"Books": [chart("bar-chart")]})
    charts = {name for name in files(tmp_path) if "ChartComponent" in name}
    assert charts == {"src/components/charts/BarChartComponent.tsx"}


def test_every_file_of_the_library_can_be_reached():
    """A template that no page, no other template and no name asked for with ``components`` brings is one nobody gets."""
    library = library_templates()
    reached = set(component_names().values())
    with open(page_builder.__file__, encoding="utf-8") as handle:
        reached |= imported_files("src/pages/Page.tsx", handle.read().replace('\\"', '"'), library)
    for root, _, names in os.walk(TEMPLATES):
        for name in names:
            path = os.path.join(root, name)
            rel = os.path.relpath(path, TEMPLATES).replace(os.sep, "/")
            with open(path, "rb") as handle:
                reached |= imported_files(rel.removesuffix(".j2"), handle.read().decode("utf-8", "replace"), library)
    assert set(library) - reached == set()


@pytest.mark.parametrize("text, brings", [
    ('import FormBlock from "./components/runtime/FormBlock";', "FormBlock"),
    ('import FormBlock from "@/components/runtime/FormBlock";', "FormBlock"),
    ('const Form = React.lazy(() => import("./components/runtime/FormBlock"));', "FormBlock"),
    ('import {\n  chartColors,\n} from "./components/charts/chartColors";', "charts/chartColors.ts"),
    ('const all = import.meta.glob("./components/charts/*.tsx");', "RadarChartComponent"),
    ('const one = (name: string) => import(`./components/charts/${name}.tsx`);', "RadarChartComponent"),
    ('const one = (path: string) => import(/* @vite-ignore */ path);', "MapBlock"),
])
def test_the_users_code_brings_what_it_imports(build_app, tmp_path, text, brings):
    app = build_app(CLASSES, {"Books": []})
    assert not any(brings in name for name in files(tmp_path))
    (tmp_path / "src" / "extensions.tsx").write_text(text, encoding="utf-8")
    ReactGenerator(app.domain, app.gui_model, output_dir=str(tmp_path)).generate()
    found = files(tmp_path)
    assert any(brings in name for name in found)
    assert found["src/extensions.tsx"] == text


@pytest.fixture
def full(build_app, tmp_path):
    """An app recorded with the whole library, as they all were once, and the generator of the lean one."""
    app = build_app(CLASSES, {"Books": [TABLE, chart("bar-chart")]})
    folder = tmp_path / "full"
    record_output(ReactGenerator(app.domain, app.gui_model, output_dir=str(folder), components=list(component_names())))

    def lean(drop_unused=False):
        generator = ReactGenerator(app.domain, app.gui_model, output_dir=str(folder))
        generator.drop_unused = drop_unused
        return generator

    return folder, lean


def test_an_app_keeps_its_files_and_its_owners_edits(full):
    folder, lean = full
    before = files(folder)
    pie = folder / "src/components/charts/PieChartComponent.tsx"
    pie.write_text(before["src/components/charts/PieChartComponent.tsx"] + "// mine\n", encoding="utf-8")
    for name in ("runtime/MapBlock", "charts/RadarChartComponent"):
        (folder / f"src/components/{name}.tsx").unlink()
    edited = files(folder)

    report = lean().regenerate()
    after = files(folder)
    assert not report.deleted and not report.conflicted
    assert after.keys() == edited.keys(), "a deleted file stays deleted, and nothing else leaves"
    assert after["src/components/charts/PieChartComponent.tsx"].endswith("// mine\n")
    assert "PieChart" in after["src/components/runtime/ChartBlock.tsx"]
    assert "RadarChart" not in after["src/components/runtime/ChartBlock.tsx"], "it would import a file that is gone"
    assert json.loads(after["package.json"]) == json.loads(before["package.json"])

    again = lean().regenerate()
    assert (again.written, again.merged, again.deleted) == ([], [], [])
    assert files(folder) == after


def test_what_nothing_uses_leaves_only_when_its_owner_says_so(full):
    folder, lean = full
    (folder / "src/extensions.tsx").write_text('import "./components/runtime/FormBlock";\n', encoding="utf-8")
    pie = folder / "src/components/charts/PieChartComponent.tsx"
    pie.write_text(pie.read_text(encoding="utf-8") + "// mine\n", encoding="utf-8")
    before = files(folder)

    listed = preview_regeneration(lean(drop_unused=True)).deleted
    assert files(folder) == before
    assert lean(drop_unused=True).regenerate().deleted == listed
    after = files(folder)
    assert set(before) - set(after) == set(listed)
    assert "src/components/runtime/MapBlock.tsx" in listed
    assert {"src/components/runtime/FormBlock.tsx", "src/components/charts/PieChartComponent.tsx"} <= set(after)
    assert "leaflet" in before["package.json"] and "leaflet" not in after["package.json"]
    assert "node_modules/leaflet" not in json.loads(after["package-lock.json"])["packages"]
    assert lean().regenerate().written == []


def test_a_file_of_your_own_under_a_name_of_the_library_stays(build_app, tmp_path, caplog):
    app = build_app(CLASSES, {"Books": []})
    folder = tmp_path / "app"
    record_output(ReactGenerator(app.domain, app.gui_model, output_dir=str(folder)))
    own = folder / "src/components/table/TableComponent.tsx"
    own.parent.mkdir(parents=True, exist_ok=True)
    own.write_text("export const TableComponent = () => null;\n", encoding="utf-8")
    page = build_app(CLASSES, {"Books": [TABLE]})
    with caplog.at_level(logging.WARNING):
        ReactGenerator(page.domain, page.gui_model, output_dir=str(folder)).regenerate()
    assert own.read_text(encoding="utf-8") == "export const TableComponent = () => null;\n"
    assert "TableComponent.tsx is your own file" in caplog.text


def test_the_menu_that_every_page_repeats_is_written_once(build_app, tmp_path):
    app = build_app(CLASSES, {"Books": [MENU, TABLE], "Authors": [MENU]})
    menu = app.file("components", "Navigation.tsx")
    assert menu.count('"/books"') and menu.count('"/authors"')
    assert "<Navigation" in app.page("Books") and "<Navigation" in app.page("Authors")
    assert 'id="to-authors"' not in app.page("Books") + app.page("Authors")


def test_a_component_that_does_not_exist_is_refused(build_app):
    app = build_app(CLASSES, {"Books": []})
    with pytest.raises(ValueError, match="there is no Nope.*FormBlock"):
        ReactGenerator(app.domain, app.gui_model, components=["Nope"])


def npm_installed(lock, **fields):
    """The lock file as an installation leaves it: npm ends it with a line ending, and some versions add fields."""
    for entry in lock["packages"].values():
        entry.update(fields)
    return json.dumps(lock, indent=2) + "\n"


@pytest.mark.parametrize("component, package", [("BarChartComponent", "recharts"), ("MapBlock", "leaflet")])
def test_the_first_use_of_a_package_in_an_installed_app_needs_no_merge(build_app, tmp_path, monkeypatch, component, package):
    """Before: the lock file that ``npm install`` had written again counted as an edit, and was refused without pygit2."""
    monkeypatch.setattr(three_way_merge, "_load_pygit2", lambda: None)
    app = build_app(CLASSES, {"Books": [TABLE]})
    out = str(tmp_path / "recorded")
    record_output(ReactGenerator(app.domain, app.gui_model, output_dir=out))
    lock = tmp_path / "recorded" / "package-lock.json"
    installed = npm_installed(json.loads(lock.read_text(encoding="utf-8")), peer=True)
    lock.write_text(installed, encoding="utf-8")

    unchanged = ReactGenerator(app.domain, app.gui_model, output_dir=out).regenerate()
    assert not unchanged.written and not unchanged.merged and lock.read_text(encoding="utf-8") == installed

    report = ReactGenerator(app.domain, app.gui_model, output_dir=out, components=[component]).regenerate()
    assert {"package.json", "package-lock.json"} <= set(report.written) and not report.merged
    assert f"node_modules/{package}" in json.loads(lock.read_text(encoding="utf-8"))["packages"]


@pytest.mark.parametrize("edit", [
    lambda lock: lock["packages"][""]["dependencies"].update({"is-odd": "^3.0.1"}),
    lambda lock: lock["packages"]["node_modules/axios"].update(version="1.99.0", integrity="sha512-other"),
    lambda lock: lock["packages"]["node_modules/axios"].update(resolved="https://npm.company.test/axios.tgz"),
], ids=["a package added", "a version changed", "a company mirror"])
def test_a_lock_file_that_its_owner_changed_is_never_overwritten(build_app, tmp_path, monkeypatch, edit):
    monkeypatch.setattr(three_way_merge, "_load_pygit2", lambda: None)
    app = build_app(CLASSES, {"Books": [TABLE]})
    out = str(tmp_path / "recorded")
    record_output(ReactGenerator(app.domain, app.gui_model, output_dir=out))
    lock = tmp_path / "recorded" / "package-lock.json"
    changed = json.loads(lock.read_text(encoding="utf-8"))
    edit(changed)
    lock.write_text(npm_installed(changed), encoding="utf-8")

    with pytest.raises(MergeNeedsPygit2Error, match="package-lock.json"):
        ReactGenerator(app.domain, app.gui_model, output_dir=out, components=["BarChartComponent"]).regenerate()
    assert lock.read_text(encoding="utf-8") == npm_installed(changed)
