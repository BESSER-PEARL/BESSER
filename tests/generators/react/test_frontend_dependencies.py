"""The generated app installs the same dependencies everywhere: a lockfile ships with package.json.

``package-lock.json.j2`` is npm's output, written by ``.github/scripts/update_react_lockfile.py``. These
tests catch a change to ``package.json.j2`` without that script, for an app with and without a Map (which
adds dependencies). They read the generated files only: no npm, no network.
"""
import json
import re

import pytest

from besser.utilities.secret_redaction import redact_shared_file, redact_text

CLASSES = {"Shop": [("label", "str")]}
MAP = {"type": "map", "attributes": {"id": "shops", "map-title": "Shops"}}
SECTIONS = ("dependencies", "devDependencies")


@pytest.fixture(params=[[], [MAP]], ids=["without a Map", "with a Map"])
def generated(request, build_app):
    """The text of the generated package.json and package-lock.json."""
    app = build_app(CLASSES, {"Shops": request.param})
    return app.file("..", "package.json"), app.file("..", "package-lock.json")


def _locked_path(packages, importer, name):
    """Where Node.js finds ``name`` from the package at ``importer``: the nearest node_modules holding it."""
    while True:
        path = f"{importer}/node_modules/{name}".lstrip("/")
        if path in packages:
            return path
        if not importer:
            return None
        importer = importer.rpartition("node_modules/")[0].rstrip("/")


def _in_range(version, wanted):
    """Whether ``version`` is in ``wanted``: ``1.2.3`` or ``^1.2.3``, the two forms package.json.j2 uses."""
    match = re.fullmatch(r"(\^?)(\d+)\.(\d+)\.(\d+)", wanted)
    assert match, f"teach this test the range {wanted}"
    lowest, actual = tuple(map(int, match.groups()[1:])), tuple(map(int, version.split(".")))
    if not match[1]:
        return actual == lowest
    fixed = next((i for i, part in enumerate(lowest) if part), 2) + 1  # ^0.2.0 keeps the 0.2
    return actual >= lowest and actual[:fixed] == lowest[:fixed]


def test_the_lockfile_declares_what_package_json_declares(generated):
    """``npm ci`` refuses to install otherwise."""
    manifest, lock = map(json.loads, generated)

    root = lock["packages"][""]
    assert {key: root[key] for key in ("name", "version", *SECTIONS)} == {
        key: manifest[key] for key in ("name", "version", *SECTIONS)}
    assert (lock["name"], lock["version"]) == (manifest["name"], manifest["version"])


def test_every_declared_dependency_is_locked_in_its_range(generated):
    manifest, lock = map(json.loads, generated)

    for section in SECTIONS:
        for name, wanted in manifest[section].items():
            version = lock["packages"][f"node_modules/{name}"]["version"]
            assert _in_range(version, wanted), f"{name} {version} is not in {wanted}"


def test_the_lockfile_holds_the_dependency_tree_and_nothing_else(generated):
    """A Map package left in, or left out of, the wrong variant shows here."""
    packages = json.loads(generated[1])["packages"]

    reached, queue = {""}, [""]
    while queue:
        importer = queue.pop()
        entry = packages[importer]
        peers = {name for name in entry.get("peerDependencies", {})
                 if not entry.get("peerDependenciesMeta", {}).get(name, {}).get("optional")}
        for name in {*entry.get("dependencies", {}), *entry.get("devDependencies", {}),
                     *entry.get("optionalDependencies", {}), *peers}:
            path = _locked_path(packages, importer, name)
            assert path, f"{importer or 'package.json'} needs {name}, which is not locked"
            if path not in reached:
                reached.add(path)
                queue.append(path)
    assert reached == set(packages)


def test_every_locked_package_comes_from_the_public_registry_with_its_hash(generated):
    for path, entry in json.loads(generated[1])["packages"].items():
        if path and not entry.get("inBundle"):  # inside another locked package's archive
            assert entry["resolved"].startswith("https://registry.npmjs.org/"), path
            assert entry["integrity"].startswith("sha512-"), path


def test_secret_redaction_leaves_the_lockfile_alone(generated):
    """A hash taken for a key and masked would fail every install of a delivered app."""
    lock = generated[1]

    assert redact_shared_file("frontend/package-lock.json", lock) == (lock, 0)
    assert redact_text(lock)[0] == lock
