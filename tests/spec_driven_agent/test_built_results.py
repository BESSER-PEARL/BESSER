"""A built file the app itself serves is delivered; every other one stays out, as before.

Production run bf3e7b1d: the user asked for an installable file. The agent built it, copied it to
``dist/`` and added a route that serves it; the download left ``dist/`` out, nothing said so, and the
delivered route pointed at a file that was not there.
"""
from __future__ import annotations

import gzip
import io
import itertools
import os
import sqlite3
import tarfile
import zipfile

import pytest

from besser.spec_driven_agent.state import built_results
from besser.spec_driven_agent.state.built_results import BuiltResults, find_built_results, not_delivered_issues
from besser.spec_driven_agent.validation.issues import _classify_issue, is_completion_issue
from besser.spec_driven_agent.validation.user_wording import user_sentence
from tests.spec_driven_agent.test_phase3_toolchain import _build_orchestrator

SETUP = "dist/bookshelf-setup.bin"
_BINARY = b"\x7fBIN\x00\x01" * 64

_ROUTE = '''import os
from fastapi import FastAPI
from fastapi.responses import FileResponse

app = FastAPI()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# copied there from desktop/build/bookshelf-unsigned.bin
SETUP = os.path.join(ROOT, "dist", "bookshelf-setup.bin")
PAGE = os.path.join(ROOT, "frontend", "dist", "index.html")


@app.get("/download/desktop")
def desktop():
    return FileResponse(SETUP, filename="bookshelf-setup.bin")
'''
_SCRIPT = '''#!/bin/sh
cc -o desktop/build/bookshelf-unsigned.bin desktop/main.c
sign desktop/build/bookshelf-unsigned.bin desktop/build/parts.jar > dist/bookshelf-setup.bin
'''


def put(root, rel: str, content="x\n") -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))


def bookshelf(root) -> str:
    """An app whose desktop installer was built into ``dist/``, beside everything else builds leave."""
    put(root, "README.md", "# Bookshelf\n\nStart the backend, then open the shelf.\n")
    put(root, "backend/main_api.py", _ROUTE)
    put(root, "backend/requirements.txt", "fastapi\n")
    put(root, "scripts/build_desktop.sh", _SCRIPT)
    put(root, "frontend/package.json", '{"main": "dist/index.js"}\n')
    put(root, "frontend/src/app.js", "start();\n")
    put(root, ".gitignore", "node_modules/\ndist/\nbuild/\n")
    put(root, SETUP, _BINARY)
    put(root, "desktop/build/bookshelf-unsigned.bin", _BINARY)
    put(root, "desktop/build/parts.jar", _BINARY)
    put(root, "frontend/dist/index.html", '<script src="/assets/index-1a2b.js"></script>\n')
    put(root, "frontend/dist/assets/index-1a2b.js", "start()\n")
    put(root, "frontend/dist/assets/cover.png", _BINARY)
    put(root, "frontend/node_modules/lib/dist/lib.bin", _BINARY)
    return str(root)


def test_the_file_the_app_serves_is_delivered_and_the_rest_of_the_builds_is_not(tmp_path):
    assert find_built_results(bookshelf(tmp_path)) == BuiltResults((SETUP,), finished=(SETUP,))


def test_two_files_served_from_one_folder_are_both_delivered(tmp_path):
    put(tmp_path, "server.py", 'WIN = ROOT / "dist" / "shelf.exe"\nMAC = ROOT / "dist" / "shelf.dmg"\n')
    put(tmp_path, "dist/shelf.exe", _BINARY)
    put(tmp_path, "dist/shelf.dmg", _BINARY)
    assert find_built_results(str(tmp_path)).delivered == ("dist/shelf.dmg", "dist/shelf.exe")


@pytest.mark.parametrize("code, delivered", [
    ('SETUP = ROOT / "dist" / "bookshelf-setup.bin"\n', (SETUP,)),
    ('DIST = "dist"\nSETUP = ROOT / "deliverables" / "bookshelf-setup.bin"\n', ()),
])
def test_a_copy_in_deliverables_does_not_break_a_route_to_the_build_folder(tmp_path, code, delivered):
    put(tmp_path, "server.py", code)
    put(tmp_path, SETUP, _BINARY)
    put(tmp_path, "deliverables/bookshelf-setup.bin", _BINARY)
    assert find_built_results(str(tmp_path)).delivered == delivered


@pytest.mark.parametrize("name, code", [
    ("server.py", 'SETUP = ROOT / "dist" / "bookshelf-setup.bin"\n'),
    ("server.py", 'DIST = ROOT / "dist"\nSETUP = DIST / "bookshelf-setup.bin"\n'),
    ("server.py", 'SETUP = f"{ROOT}/dist/bookshelf-setup.bin"\n'),
    ("server.js", 'res.sendFile(path.resolve(__dirname, "../dist/bookshelf-setup.bin"));\n'),
    ("server.js", "res.download(__dirname + '/dist/bookshelf-setup.bin');\n"),
    ("server.py", 'SETUP = os.getenv("SETUP_PATH", "dist/bookshelf-setup.bin")\n'),
    ("server.js", 'const setup = process.env.SETUP || "dist/bookshelf-setup.bin";\n'),
    ("server.ts", "const setup = `${root}/dist/bookshelf-setup.bin`;\n"),
    ("Shelf.java", 'class Shelf { Path p = Path.of(root, "dist", "bookshelf-setup.bin"); }\n'),
    ("main.go", 'package main\nfunc f() { http.ServeFile(w, r, "dist/bookshelf-setup.bin") }\n'),
    ("Shelf.kt", 'val setup = File("$root/dist/bookshelf-setup.bin")\n'),
    ("Shelf.cs", 'var setup = "dist\\\\bookshelf-setup.bin";\n'),
])
def test_a_path_is_read_however_the_code_writes_it(tmp_path, name, code):
    put(tmp_path, name, code)
    assert [item.path for item in find_built_results(str(tmp_path)).missing] == (
        [] if "DIST /" in code else [SETUP])  # in two statements it is recognised once the file exists
    put(tmp_path, SETUP, _BINARY)
    assert find_built_results(str(tmp_path)).delivered == (SETUP,)


@pytest.mark.parametrize("name, text", [
    ("server.py", "# see dist/bookshelf-setup.bin\n"),
    ("server.py", '"""Serves dist/bookshelf-setup.bin."""\n'),
    ("server.js", 'const url = "https://cdn.example.com/dist/bookshelf-setup.bin";\n'),
    ("web/src/a.ts", 'import setup from "shelf-kit/dist/bookshelf-setup.bin?url";\n'),
    ("web/src/a.tsx", 'export const A = () => <a href="/dist/bookshelf-setup.bin">Get it</a>;\n'),
    ("build.py", 'shutil.copy("dist/bookshelf-setup.bin", "out")\n'),
    ("scripts/pack.py", 'open("dist/bookshelf-setup.bin", "rb")\n'),
    ("start.sh", "./dist/bookshelf-setup.bin\n"),
    ("Dockerfile", "COPY --from=build /app/dist/bookshelf-setup.bin /\n"),
    ("docker-compose.yml", "command: ./dist/bookshelf-setup.bin\n"),
    (".github/workflows/ci.yml", "path: dist/bookshelf-setup.bin\n"),
    ("Procfile", "web: ./dist/bookshelf-setup.bin\n"),
    ("build.gradle.kts", 'archiveFile.set(file("dist/bookshelf-setup.bin"))\n'),
])
@pytest.mark.parametrize("exists", [True, False])
def test_naming_a_built_file_is_not_opening_it(tmp_path, name, text, exists):
    put(tmp_path, name, text)
    if exists:
        put(tmp_path, SETUP, _BINARY)
    assert find_built_results(str(tmp_path)) == BuiltResults()


# ---------------------------------------------------------------- projects whose README runs a build


_PROJECTS = [
    ("target/shelf-0.1.jar", "mvn package, then `java -jar target/shelf-0.1.jar`.", "pom.xml"),
    ("build/libs/shelf-0.1.jar", "`java -jar build/libs/shelf-0.1.jar`", "build.gradle"),
    ("build/app/outputs/shelf-release.apk", "Flutter writes build/app/outputs/shelf-release.apk.", "pubspec.yaml"),
    ("dist/shelf.exe", "pyinstaller gives `dist/shelf.exe`", "shelf.spec"),
    ("dist/shelf-0.1-py3-none-any.whl", "pip install dist/shelf-0.1-py3-none-any.whl", "pyproject.toml"),
]


@pytest.mark.parametrize("built, readme, manifest", _PROJECTS)
def test_a_file_only_the_readme_names_is_mentioned_when_it_exists_and_never_delivered(
        tmp_path, built, readme, manifest):
    put(tmp_path, "README.md", readme + "\n")
    put(tmp_path, manifest)
    put(tmp_path, "src/Shelf.java", "class Shelf { Object log = LoggerFactory.getLogger(Shelf.class); }\n")
    assert find_built_results(str(tmp_path)) == BuiltResults()
    put(tmp_path, built, _BINARY)
    put(tmp_path, "target/classes/Shelf.class", _BINARY)
    assert find_built_results(str(tmp_path)) == BuiltResults(left_out=(built,))
    assert not_delivered_issues(str(tmp_path)) == []


def test_an_archive_left_out_by_its_name_is_mentioned_wherever_it_is(tmp_path):
    put(tmp_path, "README.md", "Load `plugin/plugin.zip` in the shop.\n")
    put(tmp_path, "plugin/plugin.zip", _zip({"plugin.txt": "x\n"}))
    assert find_built_results(str(tmp_path)) == BuiltResults(left_out=("plugin/plugin.zip",))


@pytest.mark.parametrize("copy", ["deliverables/bookshelf.bin", "public/downloads/bookshelf.bin"])
def test_a_built_file_delivered_under_another_name_is_not_left_out(tmp_path, copy):
    put(tmp_path, "README.md", "The build writes `desktop/build/shelf-unsigned.bin`.\n")
    put(tmp_path, "desktop/build/shelf-unsigned.bin", _BINARY)
    left_out = BuiltResults(left_out=("desktop/build/shelf-unsigned.bin",))
    assert find_built_results(str(tmp_path)) == left_out
    put(tmp_path, copy, _BINARY[:-1] + b"\x02")  # an older build: as large, other contents
    assert find_built_results(str(tmp_path)).left_out == left_out.left_out
    put(tmp_path, copy, _BINARY)
    assert find_built_results(str(tmp_path)).left_out == ()


@pytest.mark.parametrize("copy", ["deliverables/signed.keystore", "plugin/shelf.zip", "logs/shelf.log"])
def test_a_copy_that_is_not_delivered_either_leaves_the_built_file_named(tmp_path, copy):
    put(tmp_path, "README.md", "The build writes `target/shelf.jar`.\n")
    put(tmp_path, "target/shelf.jar", _BINARY)
    put(tmp_path, copy, _BINARY)
    assert copy not in find_built_results(str(tmp_path)).finished
    assert find_built_results(str(tmp_path)).left_out == ("target/shelf.jar",)


def test_a_built_file_is_read_for_that_only_beside_a_delivered_one_of_its_size(tmp_path, monkeypatch):
    put(tmp_path, "README.md", "The build writes `target/shelf.jar`.\n")
    put(tmp_path, "target/shelf.jar", _BINARY)
    put(tmp_path, "data/shelf.bin", _BINARY + b"\x00")
    monkeypatch.setattr(built_results, "_digest", lambda *args: pytest.fail("compared files of two sizes"))
    assert find_built_results(str(tmp_path)).left_out == ("target/shelf.jar",)


def test_a_copy_rewritten_within_one_tick_of_the_file_clock_is_read_again(tmp_path):
    put(tmp_path, "README.md", "The build writes `target/shelf.jar`.\n")
    put(tmp_path, "target/shelf.jar", _BINARY)
    for content, left_out in ((_BINARY, ()), (_BINARY[:-1] + b"\x02", ("target/shelf.jar",))):
        put(tmp_path, "deliverables/shelf.bin", content)
        os.utime(tmp_path / "deliverables" / "shelf.bin", ns=(10 ** 18, 10 ** 18))
        assert find_built_results(str(tmp_path)).left_out == left_out


def test_an_empty_file_is_no_copy_of_another(tmp_path):
    put(tmp_path, "README.md", "The build writes `target/shelf.jar`.\n")
    put(tmp_path, "target/shelf.jar", b"")
    put(tmp_path, "shelf/__init__.py", b"")
    assert find_built_results(str(tmp_path)).left_out == ("target/shelf.jar",)


def test_deliverables_hold_archives_and_pass_the_private_data_check(tmp_path):
    put(tmp_path, "deliverables/plugin.zip", _zip({"plugin.txt": "x\n"}))
    put(tmp_path, "deliverables/shelf.apk", _zip({"classes.dex": _BINARY}))
    put(tmp_path, "deliverables/guide.md", "Read me\n")
    put(tmp_path, "deliverables/signed.apk", _zip({"assets/release.jks": _KEY_STORE}))
    put(tmp_path, "deliverables/upload.keystore", _KEY_STORE)
    results = find_built_results(str(tmp_path))
    assert results.delivered == ("deliverables/plugin.zip",)  # the others need no rule to be delivered
    assert results.finished == ("deliverables/guide.md", "deliverables/plugin.zip", "deliverables/shelf.apk")
    assert results.withheld == ("deliverables/signed.apk", "deliverables/upload.keystore")
    assert len(not_delivered_issues(str(tmp_path))) == 2


def test_a_large_table_in_deliverables_is_delivered(tmp_path):
    put(tmp_path, "deliverables/loans.csv", "reader,book\n" * 2_500_000)
    assert find_built_results(str(tmp_path)).withheld == ()


# ------------------------------------------------------------------- what is never delivered


_PEM = "-----BEGIN RSA PRIVATE KEY-----\n" + ("MIIEpAIBAAKCAQEA" * 4 + "\n") * 12 + "-----END RSA PRIVATE KEY-----\n"
_KEY_STORE = b"\xfe\xed\xfe\xed\x00\x00\x00\x02" + _BINARY


def _database() -> bytes:
    with sqlite3.connect(":memory:") as connection:
        connection.execute("create table reader (name text)")
        return connection.serialize()


def _zip(members: dict) -> bytes:
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return packed.getvalue()


def _tar(members: dict) -> bytes:
    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w:gz") as archive:
        for name, content in members.items():
            content = content.encode("utf-8") if isinstance(content, str) else content
            info = tarfile.TarInfo(name)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    return packed.getvalue()


def _serves(root, rel: str, content) -> BuiltResults:
    put(root, rel, content)
    put(root, "server.py", f'FILE = ROOT / "{rel}"\n')
    return find_built_results(str(root))


_PRIVATE = {
    "shelf.DB": _BINARY, "shelf.bin": _database(), "release.JKS": _BINARY, "upload.bin": _KEY_STORE,
    "signing.p12": _BINARY, "signing.bin": b"\x30\x82\x09\xd1\x02\x01\x03" + _BINARY, "server.PEM": _PEM,
    "id_rsa": _PEM, "prod.env": "MODE=x\n", "settings.txt": "KEY = 'sk-ant-api03-" + "a1B2" * 12 + "'\n",
}


@pytest.mark.parametrize("name", _PRIVATE)
def test_private_files_stay_out_under_any_name_and_the_run_says_why(tmp_path, name):
    results = _serves(tmp_path, f"dist/{name}", _PRIVATE[name])
    assert results.delivered == ()
    [item] = results.missing
    assert "did not build" not in item.reason and "private data" in item.reason
    [finding] = not_delivered_issues(str(tmp_path))
    assert finding.endswith("or other private data.")  # no advice to put it where it would be delivered
    assert user_sentence(finding).startswith(f"dist/{name} is not in the download: it is opened in server.py, but ")


@pytest.mark.parametrize("archive, pack", [("shelf.zip", _zip), ("shelf.apk", _zip)])
@pytest.mark.parametrize("name", _PRIVATE)
def test_an_archive_is_checked_like_what_is_in_it(tmp_path, archive, pack, name):
    results = _serves(tmp_path, f"dist/{archive}", pack({"main.py": "app = None\n", f"A/{name}": _PRIVATE[name]}))
    assert results.delivered == () and len(results.missing) == 1


def _damaged() -> bytes:
    """Its first member is broken, the private one comes after it."""
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w") as archive:
        archive.writestr("a.txt", "hello hello")
        archive.writestr(".env", "A=1\n")
    return packed.getvalue().replace(b"hello hello", b"hello jello", 1)


@pytest.mark.parametrize("content", [
    _damaged(), _zip({"a.txt": "x\n"})[:60], _zip({"inner.zip": _zip({".env": "A=1\n"})}),
    _zip({"inner.tar": gzip.decompress(_tar({".env": "A=1\n"}))}), b"7z\xbc\xaf\x27\x1c" + _BINARY,
    _tar({"a.txt": "x\n"}), gzip.decompress(_tar({"a.txt": "x\n"})),
], ids=["damaged", "cut", "zip in zip", "tar in zip", "7z", "tar.gz", "tar"])
def test_an_archive_that_cannot_be_checked_stays_out(tmp_path, content):
    assert _serves(tmp_path, "dist/shelf.zip", content).delivered == ()


def test_an_ordinary_installer_passes(tmp_path):
    apk = _zip({"classes.dex": _BINARY, "res/icon.png": _BINARY, "assets/index.html": "<html></html>\n",
                ".env.example": "API_KEY=\n", "okhttp/suffixes.gz": gzip.compress(b"com\norg\n")})
    assert _serves(tmp_path, "dist/shelf.apk", apk).delivered == ("dist/shelf.apk",)


def test_the_check_reads_a_bounded_amount(tmp_path, monkeypatch):
    """A 250 KB zip of repeated text unpacks to 100 MB; scanning all of it took 35 s."""
    monkeypatch.setattr(built_results, "MAX_SCANNED_BYTES", 4 * 1024 * 1024)
    bomb = _zip({f"{n}.txt": "word = value ; x\n" * 60_000 for n in range(40)})
    read = []
    redact = built_results.redact_text
    monkeypatch.setattr(built_results, "redact_text", lambda text, **kw: read.append(len(text)) or redact(text, **kw))
    assert _serves(tmp_path, "dist/shelf.zip", bomb).delivered == ()
    assert sum(read) <= 4 * 1024 * 1024


@pytest.mark.parametrize("unit", ['"word1234", ', '", "', "a/", "dist/", "a.", '"' + " " * 50])
def test_reading_a_large_source_is_linear(tmp_path, monkeypatch, assert_scales_linearly, unit):
    """One pattern over a 900 KB word list took 130 s."""
    # The check doubles an input that is read too fast to time; past this limit a file is not read at all.
    monkeypatch.setattr(built_results, "_MAX_SOURCE_BYTES", 10 ** 9)
    folders = itertools.count()

    def reading(size: int):
        root = tmp_path / str(next(folders))  # a new one each time: what was read once is cached
        put(root, "data.py", 'X = "dist/a.bin"\nY = [' + unit * (size // len(unit)))
        put(root, "README.md", unit * (size // len(unit)))

        def read():
            assert [item.path for item in find_built_results(str(root)).missing] == ["dist/a.bin"]
        return read

    reading(1_000)()  # imports and the lexer
    try:  # one round is enough unless the machine is busy; all five would take five times as long
        assert_scales_linearly(reading, 15_000, repeats=1, factor=16)
    except AssertionError:
        assert_scales_linearly(reading, 15_000, factor=16)


def test_a_link_in_a_build_folder_is_not_followed(tmp_path):
    outside = tmp_path / "outside.bin"
    outside.write_bytes(_BINARY)
    root = tmp_path / "run"
    put(root, "server.py", 'FILE = "dist/shelf.bin"\n')
    (root / "dist").mkdir()
    os.symlink(outside, root / "dist" / "shelf.bin")
    assert find_built_results(str(root)).delivered == ()


# --------------------------------------------------------------------- what the run says


def test_a_served_file_that_was_never_built_is_an_open_item_in_plain_words(tmp_path):
    bookshelf(tmp_path)
    (tmp_path / SETUP).unlink()
    [finding] = not_delivered_issues(str(tmp_path))
    issue = _classify_issue(finding)
    assert issue.severity == "warning" and not is_completion_issue(issue)
    assert user_sentence(finding) == (
        "dist/bookshelf-setup.bin is not in the download: it is opened in backend/main_api.py, "
        "but the run did not build it.")


@pytest.mark.parametrize("code", [
    'PAGE = os.path.join(ROOT, "frontend", "dist", "index.html")\n',
    'app.mount("/", StaticFiles(directory="frontend/dist"))\nICON = "favicon.ico"\nNAME = "orders.xlsx"\n',
    'x = config("target", "user.name")\n',
    'DB = "build/shelf.db"\n',
])
def test_what_is_no_built_file_of_the_app_is_not_reported(tmp_path, code):
    put(tmp_path, "server.py", code)
    assert not_delivered_issues(str(tmp_path)) == []


def test_a_result_over_the_size_limit_is_left_out_and_said(tmp_path, monkeypatch):
    bookshelf(tmp_path)
    monkeypatch.setattr(built_results, "MAX_RESULTS_BYTES", 100)
    [finding] = not_delivered_issues(str(tmp_path))
    assert finding.startswith(f"not delivered: {SETUP}: ") and "MB limit" in finding


def test_the_agent_sees_it_and_building_the_file_settles_it(tmp_path):
    """Building a file changes no source, so the cached answer of validate_app would stay."""
    bookshelf(tmp_path)
    (tmp_path / SETUP).unlink()
    orch = _build_orchestrator(tmp_path)
    assert [issue for issue in orch._validate_app()["issues"] if "not delivered: " in issue]
    put(tmp_path, SETUP, _BINARY)
    assert not [issue for issue in orch._validate_app()["issues"] if "not delivered: " in issue]


# ---------------------------------------------------------------- the run's own steps


def test_the_list_of_output_files_names_it(tmp_path):
    orch = _build_orchestrator(tmp_path)
    bookshelf(tmp_path)
    orch._save_recipe("Build a desktop installer", 1.0)
    paths = [entry["path"] for entry in orch.saved_recipe["output_files"]]
    assert SETUP in paths and "backend/main_api.py" in paths
    assert not [path for path in paths if path != SETUP and {"dist", "build"} & set(path.split("/"))]


def test_a_rollback_puts_back_the_file_of_the_restored_version(tmp_path):
    bookshelf(tmp_path)
    orch = _build_orchestrator(tmp_path)
    assert orch._create_snapshot()
    put(tmp_path, SETUP, b"\x00broken")
    put(tmp_path, "backend/main_api.py", "app = None\n")
    assert orch._restore_snapshot()
    assert (tmp_path / SETUP).read_bytes() == _BINARY
    assert find_built_results(str(tmp_path)).delivered == (SETUP,)


def test_the_judge_is_told_which_built_files_are_delivered(tmp_path):
    from besser.spec_driven_agent.planning.requirements_ledger import build_app_digest

    bookshelf(tmp_path)
    put(tmp_path, "deliverables/guide.pdf", _BINARY)
    put(tmp_path, "deliverables/release.jks", _KEY_STORE)
    digest = build_app_digest(str(tmp_path))
    assert f"Built files delivered with the application: deliverables/guide.pdf, {SETUP}\n" in digest
    (tmp_path / SETUP).unlink()
    (tmp_path / "deliverables" / "guide.pdf").unlink()  # the key store is left: never named
    assert "Built files delivered" not in build_app_digest(str(tmp_path))
