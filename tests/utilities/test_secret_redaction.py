"""Security-boundary tests for generated artifacts and SSE-safe text."""

import os
import threading
import time

import pytest

from besser.utilities.secret_redaction import (
    REDACTED_SECRET,
    looks_like_secret_env,
    redact_text,
    scrub_secret_files,
)


def test_env_placeholders_are_not_treated_as_secrets():
    content = (
        "OPENAI_API_KEY=your-key-here\n"
        "DATABASE_URL=${DATABASE_URL}\n"
        "PASSWORD=<set-me>\n"
    )
    assert looks_like_secret_env(content) is False
    assert redact_text(content) == (content, 0)


def test_populated_generic_secret_assignment_is_redacted():
    safe, findings = redact_text("DATABASE_PASSWORD=correct-horse-battery-staple\n")
    assert safe == f"DATABASE_PASSWORD={REDACTED_SECRET}\n"
    assert findings == 1


def test_scrubber_does_not_follow_symlinks(tmp_path):
    outside = tmp_path / "outside.txt"
    token = "ghp_0123456789abcdefghijklmnopqrstuv"
    outside.write_text(token, encoding="utf-8")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    link = workspace / "linked.txt"
    try:
        link.symlink_to(outside)
    except OSError:
        return

    result = scrub_secret_files(str(workspace))
    assert result.findings == 0
    assert outside.read_text(encoding="utf-8") == token


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs POSIX FIFOs")
def test_scrubber_skips_a_fifo_instead_of_blocking_on_it(tmp_path):
    """A run's ``mkfifo`` left in the workspace hung packaging forever:
    ``open()`` on a FIFO blocks until a writer appears."""
    (tmp_path / "app.py").write_text("KEY = 'ghp_0123456789abcdefghijklmnopqrstuvwxyz'\n", encoding="utf-8")
    os.mkfifo(tmp_path / "pipe")
    results = []
    worker = threading.Thread(target=lambda: results.append(scrub_secret_files(str(tmp_path))), daemon=True)
    worker.start()
    worker.join(5)

    assert results, "scrub_secret_files blocked on the FIFO"
    assert results[0].redacted_files == ("app.py",)

# ----------------------------------------------------------------------
# Redaction must never corrupt source code
#
# Regression: generated files came out unable to import. The name-based .env
# heuristic was being
# applied to Python, where it matches on the variable NAME and replaces the
# whole value with a bare [REDACTED] - legal in a .env file, a list containing
# an undefined name in Python:
#
#     SECRET_KEY = [REDACTED]                    NameError at import
#     ACCESS_TOKEN_EXPIRE_MINUTES = [REDACTED]   an INTEGER, not a secret
#     token_data = [REDACTED]                    a local variable
#
# The last two are not credentials at all; their names merely contain "TOKEN".
# ----------------------------------------------------------------------


def test_python_source_stays_parseable():
    import ast
    src = (
        'SECRET_KEY = "dev-secret"\n'
        "ACCESS_TOKEN_EXPIRE_MINUTES = 30\n"
        'API_TOKEN_HEADER = "X-Token"\n'
    )
    out, _ = redact_text(src, env_style=False)
    ast.parse(out)          # the whole point: it must still be Python
    assert "[REDACTED]" not in out


def test_non_secrets_whose_NAME_contains_token_are_untouched():
    src = "ACCESS_TOKEN_EXPIRE_MINUTES = 30\ntoken_data = payload.get('sub')\n"
    out, findings = redact_text(src, env_style=False)
    assert out == src
    assert findings == 0


def test_a_real_provider_key_in_source_is_still_redacted_inside_its_quotes():
    """The value-token pattern matches the token, not the quotes, so the file
    keeps parsing while the credential goes."""
    import ast
    src = 'KEY = "sk-ant-api03-AAAAAAAAAAAAAAAAAAAAAA"\n'
    out, findings = redact_text(src, env_style=False)
    assert findings == 1
    assert "sk-ant-api03" not in out
    assert out.strip() == 'KEY = "[REDACTED]"'
    ast.parse(out)


def test_env_style_redaction_is_unchanged():
    """The .env behaviour this protects must not regress."""
    out, findings = redact_text(
        "API_KEY=sk-live-abcdefghijklmnop\n", env_style=True
    )
    assert "sk-live" not in out
    assert findings >= 1


def test_env_style_defaults_to_true():
    """Other callers (SSE payload redaction) rely on the default."""
    out, _ = redact_text("SECRET=hunter2\n")
    assert "hunter2" not in out


# ----------------------------------------------------------------------
# A populated .env must be caught whatever its line endings or shell style:
# missing it means the file is neither removed nor redacted before a GitHub
# push or a test-link upload.
# ----------------------------------------------------------------------


def test_env_style_redaction_with_windows_line_endings_keeps_them():
    safe, findings = redact_text("OPENAI_API_KEY=Zq7abcdefgh12345\r\nDB_PASSWORD=hunter2hunter2\r\n")
    assert findings == 2
    assert safe == f"OPENAI_API_KEY={REDACTED_SECRET}\r\nDB_PASSWORD={REDACTED_SECRET}\r\n"


def test_env_style_redaction_catches_export_lines():
    safe, findings = redact_text("export OPENAI_API_KEY=Zq7abcdefgh12345\nexport  DEBUG=true\n")
    assert findings == 1
    assert safe == f"export OPENAI_API_KEY={REDACTED_SECRET}\nexport  DEBUG=true\n"


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_an_empty_secret_never_redacts_the_next_line(newline):
    """An unset key in a ``.env.example`` is not a secret, and neither is the line after it."""
    content = newline.join(["SECRET_KEY=", "DEBUG=true", "export API_TOKEN=", "PORT=8000", ""])
    assert redact_text(content) == (content, 0)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_scrub_removes_a_populated_env_and_keeps_a_placeholder_template(tmp_path, newline):
    (tmp_path / ".env").write_bytes(newline.join(["export DB_PASSWORD=hunter2hunter2", ""]).encode())
    template = newline.join(["export OPENAI_API_KEY=your-key-here", "SECRET_KEY=changeme", "DEBUG=true", ""])
    (tmp_path / ".env.example").write_bytes(template.encode())

    result = scrub_secret_files(str(tmp_path))

    assert result.removed_files == (".env",)
    assert result.redacted_files == ()
    assert (tmp_path / ".env.example").read_bytes() == template.encode()


@pytest.mark.parametrize("content", [
    "\n" * 20_000 + "x",                       # blank lines: 15 s before the fix
    "\r\n" * 10_000 + "x",
    "TOKEN" * 8_000,                           # one long name: 3 s before the fix
    ("SECRET_" * 2_000 + "\n") * 3,
], ids=["blank-lines", "blank-crlf-lines", "one-long-name", "long-names"])
def test_env_style_redaction_takes_linear_time_on_text_an_agent_can_write(content):
    """A ``.env`` up to 2 MiB is scanned in the backend; a slow pattern would stall it for every user."""
    started = time.perf_counter()
    assert redact_text(content) == (content, 0)
    assert time.perf_counter() - started < 1.0
