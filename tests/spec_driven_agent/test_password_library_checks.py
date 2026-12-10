"""A password library left out of requirements.txt, and a password hashed with a fast digest.

Campaign run b16-a4 (2026-12-09, a marketplace with login) imported bcrypt inside
``try/except ImportError`` without declaring it, so a fresh install stored
``"sha256$" + sha256(password)``: unsalted SHA-256. The import check skipped the guarded import
and allowlisted bcrypt anyway, and nothing looked at the hash. Both are warnings, like the other
``possibly missing module:`` findings; the app starts.
"""

import textwrap

from besser.spec_driven_agent.validation.issues import _classify_issue
from besser.spec_driven_agent.validation.python_imports import _undeclared_security_imports, _weak_password_hashes

# b16-a4 backend/auth_utils.py, the hashing half, as delivered.
_B16_AUTH_UTILS = '''
import datetime
import hashlib
import hmac

try:
    import bcrypt as _bcrypt
except ImportError:  # pragma: no cover - fallback when bcrypt is absent
    _bcrypt = None


def hash_password(plain: str) -> str:
    if _bcrypt is not None:
        return _bcrypt.hashpw(plain.encode("utf-8"), _bcrypt.gensalt()).decode("utf-8")
    # Deterministic fallback so the app still works without bcrypt installed.
    return "sha256$" + hashlib.sha256(plain.encode("utf-8")).hexdigest()


def verify_password(plain: str, stored: str) -> bool:
    if stored.startswith("sha256$"):
        return hmac.compare_digest(
            stored, "sha256$" + hashlib.sha256(plain.encode("utf-8")).hexdigest()
        )
    return False


def make_token(user_id, secret: bytes) -> str:
    payload = f"{user_id}|{datetime.date.today()}"
    return hmac.new(secret, payload.encode("utf-8"), hashlib.sha256).hexdigest()
'''
# b16-a4 backend/requirements.txt, as delivered.
_B16_REQUIREMENTS = "fastapi>=0.103.0\nuvicorn>=0.15.0\npydantic>=2.0.0\nsqlalchemy>=2.0.0\npython-multipart>=0.0.6\n"


def _app(tmp_path, files):
    for name, text in files.items():
        path = tmp_path / "backend" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")
    return str(tmp_path)


def test_b16_bcrypt_under_an_import_error_handler_is_reported(tmp_path):
    app = _app(tmp_path, {"auth_utils.py": _B16_AUTH_UTILS, "requirements.txt": _B16_REQUIREMENTS})

    [finding] = _undeclared_security_imports(app)
    assert finding.startswith("possibly missing module: backend/auth_utils.py imports 'bcrypt', ")
    assert "runs the fallback" in finding
    assert _classify_issue(finding).severity == "warning"


def test_b16_sha256_password_hash_is_reported(tmp_path):
    app = _app(tmp_path, {"auth_utils.py": _B16_AUTH_UTILS, "requirements.txt": _B16_REQUIREMENTS})

    [finding] = _weak_password_hashes(app)
    # hash_password and verify_password; make_token's HMAC digestmod is not a hash of a password.
    assert finding.startswith("weak password hash: backend/auth_utils.py lines 16, 22 ")
    assert _classify_issue(finding).severity == "warning"


def test_a_declared_library_is_not_reported(tmp_path):
    for requirement in ("bcrypt==4.2.1", "passlib[bcrypt]>=1.7", "Flask-Bcrypt"):
        app = _app(tmp_path, {"auth_utils.py": _B16_AUTH_UTILS,
                              "requirements.txt": _B16_REQUIREMENTS + requirement + "\n"})
        assert _undeclared_security_imports(app) == [], requirement


def test_an_unguarded_undeclared_jwt_import_is_reported_and_its_providers_count(tmp_path):
    files = {"tokens.py": "import jwt\n", "requirements.txt": _B16_REQUIREMENTS}
    [finding] = _undeclared_security_imports(_app(tmp_path, files))
    assert "imports 'jwt'" in finding and "cannot import it" in finding
    for requirement in ("PyJWT>=2.8", "djangorestframework-simplejwt"):
        files["requirements.txt"] = _B16_REQUIREMENTS + requirement + "\n"
        assert _undeclared_security_imports(_app(tmp_path, files)) == [], requirement


def test_an_app_without_a_manifest_is_not_checked(tmp_path):
    assert _undeclared_security_imports(_app(tmp_path, {"auth_utils.py": _B16_AUTH_UTILS})) == []


def test_a_slow_or_pre_hashed_password_is_not_reported(tmp_path):
    app = _app(tmp_path, {"security.py": '''
        import base64
        import hashlib
        import bcrypt
        from hashlib import sha256


        def hash_password(password: str) -> str:
            salt = b"0123456789abcdef"
            return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 600_000).hex()


        def hash_long_password(password: str) -> bytes:
            return bcrypt.hashpw(base64.b64encode(hashlib.sha256(password.encode()).digest()), bcrypt.gensalt())


        def prehash_password(password: str) -> bytes:
            digest = base64.b64encode(sha256(password.encode()).digest())
            return bcrypt.hashpw(digest, bcrypt.gensalt())


        def file_checksum(data: bytes) -> str:
            return hashlib.sha256(data).hexdigest()
        ''', "requirements.txt": "bcrypt\n"})
    assert _weak_password_hashes(app) == []


def test_a_password_attribute_hashed_anywhere_is_reported(tmp_path):
    app = _app(tmp_path, {"routers/user.py": '''
        import hashlib


        def register(data, database):
            user = User(passwordHash=hashlib.new("md5", data.password.encode()).hexdigest())
            database.add(user)
        '''})
    [finding] = _weak_password_hashes(app)
    assert finding.startswith("weak password hash: backend/routers/user.py line 6 ")


def test_the_validation_run_reports_both_as_warnings(tmp_path, simple_library_book_model):
    from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
    from besser.spec_driven_agent.providers.llm_client import UsageTracker

    class _Client:
        model = "mock-model"
        max_tokens = 4096
        usage = UsageTracker("mock-model")

    app = _app(tmp_path, {"auth_utils.py": _B16_AUTH_UTILS, "requirements.txt": _B16_REQUIREMENTS})
    orchestrator = LLMOrchestrator(llm_client=_Client(), domain_model=simple_library_book_model, output_dir=app,
                                   enable_checkpointing=False, enable_tracing=False,
                                   enable_import_smoke_check=False)
    found = [_classify_issue(item) for item in orchestrator._collect_execution_issues()]
    ours = [issue for issue in found if "auth_utils.py" in issue.message]

    assert [issue.message.split(":")[0] for issue in ours] == ["possibly missing module", "weak password hash"]
    assert {issue.severity for issue in ours} == {"warning"}


def test_a_reset_token_hashed_with_sha256_is_not_a_weak_password_hash(tmp_path):
    """Review of 2026-12-10 (N4): any password word in the function's name counted, so hashing a reset token
    was reported. A password function hashing a token is not either; hashing the password itself still is."""
    app = _app(tmp_path, {"auth.py": '''
        import hashlib
        import secrets


        def hash_password_token(token):
            return hashlib.sha256(token.encode()).hexdigest()


        def create_password_reset(user, database):
            token = secrets.token_urlsafe(32)
            user.reset_token_hash = hashlib.sha256(token.encode()).hexdigest()
            return token


        def reset_password(token, new_password, database):
            digest = hashlib.sha256(token.encode()).hexdigest()
            return database.query(digest)


        def verify_password(plain, stored):
            if stored.startswith("sha256$"):  # a legacy hash: still a password checked with a fast digest
                return hashlib.sha256(plain.encode()).hexdigest() == stored[7:]
            return False
        '''})
    [finding] = _weak_password_hashes(app)
    assert finding.startswith("weak password hash: backend/auth.py line 23 ")


def test_a_peppered_password_or_one_in_a_function_not_ending_in_password_is_still_reported(tmp_path):
    """A pepper key beside the password does not make the digest a token's, and `password_matches` still says
    password; a token function hashing a one-letter name (the review's own example) is no password."""
    app = _app(tmp_path, {"auth.py": '''
        import hashlib

        SECRET_KEY = "pepper"


        def hash_password(plain):
            return hashlib.sha256((plain + SECRET_KEY).encode()).hexdigest()


        def password_matches(plain, stored):
            return hashlib.sha256(plain.encode()).hexdigest() == stored


        def hash_password_token(t):
            return hashlib.sha256(t.encode()).hexdigest()
        '''})
    [finding] = _weak_password_hashes(app)
    assert finding.startswith("weak password hash: backend/auth.py lines 8, 12 ")
