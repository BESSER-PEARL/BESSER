"""A small OpenID provider for the tests: discovery, authorization, token and signing keys.

It signs in ``person`` at once, without asking, and is strict where a provider is: a code is good once, for the
client, redirect address and PKCE challenge it was made for. What a test changes in an answer is on the server object.
"""
import base64
import hashlib
import json
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlencode, urlsplit

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa

CLIENT_ID, CLIENT_SECRET = "the-client-id", "the-client-secret"


def _key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


class OpenIdServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int = 0):
        super().__init__(("127.0.0.1", port), _Handler)
        self.address = f"http://localhost:{self.server_address[1]}"
        self.key, self.other_key = _key(), _key()
        self.codes, self.asked, self.tokens = {}, [], []
        self.reset()

    def reset(self):
        self.issuer = self.address  # what discovery and the tokens name; a text with {tenantid} as at Microsoft
        self.person = {"sub": "1", "email": "bob@example.org", "email_verified": True}
        self.claims = {}  # laid over those of the ID token
        self.error = None  # what the authorization endpoint answers instead of a code
        self.key_issuer = None
        self.sign = lambda claims: jwt.encode(claims, self.key, algorithm="RS256", headers={"kid": "k1"})

    def __enter__(self):
        threading.Thread(target=self.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *_):
        self.shutdown()
        self.server_close()

    def authorize(self, asked: dict) -> str:
        self.asked.append(asked)
        if self.error:
            return asked["redirect_uri"] + "?" + urlencode({"error": self.error, "state": asked["state"]})
        code = secrets.token_urlsafe(16)
        self.codes[code] = asked
        return asked["redirect_uri"] + "?" + urlencode({"code": code, "state": asked["state"]})

    def token(self, sent: dict):
        asked = self.codes.pop(sent.get("code"), None)
        challenge = base64.urlsafe_b64encode(hashlib.sha256(sent.get("code_verifier", "").encode()).digest())
        if (sent.get("client_id"), sent.get("client_secret")) != (CLIENT_ID, CLIENT_SECRET):
            return 401, {"error": "invalid_client", "error_description": f"wrong secret {sent.get('client_secret')}"}
        if (asked is None or asked["redirect_uri"] != sent.get("redirect_uri")
                or sent["grant_type"] != "authorization_code" or asked["code_challenge_method"] != "S256"
                or asked["code_challenge"] != challenge.rstrip(b"=").decode()):
            return 400, {"error": "invalid_grant"}
        now = int(time.time())
        claims = {"iss": self.issuer, "aud": asked["client_id"], "iat": now, "exp": now + 3600,
                  "nonce": asked["nonce"], **self.person, **self.claims}
        token = self.sign({name: value for name, value in claims.items() if value is not None})
        access_token = "access-" + secrets.token_urlsafe(16)
        self.tokens += [token, access_token]
        return 200, {"id_token": token, "access_token": access_token, "token_type": "Bearer", "expires_in": 3600}


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def _json(self, status, body):
        body = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path, query = urlsplit(self.path).path, parse_qs(urlsplit(self.path).query)
        address = self.server.address
        if path == "/.well-known/openid-configuration":
            self._json(200, {"issuer": self.server.issuer, "authorization_endpoint": f"{address}/authorize",
                             "token_endpoint": f"{address}/token", "jwks_uri": f"{address}/keys"})
        elif path == "/keys":
            key = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(self.server.key.public_key()))
            named = {"issuer": self.server.key_issuer} if self.server.key_issuer else {}
            self._json(200, {"keys": [{**key, "kid": "k1", "use": "sig", "alg": "RS256", **named}]})
        elif path == "/authorize":
            self.send_response(302)
            self.send_header("Location", self.server.authorize({name: values[0] for name, values in query.items()}))
            self.end_headers()
        else:
            self._json(404, {})

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"])).decode()
        self._json(*self.server.token({name: values[0] for name, values in parse_qs(body).items()}))
