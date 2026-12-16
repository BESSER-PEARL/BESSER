"""The generated API allows any origin, so it must not allow credentials.

``allow_origins=["*"]`` with ``allow_credentials=True`` makes Starlette echo the caller's
origin and send ``Access-Control-Allow-Credentials: true``: any web site could then call the
API with the user's cookies. The generated frontend sends no cookies, so it needs neither.
"""


def test_any_origin_is_allowed_without_credentials(run_generated_backend, library_book_author_model):
    result = run_generated_backend(library_book_author_model, """
        origin = {"Origin": "https://elsewhere.example"}
        simple = client.get("/", headers=origin, cookies={"session": "s"})
        preflight = client.options("/", headers={**origin, "Access-Control-Request-Method": "POST"})
        print(json.dumps({
            "simple": dict(simple.headers), "preflight": dict(preflight.headers),
        }))
    """)

    for response in result.values():
        assert response["access-control-allow-origin"] == "*"
        assert "access-control-allow-credentials" not in response
