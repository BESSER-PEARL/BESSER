"""A pytest plugin for ``benchmark_crm``: a test that needs the ``ui`` fixture is reported as not run, unless the
driver served the frontend for it.

The ``ui`` fixture of the internal benchmark's acceptance tests needs a served frontend and a browser. The CRM
chain serves them only with ``--score-ui``, and then sets ``SCORE_UI_ENV``; otherwise, or when setting them up
failed, every such test is skipped with the reason in ``UI_NOT_RUN_ENV`` (or the default). Loaded with ``-p`` in
the scoring child.
"""

import os

import pytest

NOT_RUN = "not run: "
SCORE_UI_ENV = "BESSER_CRM_SCORE_UI"
UI_NOT_RUN_ENV = "BESSER_CRM_UI_NOT_RUN"
UI_REASON = NOT_RUN + "it needs the frontend served and a browser; the CRM chain serves them only with --score-ui"


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    """After the benchmark's own hook, so a test already skipped (an intent not played yet) keeps its reason."""
    if os.environ.get(SCORE_UI_ENV) == "1":
        return
    reason = NOT_RUN + os.environ[UI_NOT_RUN_ENV] if os.environ.get(UI_NOT_RUN_ENV) else UI_REASON
    for item in items:
        if "ui" in getattr(item, "fixturenames", ()) and next(item.iter_markers("skip"), None) is None:
            item.add_marker(pytest.mark.skip(reason=reason))
