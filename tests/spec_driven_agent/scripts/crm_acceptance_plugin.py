"""A pytest plugin for ``benchmark_crm``: a test that needs the ``ui`` fixture is reported as not run.

The CRM chain scores a run by serving its backend only; the ``ui`` fixture of the internal benchmark's
acceptance tests needs a served frontend and a browser. Loaded with ``-p`` in the scoring child.
"""

import pytest

NOT_RUN = "not run: "
UI_REASON = NOT_RUN + "it needs the frontend served and a browser; the CRM chain serves only the backend"


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    """After the benchmark's own hook, so a test already skipped (an intent not played yet) keeps its reason."""
    for item in items:
        if "ui" in getattr(item, "fixturenames", ()) and next(item.iter_markers("skip"), None) is None:
            item.add_marker(pytest.mark.skip(reason=UI_REASON))
