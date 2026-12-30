"""The pages of an app that people sign in on: those with a login component (``LoginComponent``)."""
import logging
from typing import Any, Dict, List

from besser.BUML.metamodel.gui import GUIModel
from besser.BUML.metamodel.gui.dashboard import login_components, login_providers

logger = logging.getLogger(__name__)

SIGN_IN_TITLE = "Sign in"
"""The heading of a login component that has none of its own."""

NO_BACKEND = "Nobody can sign in here: this app was generated without its backend. Generate the full web app instead."
"""What a login component shows in an app whose pages were generated alone."""


def holds_login(node: Dict[str, Any]) -> bool:
    return node.get("type") == "login" or any(map(holds_login, node.get("children") or ()))


def login_context(gui_model: GUIModel, pages: List[Dict[str, Any]], main_page_id: str, accounts: bool) -> Dict[str, Any]:
    """What the templates in ``src/accounts`` need to know, from the serialized pages of the app.

    ``has_login``: a page has a login component, and there is a backend to sign in to. ``login_pages``: the routes of
    the pages with one, which are open to everybody; the first is where anybody signed out is sent. ``start_page``:
    the route the app opens on. ``next_page``: where a login page leads whoever is signed in. ``login_providers``: the
    providers the components offer. ``login_password``: whether one of them asks for a user name and a password at once.
    """
    with_login = [page for page in pages if any(map(holds_login, page["components"]))]
    if with_login and not accounts:
        logger.warning("The login component does nothing in this app, and says so: it needs the backend with accounts "
                       "that the full web app has.")
    # The page of one record shows nothing without that record, which only somebody signed in may see
    login_pages = sorted((page for page in with_login if "record_class" not in page),
                         key=lambda page: page["id"] != main_page_id)
    if with_login and accounts and not login_pages:
        logger.warning("The login component is only on the page of one record, which nobody sees before signing in: "
                       "people sign in on the app's own screen. Put the component on a page without a record.")
    start = next((page for page in pages if page["id"] == main_page_id), None)
    others = [page for page in (start, *pages) if page and "record_class" not in page and page not in login_pages]
    return {
        "has_login": bool(with_login) and accounts,
        "login_providers": login_providers(gui_model) if accounts else [],
        "login_password": any(component.password for component in login_components(gui_model)),
        "login_pages": [page["route_path"] for page in login_pages] if accounts else [],
        "start_page": start["route_path"] if start else "/",
        "next_page": {"path": others[0]["route_path"], "name": others[0]["name"]} if others else None,
    }
