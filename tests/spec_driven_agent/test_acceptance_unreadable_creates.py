"""The acceptance matrix makes no "no way to create" claim it cannot support.

Pages a server renders from templates (a form posting back to the server) are not
read by the check, so it says once that it did not check them. A page that renders a
shared component whose create posts to a path held in a variable it could not trace
is "could not be resolved", not missing.
"""

from besser.BUML.metamodel.structural import Class, DomainModel, PrimitiveDataType, Property
from besser.spec_driven_agent.validation.acceptance import build_acceptance_matrix, matrix_issues
from besser.spec_driven_agent.validation.user_wording import user_sentence

_STR = PrimitiveDataType("str")


def _model(*names):
    return DomainModel(name="Shop", types={
        Class(name=name, attributes={Property(name="label", type=_STR)}) for name in names})


def _workspace(tmp_path, files):
    for rel, text in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return str(tmp_path)


SERVER_FORM = """\
{% extends "base.html" %}
{% block content %}
<form method="post">{{ csrf_token }}{{ form }}<button type="submit">Save</button></form>
{% endblock %}
"""


def test_server_rendered_pages_are_reported_once_as_not_checked(tmp_path):
    app = _workspace(tmp_path, {
        "app/templates/form.html": SERVER_FORM,
        "app/templates/list.html": "<table>{% for row in rows %}<tr><td>{{ row }}</td></tr>{% endfor %}</table>",
        "app/views.py": "def create(request): ...\n",
    })
    matrix = build_acceptance_matrix(app, _model("Order", "Customer"))
    issues = matrix_issues(matrix)

    assert not [issue for issue in issues if "no frontend" in issue]
    [note] = issues
    assert "did not run" in note
    assert user_sentence(note).startswith("Not run: the check of the app's screens")


def test_a_static_page_without_a_posting_form_is_still_checked(tmp_path):
    app = _workspace(tmp_path, {"site/index.html": "<html><body><h1>Shop</h1></body></html>"})
    issues = matrix_issues(build_acceptance_matrix(app, _model("Order")))
    assert issues and "no frontend create path found" in issues[0]


API = """\
export const api = {
  get: (path) => fetch(path).then((r) => r.json()),
  post: (path, body) => fetch(path, { method: 'POST', body: JSON.stringify(body) }).then((r) => r.json()),
};
"""

# Shared list-and-create screen; the <option> element in its select is ordinary JSX.
RECORD_PAGE = """\
import { useState } from 'react';
import { api } from '../api.js';
export default function RecordPage({ settings }) {
  const { heading, endpoint } = settings;
  const [form, setForm] = useState({});
  async function save(e) { e.preventDefault(); await api.post(endpoint, form); }
  return <form onSubmit={save}><h1>{heading}</h1>
    <select onChange={(e) => setForm({ kind: e.target.value })}><option value="">--</option></select>
    <button>Save</button></form>;
}
"""

ORDER_PAGE = """\
import RecordPage from '../components/RecordPage.jsx';
const settings = { heading: 'Order', endpoint: '/order/' };
export default function OrderPage() { return <RecordPage settings={settings} />; }
"""

CUSTOMER_PAGE = """\
export default function CustomerPage() { return <p>Customer list</p>; }
"""


def test_a_create_through_an_untraced_shared_component_is_unresolved_not_missing(tmp_path):
    app = _workspace(tmp_path, {
        "frontend/src/api.js": API,
        "frontend/src/components/RecordPage.jsx": RECORD_PAGE,
        "frontend/src/pages/OrderPage.jsx": ORDER_PAGE,
        "frontend/src/pages/CustomerPage.jsx": CUSTOMER_PAGE,
    })
    matrix = build_acceptance_matrix(app, _model("Order", "Customer", "Option"))
    issues = matrix_issues(matrix)

    order = next(issue for issue in issues if "entity Order " in issue)
    assert "not resolved" in order
    assert "could not be resolved" in user_sentence(order)
    # A page that renders no such component keeps its finding.
    customer = next(issue for issue in issues if "entity Customer " in issue)
    assert user_sentence(customer) == "The user interface offers no way to create a Customer."
