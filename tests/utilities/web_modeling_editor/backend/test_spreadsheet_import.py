"""Tests for the /csv-to-domain-model endpoint accepting CSV and XLSX uploads.

Regression coverage for https://github.com/BESSER-PEARL/BESSER/issues/501.
"""

import asyncio
import io
import os

import httpx
import pytest
from httpx._transports.asgi import ASGITransport
from openpyxl import Workbook

from besser.utilities.web_modeling_editor.backend.backend import app
from besser.utilities.web_modeling_editor.backend.routers import conversion_router

BASE_URL = "http://testserver"


def _run(coro):
    return asyncio.run(coro)


async def _post_files(url: str, files):
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url=BASE_URL) as ac:
        return await ac.post(url, files=files)


def _make_csv_bytes() -> bytes:
    return b"id,name\n1,Alice\n2,Bob\n"


def _make_xlsx_bytes() -> bytes:
    wb = Workbook()
    ws = wb.active
    ws.append(["id", "name"])
    ws.append([1, "Alice"])
    ws.append([2, "Bob"])
    buffer = io.BytesIO()
    wb.save(buffer)
    return buffer.getvalue()


def test_csv_upload_still_works():
    files = [("files", ("User.csv", _make_csv_bytes(), "text/csv"))]
    resp = _run(_post_files("/besser_api/csv-to-domain-model", files))
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["diagramType"] == "ClassDiagram"


def test_xlsx_upload_is_accepted():
    files = [
        (
            "files",
            (
                "User.xlsx",
                _make_xlsx_bytes(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            ),
        )
    ]
    resp = _run(_post_files("/besser_api/csv-to-domain-model", files))
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["diagramType"] == "ClassDiagram"


def test_unsupported_extension_is_rejected():
    files = [("files", ("User.pdf", b"not a spreadsheet", "application/pdf"))]
    resp = _run(_post_files("/besser_api/csv-to-domain-model", files))
    assert resp.status_code == 415
    assert ".csv" in resp.text and ".xlsx" in resp.text


def test_xlsx_with_bad_magic_bytes_is_rejected():
    files = [("files", ("User.xlsx", b"not a zip archive", "application/octet-stream"))]
    resp = _run(_post_files("/besser_api/csv-to-domain-model", files))
    assert resp.status_code == 400
    assert "XLSX" in resp.text or "Excel" in resp.text


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_spreadsheet_conversion_runs_off_the_request_thread(monkeypatch):
    import threading
    from besser.utilities.web_modeling_editor.backend.routers import conversion_router

    request_thread = threading.get_ident()
    convert = conversion_router.csv_to_domain_model
    workers = []

    def record_thread(*args, **kwargs):
        workers.append(threading.get_ident())
        return convert(*args, **kwargs)

    monkeypatch.setattr(conversion_router, "csv_to_domain_model", record_thread)
    files = [("files", ("User.csv", _make_csv_bytes(), "text/csv"))]
    response = _run(_post_files("/besser_api/csv-to-domain-model", files))
    assert response.status_code == 200
    assert workers and request_thread not in workers


def _import_workbook(cells, rows=(("id", "name"), (1, "Alice"), (2, "Bob"))):
    """Post a workbook with ``rows`` and the extra ``cells`` ({coordinate: value})."""
    wb = Workbook()
    for row in rows:
        wb.active.append(row)
    for coordinate, value in cells.items():
        wb.active[coordinate] = value
    buffer = io.BytesIO()
    wb.save(buffer)
    return _run(_post_files("/besser_api/csv-to-domain-model", [("files", ("User.xlsx", buffer.getvalue()))]))


def _attributes(response):
    assert response.status_code == 200, response.text
    [node] = response.json()["model"]["nodes"]
    return [attribute["name"] for attribute in node["data"]["attributes"]]


@pytest.mark.parametrize("cell, column", [("H50", "H"), ("H2", "H"), ("XFD30", "XFD")])
def test_a_value_in_a_column_without_header_is_named(cell, column):
    """A forgotten cell beside the table answered "Name cannot be empty or whitespace-only."."""
    response = _import_workbook({cell: "note"})
    assert response.status_code == 400
    assert f"Cell {cell} of User.xlsx has a value, but column {column} has no header in row 1" in response.text


def test_a_far_cell_does_not_blow_up_the_file_on_the_server(monkeypatch):
    """A 5 KB workbook with one value in XFD2000 was written out as a 33 MB CSV: every row was padded to
    the last column, and only the upload was limited in size."""
    written = []

    def convert(file_paths):
        written.extend(os.path.getsize(path) for path in file_paths)
        return csv_convert(file_paths)

    csv_convert = conversion_router._convert_spreadsheets
    monkeypatch.setattr(conversion_router, "_convert_spreadsheets", convert)
    assert _attributes(_import_workbook({"A1048576": 3})) == ["id", "name"]
    assert written[0] < 100

    monkeypatch.setattr(conversion_router, "_MAX_XLSX_EMPTY_CELLS", 1000)
    response = _import_workbook({"A1048576": 3})
    assert response.status_code == 400
    assert "too large to import" in response.text and "far to the right of or below" in response.text


def test_the_cells_of_a_full_table_do_not_count_as_far_content(monkeypatch):
    """A workbook of 210,000 rows and 10 filled columns, within the upload limit, was refused with the
    advice to delete content far from the table: filled cells counted like the gaps before a far cell."""
    for name in ("_MAX_XLSX_CELLS", "_MAX_XLSX_EMPTY_CELLS"):
        monkeypatch.setattr(conversion_router, name, 1000, raising=False)
    header = [f"c{i}" for i in range(10)]
    assert _attributes(_import_workbook({}, rows=[header] + [[1] * 10] * 200)) == header


@pytest.mark.parametrize("limit", ["_MAX_XLSX_XML_SIZE", "_MAX_XLSX_CSV_SIZE"])
def test_a_workbook_that_unpacks_to_too_much_is_refused(monkeypatch, limit):
    """A few MB of repeated text are packed into a few KB."""
    monkeypatch.setattr(conversion_router, limit, 100_000, raising=False)
    response = _import_workbook({}, rows=[("id", "name")] + [(i, "x" * 1000) for i in range(3000)])
    assert response.status_code == 400
    assert "User.xlsx is too large to import. Split it into smaller files." in response.text


def test_blank_rows_and_columns_around_a_table_are_left_out():
    response = _import_workbook({}, rows=[(None, None), (None, "id", " ", "name"), (None, 1, None, "Alice"), (None,)])
    assert _attributes(response) == ["id", "name"]
