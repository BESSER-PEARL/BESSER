"""The model that the image import page of the docs shows, as a backend."""
import runpy
from pathlib import Path

MODEL = Path(__file__).resolve().parents[2] / "BUML/notations/image_to_buml/buml/buml_model_from_image.py"


def test_the_model_from_the_image_loads_and_stores_a_record_of_each_class(run_generated_backend):
    """Both ends of its associations had one name, which the metamodel refuses."""
    model = runpy.run_path(str(MODEL))["domain_model"]

    stored = run_generated_backend(model, """
        def store(path, **values):
            response = client.post(path, json=values)
            assert response.status_code == 200, response.text
            return response.json()[path.strip("/")]["id"]

        library = store("/library/", name="City library", address="Main street 1")
        author = store("/author/", name="Mary Shelley", email="mary@example.org")
        book = store("/book/", title="Frankenstein", pages=280, release="1818-01-01", Library=library, Author=[author])
        print(json.dumps(client.get(f"/book/{book}/").json()))
    """)

    assert stored["book"]["title"] == "Frankenstein" and stored["book"]["release"] == "1818-01-01"
    assert stored["book"]["Library_id"] == 1 and len(stored["author_ids"]) == 1
