Backend example
==================

The :doc:`../generators/backend` turns the :doc:`library model <library_example>` into an API with a database. This page starts
it and creates a book in it.

Generate and start it
---------------------

The script of the :doc:`library example <library_example>` writes the backend to ``output_backend``. Install its packages and
start it:

.. code-block:: console

   cd output_backend
   pip install -r requirements.txt
   python main_api.py

Open ``http://localhost:8000/docs``: it lists the routes of ``Library``, ``Book`` and ``Author``, and you can try each one there.
The first start creates the database, the file ``data/Library_model.db``.

Create a library, an author and a book
--------------------------------------

In the model, a book is in one library and has at least one author, so these two come first. In another terminal:

.. code-block:: console

   curl -X POST http://localhost:8000/library/ -H "Content-Type: application/json" \
        -d '{"name": "City Library", "address": "1 Main Street"}'
   curl -X POST http://localhost:8000/author/ -H "Content-Type: application/json" \
        -d '{"name": "Frank Herbert", "email": "frank@example.org"}'
   curl -X POST http://localhost:8000/book/ -H "Content-Type: application/json" \
        -d '{"title": "Dune", "pages": 412, "release": "1965-08-01", "locatedIn": 1, "writtenBy": [1]}'

The last one answers with the stored book and the ids of its authors:

.. code-block:: json

   {"book": {"title": "Dune", "pages": 412, "locatedIn_id": 1, "release": "1965-08-01", "id": 1}, "writtenBy": [1], "author_ids": [1]}

The rules of the model hold. A book without an author (``"writtenBy": []``) is refused with *At least 1 Author(s) required*, and
the library cannot be deleted while a book is in it: *Cannot delete Library 1: Book 1 requires at least 1 locatedIn*.

Where it comes from
-------------------

Each class has its routes in a file of its own, such as ``routers/book.py``, its table in ``sql_alchemy.py`` and the check of what
a client sends in ``pydantic_classes.py``:

.. code-block:: python
   :caption: output_backend/sql_alchemy.py

   class Book(Base):
       __tablename__ = "book"
       id: Mapped_[int] = mapped_column(primary_key=True)
       title: Mapped_[str] = mapped_column(Text_().with_variant(String_(4000), "oracle"))
       pages: Mapped_[int] = mapped_column(Integer_)
       release: Mapped_[dt_date] = mapped_column(Date_)
       locatedIn_id: Mapped_[int] = mapped_column(ForeignKey_("library.id"), index=True)

.. code-block:: python
   :caption: output_backend/pydantic_classes.py

   class BookCreate(BaseModel):
       pages: int
       release: date
       title: str
       writtenBy: List[int]  # N:M Relationship
       locatedIn: int  # N:1 Relationship (mandatory)

:doc:`../generators/backend` explains every file and route, and how to add your own code.
