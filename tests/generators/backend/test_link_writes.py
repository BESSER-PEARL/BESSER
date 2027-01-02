"""Every way to add or remove a many-to-many link in an own route counts for the records on both sides: their computed
values, and their functions ``check_X`` and ``after_change_X``."""
import json

import pytest

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, Class, Constraint, DomainModel, IntegerType, Multiplicity, Property, StringType,
)

# One way each, on the links (mix, song) 1-1, 1-2 and 2-2. The functions of an app run by their name; these do not.
WAYS = {
    "remove": "mix(1).songs.remove(song(1))",
    "remove from the other side": "song(2).mixes.remove(mix(1))",
    "a new list": "mix(1).songs = [song(2), song(3)]",
    "a new list from the other side": "song(2).mixes = [mix(3)]",
    "an empty list": "mix(1).songs = []",
    "an empty list from the other side": "song(2).mixes = []",
    "append": "mix(3).songs.append(song(3))",
    "append from the other side": "song(3).mixes.append(mix(3))",
    "clear, then store, then add": "mix(1).songs.clear(); db.flush(); mix(1).songs.append(song(3))",
    "new records": "db.add(m.Mix(name='new', songs=[song(1), m.Song(secs=5)]))",
    "a new record from the other side": "db.add(m.Song(secs=5, mixes=[mix(1), mix(2)]))",
    "delete": "db.delete(mix(1))",
    "an empty list, then delete": "one = mix(1); one.songs = []; db.delete(one)",
    "an empty list, then delete, from the other side": "one = song(2); one.mixes = []; db.delete(one)",
    "insert one row": "db.execute(insert(link).values(mixes=3, songs=3))",
    "insert one row, by parameters": "db.execute(insert(link), {'mixes': 3, 'songs': 3})",
    "insert a parameter list": "db.execute(insert(link), [{'mixes': 3, 'songs': 3}, {'mixes': 3, 'songs': 1}])",
    "insert one value and a parameter list": "db.execute(insert(link).values(mixes=3), [{'songs': 3}, {'songs': 1}])",
    "insert several rows": "db.execute(insert(link).values([{'mixes': 3, 'songs': 3}, {'mixes': 3, 'songs': 1}]))",
    "insert tuples": "db.execute(insert(link).values([(3, 3), (3, 1)]))",
    "insert from a whole table": "db.execute(insert(link).from_select(['mixes', 'songs'], select(m.Mix.id, literal(4))))",
    "insert from_select": "db.execute(insert(link).from_select(['mixes', 'songs'], select(m.Mix.id, m.Song.id)"
                          ".where(m.Mix.id == bindparam('songs', 3), m.Song.id > bindparam('mixes', 2))))",
    "insert with names of its own": "db.execute(insert(link).values(mixes=bindparam('a'), songs=bindparam('b')), "
                                    "[{'a': 3, 'b': 3}, {'a': 3, 'b': 1}])",
    "insert a computed key": "db.execute(insert(link).values(mixes=select(func.max(m.Mix.id)).scalar_subquery(), songs=1))",
    "insert or leave": "db.execute(sqlite_insert(link).values(mixes=1, songs=3).on_conflict_do_nothing())",
    "insert or change": "db.execute(sqlite_insert(link).values(mixes=1, songs=1).on_conflict_do_update("
                        "index_elements=['mixes', 'songs'], set_={'songs': 4}))",
    "insert returning": "assert db.execute(insert(link).values([{'mixes': 3, 'songs': 3}, {'mixes': 3, 'songs': 1}])"
                        ".returning(link.c.songs)).scalars().all() == [3, 1]",
    "delete one row": "db.execute(delete(link).where(link.c.mixes == 1, link.c.songs == 2))",
    "delete a parameter list": "db.execute(delete(link).where(link.c.songs == bindparam('gone')), [{'gone': 1}, {'gone': 2}])",
    "delete all rows": "db.execute(delete(link))",
    "delete by a query": "db.query(link).filter(link.c.songs == 2).delete()",
    "delete by another table": "db.execute(delete(link).where(exists().where(m.Song.id == link.c.songs, m.Song.secs > 15)))",
    "update": "db.execute(update(link).where(link.c.songs == 2).values(songs=3))",
    "update the other side": "db.execute(update(link).where(link.c.songs == 2, link.c.mixes == 1).values(mixes=3))",
    "update a parameter list": "db.execute(update(link).where(link.c.songs == bindparam('old')).values(songs=bindparam('new')),"
                               " [{'old': 1, 'new': 3}, {'old': 2, 'new': 4}])",
    "two statements": "db.execute(update(link).values(songs=link.c.songs + 2)); "
                      "db.execute(insert(link).values(mixes=3, songs=1))",
    "a savepoint that is rolled back": "mix(1).songs.remove(song(1)); db.begin_nested().rollback()",
    "a savepoint that is kept": "nested = db.begin_nested(); db.execute(insert(link).values([(3, 3), (3, 1)])); nested.commit()",
    "nothing": "db.execute(update(link).where(link.c.songs == 99).values(songs=1))",
}
EXTENSIONS = """
from fastapi import Depends
from sqlalchemy import bindparam, delete, exists, func, insert, literal, select, text, update
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
import sql_alchemy as m
from database import get_db

link = m.Mix.__mapper__.relationships["songs"].secondary
WAYS = %s
ran = []


def setup(app):
    @app.post("/do/{way}/")
    def do(way: str, db=Depends(get_db)):
        kept = []  # a record that nobody holds loses its changes
        def get(cls, key):
            kept.append(db.get(cls, key))
            return kept[-1]
        exec(WAYS[way], {**globals(), "db": db, "mix": lambda key: get(m.Mix, key), "song": lambda key: get(m.Song, key)})
        db.commit()
        return "done"
""" % json.dumps(WAYS)
FUNCTIONS = "".join(f"""

def {kind}_{cls}(record, db):
    ran.append(["{kind}", "{cls}", record.id])
""" for kind in ("check", "after_change") for cls in ("Mix", "Song"))
RULES = {"Mix": "self.length = self.songs.secs->sum()", "Song": "self.lists = self.mixes->size()"}

SCRIPT = """
import extensions
from sqlalchemy import event, text
from database import SessionLocal

engine = SessionLocal.kw["bind"]
statements, found = [], {}
event.listen(engine, "before_cursor_execute", lambda c, cursor, sql, *rest: statements.append(" ".join(sql.split())))
table = extensions.link.name
for way in extensions.WAYS:
    with engine.begin() as database:
        for sql in (f"DELETE FROM {table}", "DELETE FROM mix", "DELETE FROM song",
                    "INSERT INTO mix (id, name, length) VALUES (1, 'a', 30), (2, 'b', 20), (3, 'c', 0)",
                    "INSERT INTO song (id, secs, lists) VALUES (1, 10, 1), (2, 20, 2), (3, 30, 0), (4, 40, 0)",
                    f"INSERT INTO {table} (mixes, songs) VALUES (1, 1), (1, 2), (2, 2)"):
            database.execute(text(sql))
    extensions.ran.clear()
    statements.clear()
    status = client.post(f"/do/{way}/").status_code
    whole = sum(sql.startswith("SELECT") and f"FROM {table}" in sql and "WHERE" not in sql for sql in statements)
    with engine.connect() as database:
        rows = lambda sql: [list(row) for row in database.execute(text(sql))]
        found[way] = {
            "status": status, "whole": whole, "ran": extensions.ran[:], "links": rows(f"SELECT mixes, songs FROM {table}"),
            "stored": [rows("SELECT id, length FROM mix ORDER BY id"), rows("SELECT id, lists FROM song ORDER BY id")],
            "fresh": [rows(f"SELECT id, (SELECT coalesce(sum(secs), 0) FROM song s JOIN {table} l ON l.songs = s.id "
                           "WHERE l.mixes = mix.id) FROM mix ORDER BY id"),
                      rows(f"SELECT id, (SELECT count(*) FROM {table} l WHERE l.songs = song.id) FROM song ORDER BY id")]}
print(json.dumps(found))
"""


def _model(rules=(), **more) -> DomainModel:
    mix = Class("Mix", {Property("name", StringType), Property("length", IntegerType, is_derived=True)})
    song = Class("Song", {Property("secs", IntegerType), Property("lists", IntegerType, is_derived=True),
                          *(Property(name, type_, is_optional=True) for name, type_ in more.items())})
    classes = {"Mix": mix, "Song": song}
    return DomainModel("Music", types={mix, song}, associations={BinaryAssociation("marks", {
        Property("mixes", mix, multiplicity=Multiplicity(0, "*")),
        Property("songs", song, multiplicity=Multiplicity(0, "*"))})}, constraints={
            Constraint(name, classes[name], f"context {name} inv {name}: {RULES[name]}", "OCL") for name in rules})


@pytest.fixture
def run(run_generated_backend, tmp_path):
    def run_with(model, extensions, script=SCRIPT):
        (tmp_path / "extensions.py").write_text(extensions, encoding="utf-8")
        return run_generated_backend(model, script)
    return run_with


def _functions_of(links, kept) -> set:
    """What has to run for the links that came and went, for the records that are still there."""
    changed = {tuple(row) for row in links} ^ {(1, 1), (1, 2), (2, 2)}
    return {(kind, cls, row[side]) for row in changed for kind in ("check", "after_change")
            for side, cls in enumerate(("Mix", "Song")) if row[side] in kept[side]}


def test_every_way_to_write_a_link_counts_for_both_sides(run):
    before = run(_model(), EXTENSIONS)
    assert {way for way, found in before.items() if found["status"] != 200} == set()

    for rules, functions in ((RULES, FUNCTIONS), (RULES, ""), ((), FUNCTIONS)):
        after = run(_model(rules), EXTENSIONS + functions)
        wrong = {}
        for way, found in after.items():
            kept = [{row[0] for row in rows} for rows in found["stored"]]
            missing = _functions_of(found["links"], kept) - {tuple(one) for one in found["ran"]} if functions else set()
            if (found["status"], sorted(found["links"])) != (200, sorted(before[way]["links"])) or missing or (
                    rules and found["stored"] != found["fresh"]):
                wrong[way] = (found, missing)
        assert wrong == {}
        # Only a statement whose rows cannot be read from it compares the table before and after.
        assert {way for way, found in after.items() if found["whole"]} == {
            way for way in WAYS if way.startswith(("update", "insert")) and way not in (
                "insert one row", "insert one row, by parameters", "insert a parameter list",
                "insert one value and a parameter list")} | {"two statements", "nothing", "delete all rows",
                                                               "a savepoint that is kept"}
        assert after["nothing"]["ran"] == []


def test_a_link_that_only_one_class_knows_counts_for_both_sides(run):
    """The attribute ``mixes`` of a song hides that end of the link: a song has no list of its mixes."""
    found = run(_model(mixes=IntegerType), EXTENSIONS + FUNCTIONS)

    for way in ("remove", "a new list", "append", "insert one row", "insert several rows", "delete one row", "update"):
        assert found[way]["status"] == 200, way
        assert _functions_of(found[way]["links"], [{1, 2, 3}, {1, 2, 3, 4}]) <= {tuple(one) for one in found[way]["ran"]}, way


def test_the_links_of_a_class_to_itself_and_of_an_association_class(run):
    person = Class("Person", {Property("name", StringType), Property("fans", IntegerType, is_derived=True)})
    course = Class("Course", {Property("credits", IntegerType), Property("taken", IntegerType, is_derived=True)})
    likes, attends = (BinaryAssociation(name, {Property(near, one, multiplicity=Multiplicity(0, "*")),
                                               Property(far, other, multiplicity=Multiplicity(0, "*"))})
                      for name, near, one, far, other in (("likes", "likers", person, "liked", person),
                                                          ("attends", "people", person, "courses", course)))
    enrollment = AssociationClass("Enrollment", {Property("grade", IntegerType)}, attends)
    rules = {person: "self.fans = self.likers->size()", course: "self.taken = self.people->size()"}
    found = run(DomainModel("School", types={person, course, enrollment}, associations={likes, attends}, constraints={
        Constraint(cls.name, cls, f"context {cls.name} inv {cls.name}: {rule}", "OCL") for cls, rule in rules.items()}), """
def check_Person(person, db):
    ran.append(person.id)


ran = []
""", """
        import extensions
        import sql_alchemy as m
        from database import SessionLocal
        from sqlalchemy import insert, select, update
        link, rows = m.Person.__mapper__.relationships["liked"].secondary, m.Enrollment.__table__
        for name in "abc":
            client.post("/person/", json={"name": name})
        for credits in (1, 2):
            client.post("/course/", json={"credits": credits})
        found = []
        def step(write):
            extensions.ran.clear()
            with SessionLocal() as db:
                write(db)
                db.commit()
                found.append([list(db.scalars(select(m.Person.fans).order_by(m.Person.id))),
                              list(db.scalars(select(m.Course.taken).order_by(m.Course.id))), sorted(set(extensions.ran))])
        def likes(db):
            first, second = db.get(m.Person, 1), db.get(m.Person, 2)
            first.liked = [second, first]
        step(likes)
        step(lambda db: db.execute(insert(link).values([{"likers": 3, "liked": 1}, {"likers": 3, "liked": 2}])))
        step(lambda db: setattr(db.get(m.Person, 2), "likers", []))
        step(lambda db: db.execute(update(link).where(link.c.likers == 1).values(liked=3)))
        step(lambda db: db.execute(insert(rows).values([{"people_id": 1, "courses_id": 1, "grade": 1},
                                                        {"people_id": 2, "courses_id": 1, "grade": 1}])))
        step(lambda db: db.execute(insert(rows), [{"people_id": 3, "courses_id": 2, "grade": 1}]))
        step(lambda db: db.execute(update(rows).where(rows.c.people_id == 2).values(courses_id=2)))
        print(json.dumps(found))
""")

    assert found == [
        [[1, 1, 0], [0, 0], [1, 2]], [[2, 2, 0], [0, 0], [1, 2, 3]], [[2, 0, 0], [0, 0], [1, 2, 3]],
        [[1, 0, 1], [0, 0], [1, 3]], [[1, 0, 1], [2, 0], [1, 2]], [[1, 0, 1], [2, 1], [3]], [[1, 0, 1], [1, 2], [2]]]


def test_a_rollback_forgets_also_what_a_savepoint_kept(run):
    found = run(_model(RULES), EXTENSIONS + FUNCTIONS, """
        import extensions
        import sql_alchemy as m
        from database import SessionLocal
        client.post("/song/", json={"secs": 5})
        client.post("/mix/", json={"name": "a", "songs": [1]})
        with SessionLocal() as db:
            db.get(m.Song, 1).mixes = []
            db.begin_nested()
            db.rollback()
            left = list(db.info)
            extensions.ran.clear()
            db.commit()
        print(json.dumps([left, extensions.ran, client.get("/mix/").json()[0]["length"]]))
    """)

    assert found == [[], [], 5]
