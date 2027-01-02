"""Every route changes and answers the links of the record it addresses, and of no other.

An association stores the key of the class it is with. Below a class with its own identifier the routes use another
key, the ``id``: ``/manager/2/tasks/`` answered the tasks of the Employee with badge 2. In these models the id of one
record is the badge of the other, so a route that compares the wrong key reaches the wrong record.
"""
import pytest

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, Class, DomainModel, Generalization, IntegerType, Method,
    MethodImplementationType, Multiplicity, Parameter, Property, StringType,
)

ONE, MANY = Multiplicity(0, 1), Multiplicity(0, "*")


def _staff(shape: str) -> DomainModel:
    """Root <|- Employee (badge) <|- Manager <|- Director, with every kind of association on Employee."""
    root = Class("Person", is_abstract=shape != "table", attributes={Property("name", StringType)})
    if shape == "keyed union":
        root.attributes = {Property("name", StringType), Property("code", IntegerType, is_id=True)}
    employee = Class("Employee", attributes={Property("badge", IntegerType, is_id=True)})
    manager = Class("Manager", attributes={Property("level", StringType)})
    director = Class("Director", attributes={Property("unit", StringType)})
    employee.add_method(Method(
        "meet", parameters=[Parameter("who", manager)], implementation_type=MethodImplementationType.CODE,
        code="def meet(self, who):\n    return ' '.join([self.name, who.name, *(task.label for task in self.tasks)])"))
    others = {name: Class(name, attributes={Property("label", StringType)})
              for name in ("Task", "Job", "Gear", "Card", "Locker")}

    def linked(name, end, other_end, other, multiplicity, other_multiplicity):
        return BinaryAssociation(name, ends={Property(end, employee, multiplicity=multiplicity),
                                             Property(other_end, other, multiplicity=other_multiplicity)})

    associations = {
        linked("assigned", "assignee", "tasks", others["Task"], ONE, MANY),
        linked("helped", "helpers", "jobs", others["Job"], MANY, MANY),
        linked("carried", "holder", "card", others["Card"], ONE, ONE),
        linked("stored", "user", "locker", others["Locker"], ONE, ONE),
        linked("led", "leader", "team", employee, ONE, MANY),
        linked("paired", "mentor", "trainee", employee, ONE, ONE),
        linked("known", "knows", "known_by", employee, MANY, MANY),
    }
    lent = linked("lent", "borrowers", "gear", others["Gear"], MANY, MANY)
    loan = AssociationClass("Loan", attributes={Property("note", StringType)}, association=lent)
    return DomainModel("Staff", types={root, employee, manager, director, loan, *others.values()},
                       associations=associations | {lent},
                       generalizations={Generalization(root, employee), Generalization(employee, manager),
                                        Generalization(manager, director)})


# Everything is seeded anew before each call. `mine` is the addressed record and `other` the one it can be taken for:
# both have one link of every kind, `other` also links the Job and the Gear of `mine`, and the third record of each
# class is free.
SCRIPT = """
import sql_alchemy as orm
from database import SessionLocal
from sqlalchemy import inspect

engine = SessionLocal.kw["bind"]
OTHERS = ("Task", "Job", "Gear", "Card", "Locker")

def seed():
    orm.Base.metadata.drop_all(engine)
    orm.Base.metadata.create_all(engine)
    with SessionLocal() as session:
        keyed = "code" in inspect(orm.Employee).columns
        def staff(number, badge, name, **links):
            key = {"code": number} if keyed else {"id": number}
            record = orm.Director(**key, badge=badge, name=name, level="l", unit="u", **links)
            session.add(record)
            session.flush()
            return record
        jobs, gear = [], []
        for index, (name, number, badge) in enumerate([("mine", 2, 3), ("other", 3, 2)], 1):
            # Those of `mine` have the same id and badge: 53 and 63
            aide, pupil = staff(number + 51, badge + 50, name + " aide"), staff(number + 61, badge + 60, name + " pupil")
            things = {cls: getattr(orm, cls)(id=index, label=name) for cls in OTHERS}
            jobs.append(things["Job"])
            gear.append(things["Gear"])
            record = staff(number, badge, name, tasks=[things["Task"]], jobs=list(jobs), card=things["Card"],
                           locker=things["Locker"], team=[aide], trainee=pupil, known_by=[pupil])
            session.add_all(things.values())
            session.flush()
            session.add_all(orm.Loan(gear=item, borrowers=record, note=name) for item in gear)
        session.add_all(getattr(orm, cls)(id=3, label="free") for cls in OTHERS)
        session.commit()

def links(name):
    '''The record, and the label or badge at the other end of each of its links.'''
    with SessionLocal() as session:
        record = session.query(orm.Director).filter_by(name=name).one_or_none()
        if record is None:
            return None
        ends = {end: getattr(record, end) for end in
                ("tasks", "jobs", "card", "locker", "team", "trainee", "known_by", "leader", "mentor", "knows")}
        found = {end: sorted(getattr(item, "label", None) or item.name for item in
                             (value if isinstance(value, list) else [value] if value else []))
                 for end, value in ends.items()}
        found["gear"] = sorted(loan.gear.label for loan in session.query(orm.Loan) if loan.borrowers is record)
        found["columns"] = [record.name, record.badge, record.level, record.unit]
        return found

ROUTES = [(method, path) for path, operations in main_api.app.openapi()["paths"].items() for method in operations]
wrong, called = [], 0
seed()
before = links("mine"), links("other")
for method, path in ROUTES:
    parts = path.strip("/").split("/")
    cls = parts[0]
    if (cls, parts[1:], method) in [(name, ["bulk"], "delete") for name in KEYS]:
        seed()
        answer = client.request("DELETE", path, json=[KEYS[cls]])
        called += 1
        if answer.status_code != 200 or links("mine") is not None or links("other") != before[1]:
            wrong.append([method, path, answer.status_code, answer.text[:200]])
        continue
    if cls not in KEYS or len(parts) < 2 or not parts[1].startswith("{"):
        continue
    if cls == "person" and len(parts) > 2:
        continue
    seed()
    if parts[2:3] == ["methods"]:
        answer = client.post(f"/{cls}/{KEYS[cls]}/methods/{parts[3]}/", json={"params": {"who": KEYS["manager"]}})
        called += 1
        if answer.status_code != 200 or answer.json()["result"] != "mine mine mine":
            wrong.append([method, path, answer.status_code, answer.text[:200]])
        continue
    adds = method == "post"
    target = {"knows": 53, "known_by": 53 if adds else 63}.get(parts[2] if len(parts) > 2 else "", 3 if adds else 1)
    url = "/".join(["", cls, str(KEYS[cls]), *parts[2:3], *([str(target)] if len(parts) > 3 else [])]) + "/"
    options = {}
    if method == "put":
        options["json"] = {"name": "mine", "code": 2, "badge": 3, "level": "l", "unit": "u",
                           "tasks": [1, 3], "jobs": [1, 3], "gear": [{"target": 1, "note": "n"}, {"target": 3, "note": "n"}],
                           "team": [53], "trainee": 63, "known_by": [63], "card": 1, "locker": 1}
    elif adds:
        options["json"] = {"note": "n"}
    answer = client.request(method.upper(), url, **options)
    called += 1
    if answer.status_code != 200 and not (parts[2:3] == ["knows"] and method == "delete"):
        wrong.append([method, url, answer.status_code, answer.text[:200]])
    if links("other") != before[1]:
        wrong.append([method, url, "changed the other record", links("other")])
    if method == "get" and len(parts) == 3:
        records = answer.json()[parts[2]]
        found = sorted(record.get("label") or record["name"] for record in records)
        if found != before[0][parts[2]]:
            wrong.append([method, url, "answered", found])
    if method == "get" and len(parts) == 2 and cls != "person":
        ids = {name: value for name, value in answer.json().items() if name.endswith("_ids")}
        if ids["tasks_ids"] != [1] or ids["gear_ids"] != [1] or ids["job_ids"] != [1] or ids["team_ids"] != [53]:
            wrong.append([method, url, "answered", ids])
    if method == "put" and cls != "person":
        now = links("mine")
        if now["tasks"] != ["free", "mine"] or now["jobs"] != ["free", "mine"] or now["gear"] != ["free", "mine"]:
            wrong.append([method, url, "stored", now])

for cls in ("employee", "manager", "director"):
    seed()
    body = {"name": "new", "code": 90, "badge": 91, "level": "l", "unit": "u", "tasks": [3], "jobs": [3],
            "gear": [{"target": 3, "note": "n"}], "team": [53], "mentor": 53, "known_by": [53]}
    answer = client.post("/%s/" % cls, json=body)
    with SessionLocal() as session:
        new = session.query(orm.Employee).filter_by(name="new").one_or_none()
        found = new and [len(new.tasks), len(new.jobs), len(new.team), len(new.known_by), new.mentor is not None,
                 session.query(orm.Loan).filter_by(borrowers=new).count()]
    if answer.status_code != 200 or found != [1, 1, 1, 1, True, 1] or links("other") != before[1]:
        wrong.append(["post", cls, answer.status_code, found])
seed()
for cls in ("employee", "manager", "director"):
    for listing in ("/%s/?detailed=true", "/%s/paginated/?detailed=true"):
        answer = client.get(listing % cls).json()
        for item in answer if isinstance(answer, list) else answer["data"]:
            name = (item.get(cls) or item)["name"]
            tasks = [task["id"] for task in item["tasks"]] if "tasks_ids" not in item else item["tasks_ids"]
            if tasks != {"mine": [1], "other": [2]}.get(name, []):
                wrong.append([listing % cls, name, tasks])
print(json.dumps({"wrong": wrong, "called": called}))
"""


@pytest.mark.parametrize("shape", ["table", "union", "keyed union"])
def test_a_route_touches_only_the_record_it_addresses(shape, run_generated_backend):
    # `mine` has id (or code) 2 and badge 3, and `other` the reverse
    keys = {"person": 2, "employee": 2 if shape == "keyed union" else 3, "manager": 2, "director": 2}
    answers = run_generated_backend(_staff(shape), f"KEYS = {keys}" + SCRIPT)

    assert answers["wrong"] == []
    assert answers["called"] > 50
