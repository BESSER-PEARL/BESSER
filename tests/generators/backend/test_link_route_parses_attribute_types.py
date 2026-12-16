"""The relationship route of an association class parses its body as the other routes do.

``POST /<class>/{id}/<end>/{other}/`` takes the link's attributes as a free JSON body. Campaign run
b06-a4 (a marketplace: ``Favourite`` between User and Listing, with ``savedAt: datetime``) sent
``{"savedAt": "2026-12-09T10:00:00"}`` there: the string reached the ``DateTime`` column and SQLite
answered 500 ("SQLite DateTime type only accepts Python datetime and date objects as input"). The
create and update routes read the same attributes through ``<AssocClass>LinkCreate``, which parses
them, so the route now parses each value it got as that schema's field.
"""
from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, BooleanType, Class, DateTimeType, DateType, DomainModel, Enumeration,
    EnumerationLiteral, IntegerType, Multiplicity, Property, StringType, TimeType,
)

SCRIPT = """
    user = client.post("/user/", json={"name": "Ana"}).json()["user"]["id"]
    listings = [client.post("/listing/", json={"title": t}).json()["listing"]["id"] for t in ("Bike", "Desk", "Lamp")]
    saved = client.post(f"/user/{user}/favouritedListings/{listings[0]}/", json={
        "savedAt": "2026-12-09T10:00:00", "onDay": "2026-12-09", "atTime": "10:30:00",
        "pinned": True, "rank": 2, "status": "ACTIVE"})
    partial = client.post(f"/user/{user}/favouritedListings/{listings[1]}/", json={"savedAt": "2026-12-10T08:00:00"})
    bad = client.post(f"/user/{user}/favouritedListings/{listings[2]}/", json={"savedAt": "not a date"})
    links = {link["favouritedListings_id"]: link
             for link in client.get(f"/user/{user}/favouritedListings/").json()["favouritedListings_links"]}
    print(json.dumps({
        "saved": [saved.status_code, saved.text[:300]], "partial": [partial.status_code, partial.text[:300]],
        "bad": [bad.status_code, bad.text[:300]],
        "first": {key: links.get(listings[0], {}).get(key) for key in ("savedAt", "onDay", "atTime", "pinned", "rank",
                                                                       "status")},
        "second": {key: links.get(listings[1], {}).get(key) for key in ("savedAt", "rank")},
        "count": len(links),
    }))
"""


def _marketplace() -> DomainModel:
    """b06-a4's ``Favourite`` link, with a value of every type a JSON body cannot carry as is."""
    status = Enumeration(name="Status", literals={EnumerationLiteral(name="ACTIVE"), EnumerationLiteral(name="DONE")})
    user = Class(name="User", attributes={Property(name="name", type=StringType)})
    listing = Class(name="Listing", attributes={Property(name="title", type=StringType)})
    favouriting = BinaryAssociation(name="Favouriting", ends={
        Property(name="favouritedBy", type=user, multiplicity=Multiplicity(0, "*")),
        Property(name="favouritedListings", type=listing, multiplicity=Multiplicity(0, "*"))})
    favourite = AssociationClass(name="Favourite", association=favouriting, attributes={
        Property(name="savedAt", type=DateTimeType),
        Property(name="onDay", type=DateType, is_optional=True),
        Property(name="atTime", type=TimeType, is_optional=True),
        Property(name="pinned", type=BooleanType, is_optional=True),
        Property(name="rank", type=IntegerType, is_optional=True),
        Property(name="status", type=status, is_optional=True)})
    return DomainModel(name="Marketplace", types={user, listing, favourite, status}, associations={favouriting})


def test_the_link_route_stores_typed_values_and_refuses_bad_ones(run_generated_backend):
    found = run_generated_backend(_marketplace(), SCRIPT)
    assert found["saved"][0] == 200, found["saved"]
    assert found["partial"][0] == 200, found["partial"]
    assert found["first"] == {"savedAt": "2026-12-09T10:00:00", "onDay": "2026-12-09", "atTime": "10:30:00",
                              "pinned": True, "rank": 2, "status": "ACTIVE"}
    assert found["second"] == {"savedAt": "2026-12-10T08:00:00", "rank": None}
    assert found["bad"][0] == 422 and "savedAt" in found["bad"][1], found["bad"]
    assert found["count"] == 2
