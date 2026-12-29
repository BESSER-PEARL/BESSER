Structural model
================

A structural model is a class diagram: the classes of your domain, their attributes and methods, and how the classes are linked.
Most :doc:`generators <../../generators>` start from it, so it is the first model of almost every project.

Smallest example
----------------

.. code-block:: python

    from besser.BUML.metamodel.structural import (
        BinaryAssociation, Class, DomainModel, IntegerType, Multiplicity, Property, StringType,
    )

    # Two classes with their attributes
    book = Class(name="Book", attributes={Property(name="title", type=StringType),
                                          Property(name="pages", type=IntegerType, min_value=1)})
    author = Class(name="Author", attributes={Property(name="name", type=StringType)})

    # A book has one author, an author any number of books
    writes = BinaryAssociation(name="writes", ends={
        Property(name="author", type=author, multiplicity=Multiplicity(1, 1)),
        Property(name="books", type=book, multiplicity=Multiplicity(0, "*")),
    })

    library_model = DomainModel(name="Library", types={book, author}, associations={writes})
    library_model.validate()   # raises an error that says what to correct

From here, :doc:`../../generators/backend` gives you an API with a database, in one more line.

Supported notations
-------------------

You can create the same model in other ways:

* draw it, or describe it to the assistant, in the :doc:`web editor <../../start/browser>`;
* :doc:`write it in Python <../model_building/buml_core>`, as above;
* :doc:`import a PlantUML file <../model_building/plantuml_structural>`;
* :doc:`import a draw.io file <../model_building/drawio_structural>`;
* :doc:`import a picture <../model_building/image_to_buml>`, such as a photo of a diagram;
* :doc:`import a knowledge graph <../model_building/kg_to_buml>`.

The metamodel
-------------

The metamodel follows UML, with additions that code generation needs. One is ``is_id``, which marks the attribute that
identifies an object.

.. image:: ../../img/structural_mm.png
  :width: 800
  :alt: The main classes of the structural metamodel and how they are linked
  :align: center

The figure has the main classes, attributes and methods. The :doc:`API documentation <../../api>` has all of them.

Available Data Types
-----------------------

BESSER provides a comprehensive set of primitive data types for modeling. The available types include ``StringType``, 
``IntegerType``, ``FloatType``, ``BooleanType``, ``DateType``, ``TimeType``, ``DateTimeType``, ``TimeDeltaType`` 
and ``AnyType``. These types can be used to define properties and attributes in your structural models.

Method Implementations
----------------------

A ``Method`` can declare how its behavior is implemented through ``implementation_type``
(a ``MethodImplementationType``):

- ``NONE``: signature only (plain UML).
- ``CODE``: Python code stored in ``code``.
- ``BAL``: :doc:`BESSER Action Language <../../besser_action_language>` code stored in ``code``.
- ``STATE_MACHINE``: behavior defined by a :doc:`state machine <state_machine>` (``state_machine``).
- ``QUANTUM_CIRCUIT``: behavior defined by a :doc:`quantum circuit <quantum>` (``quantum_circuit``).
- ``NEURAL_NETWORK``: behavior defined by a :doc:`neural network <nn>` (``neural_network``);
  calling the method runs the NN.

When a behavior model is passed and ``implementation_type`` is omitted, the type is detected
automatically:

.. code-block:: python

    from besser.BUML.metamodel.nn import NN
    from besser.BUML.metamodel.structural import Method, MethodImplementationType, Parameter, StringType

    classifier = NN(name="ImageClassifier")
    predict = Method(name="predict", parameters=[Parameter(name="image", type=StringType)],
                     type=StringType, neural_network=classifier)
    assert predict.implementation_type == MethodImplementationType.NEURAL_NETWORK

In the web modeling editor, choose the implementation type in the method's popup, then pick
the linked diagram from the project (the NN option lists the project's NN diagrams).
The :doc:`Backend <../../generators/backend>` and :doc:`Web App <../../generators/full_web_app>`
generators turn NN-implemented methods into endpoints that run the network.

.. _buml-property-value-range:

Attribute Value Ranges
----------------------

An ``int`` or ``float`` attribute can declare the values it accepts with the optional
``min_value`` and ``max_value`` of its ``Property``. Both are inclusive and default to ``None``
(unbounded), and either can be set alone. A range such as *age in [0..130]* is then part of the
attribute instead of a separate OCL invariant.

The setters fail fast with a ``ValueError`` when:

- a bound is not a finite number (``bool`` is rejected too);
- the attribute's type is not ``int`` or ``float`` (string, boolean, date, enumeration, class...);
- the attribute is ``int`` and a bound is fractional (``1.5``); a whole float such as ``130.0``
  is stored as ``130``;
- ``min_value`` is greater than ``max_value``.

Changing the type of an attribute that has a range re-checks the bounds against the new type,
so ``age.type = StringType`` raises while ``age`` has a bound; clear the bounds first.

.. code-block:: python

    from besser.BUML.metamodel.structural import (
        Class, DomainModel, FloatType, IntegerType, Property,
    )

    age = Property(name="age", type=IntegerType, min_value=0, max_value=130)
    price = Property(name="price", type=FloatType, min_value=0.0)   # lower bound only
    person = Class(name="Person", attributes={age, price})
    model = DomainModel(name="Shop", types={person})

    age.value_range_constraint().expression
    # 'context Person inv Person_age_range: self.age >= 0 and self.age <= 130'
    [c.name for c in model.value_range_constraints()]
    # ['Person_age_range', 'Person_price_range']

``Property.value_range_constraint()`` returns the OCL invariant equivalent to the range (one side
when one bound is set, ``None`` without a range), and ``DomainModel.value_range_constraints()``
returns those invariants for every attribute with a range. They are derived from the attributes
and are not stored in ``DomainModel.constraints``.

A range is enforced on a stored, single-valued attribute only: a derived attribute or one with a
multiplicity above 1 keeps its bounds but has no invariant (``value_range_constraint()`` returns
``None``), so no generator checks it. A ``default_value`` outside the enforced range (a number, or
the text of one, as the editor stores it) is reported by ``DomainModel.validate()`` as a warning.
When the editor backend validates an object diagram, a slot outside its attribute's range is
reported like a broken invariant. The values are compared as numbers and nothing is evaluated, so
this does not depend on ``BESSER_ENABLE_OCL_EVALUATION``; ``besser validate --ocl`` does the same
(see :ref:`OCL constraints <cli-ocl>`).

In the web modeling editor's class diagram JSON, the bounds are the optional ``minValue`` and
``maxValue`` of a ``ClassAttribute``; they are written only when set, and a bound the metamodel
rejects makes the conversion fail with a message naming the class and the attribute.

.. _buml-property-max-length:

Attribute Maximum Length
------------------------

A ``str`` attribute can declare the most characters it accepts with the optional ``max_length``
of its ``Property`` (``None`` by default: any length). The generators turn it into ``VARCHAR(n)``
or the equivalent limit of their target.

The setter fails fast with a ``ValueError`` when:

- the length is not a whole number (``bool`` and ``50.0`` are rejected);
- the length is below ``1``;
- the attribute's type is not ``str`` (``int``, ``bool``, date, enumeration, class...).

Changing the type of an attribute that has a length re-checks it against the new type, so
``name.type = IntegerType`` raises while ``name`` has a length; clear the length first.
``DomainModel.validate()`` warns about a ``str`` default value longer than its ``max_length``.

.. code-block:: python

    from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType

    code = Property(name="code", type=StringType, max_length=10)
    name = Property(name="name", type=StringType, max_length=50)
    note = Property(name="note", type=StringType)   # no length: plain str
    item = Class(name="Item", attributes={code, name, note})

In the web modeling editor's class diagram JSON, the length is the optional ``maxLength`` of a
``ClassAttribute``; it is written only when set, and a length that is not a whole number of at
least 1, or that sits on a non-``str`` attribute, makes the conversion fail with a message naming
the class and the attribute.

.. _buml-property-precision-scale:

Attribute precision and scale
-----------------------------

A ``float`` attribute can declare an exact number of digits with the optional ``precision`` and ``scale`` of its
``Property`` (both ``None`` by default: a plain floating-point number). ``precision`` is the total number of digits
and ``scale`` the number of them after the decimal point, so ``precision=10, scale=2`` holds values up to
``99999999.99``. The SQL and SQLAlchemy generators write the column ``DECIMAL(precision, scale)``; the Python value
stays a ``float``, which is exact up to 15 digits in all. An attribute with several values keeps them as they are, in one text
column.

The setters fail fast with a ``ValueError`` when:

- the type is not ``float`` (``int``, ``str``, ``bool``, date, enumeration, class...);
- ``precision`` or ``scale`` is not a whole number (``bool`` and ``10.0`` are rejected);
- ``precision`` is below ``1``;
- ``scale`` is below ``0`` or above ``precision``;
- a ``scale`` is given without a ``precision``.

A ``precision`` without a ``scale`` means scale ``0``, as in SQL. Setting ``precision`` to ``None`` clears the
``scale`` too; setting ``scale`` to ``None`` puts it back to ``0``. Changing the type of an attribute that has a
precision re-checks it against the new type, so ``price.type = IntegerType`` raises while ``price`` has a precision;
clear the precision first.

``DomainModel.validate()`` warns about a ``float`` default value, ``min_value`` or ``max_value`` that does not fit
(precision, scale): rounded to ``scale`` digits it has more than ``precision - scale`` digits before the decimal point.

.. code-block:: python

    from besser.BUML.metamodel.structural import Class, FloatType, Property

    price = Property(name="price", type=FloatType, precision=10, scale=2)
    rate = Property(name="rate", type=FloatType, precision=5)   # scale 0
    weight = Property(name="weight", type=FloatType)            # no precision: plain float
    item = Class(name="Item", attributes={price, rate, weight})

In the web modeling editor's class diagram JSON, the pair is the optional ``precision`` and ``scale`` of a
``ClassAttribute``; both are written when a precision is set, and a value that is not a whole number, a scale outside
``0..precision``, a scale without a precision or a precision on a non-``float`` attribute makes the conversion fail
with a message naming the class and the attribute. In PlantUML it is ``{precision=10, scale=2}``, and on the command line
``besser model add-attribute Item "price:float(10,2)"``.

Association Navigability
------------------------

Each end of a ``BinaryAssociation`` is a ``Property`` whose ``is_navigable`` flag (``True`` by
default) states whether the associated class can be reached through that end. Both ends navigable
gives a bidirectional association; one non-navigable end gives a one-way association. Two rules apply:

- at least one end must be navigable;
- in a composition, the non-composite (part) end must be navigable. The composite (whole) end may be
  non-navigable.

Creating an association that breaks either rule raises a ``ValueError``. Ends changed afterwards
(e.g. ``end.is_navigable = False``) are reported as errors by ``DomainModel.validate()``.

.. code-block:: python

    from besser.BUML.metamodel.structural import (
        BinaryAssociation, Class, DomainModel, Multiplicity, Property,
    )

    order = Class(name="Order")
    line = Class(name="OrderLine")

    # Composition: Order (whole) owns its lines; the line -> order direction is not navigable
    order_end = Property(name="order", type=order, multiplicity=Multiplicity(1, 1),
                         is_composite=True, is_navigable=False)
    lines_end = Property(name="lines", type=line, multiplicity=Multiplicity(0, "*"))
    order_lines = BinaryAssociation(name="Order_Lines", ends={order_end, lines_end})

    model = DomainModel(name="Shop", types={order, line}, associations={order_lines})
    assert model.validate(raise_exception=False)["success"]

    lines_end.is_navigable = False  # now no end is navigable, and the part end of the composition is not
    for error in model.validate(raise_exception=False)["errors"]:
        print(error)
    # Association 'Order_Lines': at least one end must be navigable, but both 'lines' (OrderLine) and 'order' (Order) are non-navigable
    # Association 'Order_Lines': the non-composite end 'lines' (OrderLine) of a composition must be navigable

In the web modeling editor, every plain association is drawn as an *Association* whose ends each carry
a *Navigable* toggle; compositions and aggregations carry the same per-end toggle. Diagrams saved with the
former *Unidirectional* association type are loaded as an *Association* whose source end is not navigable.

Editing a class
---------------

Use ``add_attribute()``, ``add_method()`` and ``add_parameter()`` to add individual
members. These methods check names and set the member's owner. Mutating the
underlying set or list directly bypasses those checks.

Adding an existing attribute, method, or parameter to a new owner moves it
from the previous owner. Assigning a complete collection follows the same
rule. Create separate objects when two classes need a method with the same
signature. A rejected transfer leaves the previous owner unchanged.

.. code-block:: python

    from besser.BUML.metamodel.structural import Class, IntegerType, Property, StringType

    book = Class("Book")
    book.add_attribute(Property("book_id", IntegerType, is_id=True))
    title = Property("title", StringType)
    book.add_attribute(title)
    assert title.owner is book

    subtitle = Property("subtitle", StringType)
    subtitle.multiplicity.min = 0
    book.add_attribute(subtitle)
    assert subtitle.is_optional and not title.is_optional

Assign a complete collection, such as ``book.attributes = {title, subtitle}``,
to replace the existing members. A second identifier or a duplicate attribute
name raises ``ValueError`` before the class takes ownership of the new attributes.

When changing a generalization's parent or child, assign ``general`` or ``specific``.
If the proposed change would introduce conflicting association roles, BESSER
raises ``ValueError`` and keeps the original relationship.

The same holds for the class an association end refers to: ``author_end.type = person`` moves the
association from the old class to ``person``.

Validation
----------

The structural metamodel performs validation at multiple levels:

- **Construction validation**: ``NamedElement.name`` setters reject ``None``, empty, or
  whitespace-only names and warn when the name is a Python keyword.
- **Attribute shadowing**: ``DomainModel.validate()`` checks that subclass attributes do not
  shadow inherited attributes from parent classes. An error is reported if a subclass defines
  an attribute with the same name as one already present in a superclass. A class that inherits
  attributes of the same name from two parents gets a warning. An attribute of a common ancestor
  counts once.
- **Rules checked at construction**: a duplicate name, a second identifier or a wrong multiplicity is
  refused when the element is added. ``DomainModel.validate()`` checks them again, for elements renamed
  or changed later.
- **Method names**: ``DomainModel.validate()`` reports an error for a class that defines a method with
  the name of one of its attributes (inherited ones included) or association ends, and a warning when
  the method or the association end is inherited. Overriding a method is allowed.
- **Association navigability**: ``DomainModel.validate()`` reports binary associations with no
  navigable end, and compositions whose part end is not navigable (see
  `Association Navigability`_).
- **Placeholders**: a class or an enumeration literal named ``"..."`` is kept in the model but
  ignored by ``DomainModel.validate()`` and by the code generators (see `Placeholders`_).

.. code-block:: python

    result = domain_model.validate(raise_exception=False)
    for error in result["errors"]:
        print(error)

Placeholders
~~~~~~~~~~~~

The web editor names a class or an enumeration literal ``"..."`` to show that the diagram hides elements,
for instance the subclasses of a specialization tree. ``PLACEHOLDER_NAME`` is that name and
``NamedElement.is_placeholder`` tells whether an element carries it. Several classes can share the name,
one per hidden part of the diagram.

A placeholder stays in the model, so the diagram converts back unchanged. Validation and the code
generators do not see it: ``DomainModel.without_placeholders()`` returns the model itself when it has none,
and otherwise a copy without the ``"..."`` classes (and the generalizations and associations that reach
them) and without the ``"..."`` literals. The model it is called on is not modified.

.. code-block:: python

    from besser.BUML.metamodel.structural import Class, DomainModel, Enumeration, EnumerationLiteral

    kind = Enumeration(name="Kind", literals={EnumerationLiteral(name="WILD"), EnumerationLiteral(name="...")})
    model = DomainModel(name="Zoo", types={Class(name="Animal"), Class(name="..."), Class(name="..."), kind})

    model.validate()                     # no error: "..." is not checked
    visible = model.without_placeholders()
    [c.name for c in visible.get_classes()]   # ['Animal']
    [l.name for l in visible.get_type_by_name("Kind").literals]   # ['WILD']

An enumeration whose only literal is ``"..."`` has no literals left and gets the *Empty enumeration* warning.

.. _structural-design-checks:

Design checks
~~~~~~~~~~~~~

``DomainModel.validate()`` also reports design mistakes that pass construction but
break, or degrade, the generated code. An **error** is a defect for every code
generator; a **warning** is legal UML that breaks a specific family of generators,
named in the message. The web editor shows both with **Quality Check > Syntactic check**, and the Spec-Driven
Agent turns the fatal ones into blockers (see :ref:`spec-driven-model-contract`).
Each message says what is wrong, why it breaks generation, and how to fix it.

.. list-table::
   :header-rows: 1
   :widths: 30 10 60

   * - Check
     - Severity
     - Example message (abridged)
   * - Name that is not an identifier
     - error
     - Attribute '2nd_name' of class 'Item' is not a valid identifier: generated code uses the
       name as written, so it will not parse.
   * - Attribute typed by a type outside the model
     - error
     - Attribute 'color' of class 'Car' has type 'Color', which is not in the domain model.
   * - Inherited attributes with one name
     - warning
     - Inherited attributes share a name: class 'StaffCustomer' inherits more than one attribute
       named 'email', from 'Customer' and 'Employee'. The generated Python, Java, SQLAlchemy and
       Django code does not work with both.
   * - Inherited method and attribute or association end with one name
     - warning
     - Inherited member name clash: class 'OnlineOrder' has an attribute or association end
       'total' with the name of a method it inherits from 'Order'.
   * - Mandatory creation cycle
     - warning
     - Mandatory creation cycle: Brand -> BrandURL -> Brand. … To avoid it, relax one of the association
       ends in the cycle to an optional multiplicity (0..1 or 0..*). Reported when no class of the
       cycle can be created first with every link it requires: two ``1..*`` ends of one many-to-many, a
       class that requires another object of its own, or several associations that close a circle. The
       generated backend and web app save one object without a link of the circle, which is added later
       (see :ref:`links that can wait <links-that-can-wait>`); other generated code may refuse them. A
       one-to-many or a one-to-one required on both ends is no cycle by itself: one object is created
       first, the other names it.
   * - Attribute and association end with one name
     - warning
     - Attribute and association end share a name: class 'Book' has an attribute and an
       association end both named 'author'.
   * - Python keyword name
     - warning
     - Python keyword name: Attribute 'from' of class 'Item' is the Python keyword 'from'.
   * - Class names that differ only in case
     - warning
     - Class names differ only in case: 'Order', 'order'. … map to the same table 'order'.
   * - Attribute names that differ only in case
     - warning
     - Attribute names differ only in case: 'Name', 'name' in class 'Person'.
   * - Join table name clash
     - warning
     - Join table name clash: class 'Enrollment' and many-to-many association 'Enrollment'
       map to the same table 'enrollment'. … The generated join table is called
       ``enrollment_`` instead.
   * - Foreign key column clash
     - warning
     - Foreign key column clash: attribute 'author_id' of class 'Book' has the name of the
       foreign key generated for association end 'author'.
   * - ``id`` attributes
     - warning
     - Subclass declares 'id': … / Attribute 'id' is not the identifier: …
   * - Empty enumeration
     - warning
     - Empty enumeration: 'Status' has no literals.
   * - Class-typed attribute
     - warning
     - Class-typed attribute: attribute 'writer' of class 'Book' has the class 'Author' as its
       type. … Replace the attribute with an association.
   * - Attribute with several values
     - warning
     - Multi-valued attribute: attribute 'tags' of class 'Post' holds several values, and the Java,
       Supabase and Flutter generators store one.
   * - Association with three or more ends
     - warning
     - Association with 3 ends: 'visit' links 'Doctor', 'Patient', 'Room', and the generated code
       leaves it out. … Replace it with a class for the link and an association to each of the others.
   * - Isolated class
     - warning
     - Isolated class: 'Empty' has no attributes, methods, associations or generalizations.
   * - Abstract class without concrete subclass
     - warning
     - Abstract class without concrete subclass: 'Shape' is abstract and no concrete class
       specializes it.
   * - Part with several mandatory owners
     - warning
     - Part with several mandatory owners: class 'Line' is a mandatory part of 'Invoice' and
       'Order'.
   * - Part with several wholes
     - warning
     - Part with several wholes: in composition 'order_lines', each 'Order' is a part of many
       'OrderLine'. … If the diamond is at the wrong end, move it to 'Order'.
   * - Duplicate associations
     - warning
     - Classes 'Book' and 'Author' are connected by 2 associations.
   * - Default that is no value of its type
     - warning
     - Default that is no value of its type: attribute 'stock' of class 'Book' has the default 'many',
       which is not a whole number (for example 5). … Set a value of that type, or remove the default.
       Checked for ``bool``, ``int`` and ``float`` attributes, with the values the generators accept,
       and for text that is no ISO ``date``, ``datetime`` or ``time``.
   * - Relationship outside the model
     - warning
     - Association outside the model: association 'labels' links 'Product' and 'Tag' but is not in the
       domain model 'Shop'. … Add it with add_association(). An association or a generalization is on
       its classes as soon as it is built, so one that is never added to the model, or a class copied
       alone into another model, is not seen the same way everywhere. An association outside the model
       is written by some generators, left out by others, and stops the SQLAlchemy and backend ones. A
       generalization outside the model is written by the generators and left out of the Python export
       and of the editor's diagram: add it with add_generalization(), and its parent class with
       add_type() if the model does not hold it. The same check reports an association class whose
       association was removed, on which the generators do not agree.
   * - Method type outside the model
     - warning
     - Method type outside the model: the parameter 'to' of method 'ship' of class 'Order' has type
       'Address', which is not in the domain model 'Shop'.

The findings of one check come in the same order on every run, whatever the order of the model's sets.
