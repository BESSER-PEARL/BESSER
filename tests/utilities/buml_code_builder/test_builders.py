"""
Tests for the BUML code builders.

Covers:
  - common.py: _escape_python_string, safe_var_name, safe_class_name, PRIMITIVE_TYPE_MAPPING
  - domain_model_builder.py: domain_model_to_code (roundtrip + structural checks)
  - agent_model_builder.py: agent_model_to_code (smoke + structural)
  - gui_model_builder.py: gui_model_to_code (smoke)
  - project_builder.py: project_to_code (smoke + multi-model)
  - quantum_model_builder.py: quantum_model_to_code (smoke + roundtrip)
  - state_machine_builder.py: state_machine_to_code (smoke + roundtrip)
"""

import ast
import os
import tempfile
import textwrap

import pytest

# ---------------------------------------------------------------------------
# common.py
# ---------------------------------------------------------------------------
from besser.utilities.buml_code_builder.common import (
    _escape_python_string,
    safe_var_name,
    safe_class_name,
    PRIMITIVE_TYPE_MAPPING,
    RESERVED_NAMES,
)


class TestEscapePythonString:
    """Tests for _escape_python_string."""

    def test_plain_string(self):
        assert _escape_python_string("hello") == "hello"

    def test_single_quote(self):
        assert _escape_python_string("it's") == "it\\'s"

    def test_double_quote(self):
        assert _escape_python_string('say "hi"') == 'say \\"hi\\"'

    def test_backslash(self):
        assert _escape_python_string("a\\b") == "a\\\\b"

    def test_newline_and_carriage_return(self):
        assert _escape_python_string("line1\nline2\rline3") == "line1\\nline2\\rline3"

    def test_combined_special_chars(self):
        result = _escape_python_string("it's a \"test\"\nok\\done")
        assert "\\'" in result
        assert '\\"' in result
        assert "\\n" in result
        assert "\\\\" in result

    def test_empty_string(self):
        assert _escape_python_string("") == ""


class TestSafeVarName:
    """Tests for safe_var_name."""

    def test_simple_name(self):
        assert safe_var_name("myVar") == "myvar"

    def test_spaces_replaced(self):
        assert safe_var_name("my variable") == "my_variable"

    def test_special_chars_replaced(self):
        assert safe_var_name("my-var!name") == "my_var_name"

    def test_leading_digit(self):
        # The '_' prefix for a leading digit is applied after the underscore
        # strip, so the result is a valid identifier.
        result = safe_var_name("1start")
        assert result == "_1start"

    def test_consecutive_underscores_collapsed(self):
        result = safe_var_name("a__b___c")
        assert "__" not in result

    def test_empty_string(self):
        assert safe_var_name("") == "unnamed"

    def test_python_keyword(self):
        result = safe_var_name("class")
        assert result == "class_"

    def test_another_keyword(self):
        result = safe_var_name("return")
        assert result == "return_"


class TestSafeClassName:
    """Tests for safe_class_name."""

    def test_normal_name(self):
        assert safe_class_name("Person") == "Person"

    def test_reserved_name_class(self):
        assert safe_class_name("Class") == "Class_"

    def test_reserved_name_property(self):
        assert safe_class_name("Property") == "Property_"

    def test_reserved_name_method(self):
        assert safe_class_name("Method") == "Method_"

    def test_python_keyword(self):
        assert safe_class_name("class") == "class_"

    def test_trailing_underscore_with_reserved(self):
        # "Class_" already ends with underscore and base is reserved
        assert safe_class_name("Class_") == "Class_var"

    def test_trailing_underscore_normal(self):
        assert safe_class_name("Foo_") == "Foo_"

    def test_empty_string(self):
        assert safe_class_name("") == "unnamed_class"

    def test_all_reserved_names_handled(self):
        for name in RESERVED_NAMES:
            result = safe_class_name(name)
            assert result != name, f"{name} should have been modified"


class TestPrimitiveTypeMapping:
    """Sanity checks on the PRIMITIVE_TYPE_MAPPING dict."""

    def test_str_mapped(self):
        assert PRIMITIVE_TYPE_MAPPING["str"] == "StringType"

    def test_int_mapped(self):
        assert PRIMITIVE_TYPE_MAPPING["int"] == "IntegerType"

    def test_float_mapped(self):
        assert PRIMITIVE_TYPE_MAPPING["float"] == "FloatType"

    def test_bool_mapped(self):
        assert PRIMITIVE_TYPE_MAPPING["bool"] == "BooleanType"

    def test_case_variants(self):
        assert PRIMITIVE_TYPE_MAPPING["string"] == "StringType"
        assert PRIMITIVE_TYPE_MAPPING["integer"] == "IntegerType"
        assert PRIMITIVE_TYPE_MAPPING["boolean"] == "BooleanType"

    def test_date_types(self):
        assert PRIMITIVE_TYPE_MAPPING["date"] == "DateType"
        assert PRIMITIVE_TYPE_MAPPING["time"] == "TimeType"
        assert PRIMITIVE_TYPE_MAPPING["datetime"] == "DateTimeType"
        assert PRIMITIVE_TYPE_MAPPING["timedelta"] == "TimeDeltaType"

    def test_any_type(self):
        assert PRIMITIVE_TYPE_MAPPING["any"] == "AnyType"


# ---------------------------------------------------------------------------
# domain_model_builder.py
# ---------------------------------------------------------------------------
from besser.BUML.metamodel.structural import (
    DomainModel, Class, Property, Method, Parameter,
    BinaryAssociation, Generalization, Multiplicity,
    Enumeration, EnumerationLiteral, Constraint,
    StringType, IntegerType, FloatType, BooleanType, DateType,
    Metadata,
)
from besser.utilities.buml_code_builder.domain_model_builder import (
    domain_model_to_code,
    contains_user_class,
    is_user_object_model,
    _get_impl_type_name,
    _format_method_code_literal,
)
from besser.BUML.metamodel.structural.structural import MethodImplementationType


class TestDomainModelBuilder:
    """Tests for domain_model_to_code with roundtrip verification."""

    @staticmethod
    def _build_library_model():
        """Create a minimal Library/Book domain model for testing."""
        # Classes
        library_name = Property(name="name", type=StringType)
        address = Property(name="address", type=StringType)
        library = Class(name="Library", attributes={library_name, address})

        title = Property(name="title", type=StringType)
        pages = Property(name="pages", type=IntegerType)
        book = Class(name="Book", attributes={title, pages})

        # Association
        located_in = Property(
            name="locatedIn", type=library,
            multiplicity=Multiplicity(1, 1),
        )
        has = Property(
            name="has", type=book,
            multiplicity=Multiplicity(0, "*"),
        )
        assoc = BinaryAssociation(name="lib_book_assoc", ends={located_in, has})

        model = DomainModel(
            name="Library_model",
            types={library, book},
            associations={assoc},
        )
        return model

    def test_generates_valid_python(self, tmp_path):
        """Generated code must be syntactically valid Python."""
        model = self._build_library_model()
        file_path = str(tmp_path / "domain_model.py")

        domain_model_to_code(model, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        # Must compile without SyntaxError
        compile(code, file_path, "exec")

    def test_roundtrip_exec_empty_model(self, tmp_path):
        """An empty class diagram round-trips: empty collections are written as
        ``set()``, not ``{}`` (an empty dict, which DomainModel rejects)."""
        file_path = str(tmp_path / "domain_model.py")

        domain_model_to_code(DomainModel(name="Empty_model"), file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        namespace = {}
        exec(code, namespace)

        recreated = namespace["domain_model"]
        assert recreated.get_classes() == set()
        assert recreated.associations == set()
        assert recreated.generalizations == set()

    def test_roundtrip_exec(self, tmp_path):
        """Generated code can be exec()'d and produces a DomainModel with correct structure."""
        model = self._build_library_model()
        file_path = str(tmp_path / "domain_model.py")

        domain_model_to_code(model, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        namespace = {}
        exec(code, namespace)

        recreated = namespace["domain_model"]
        assert isinstance(recreated, DomainModel)
        assert recreated.name == "Library_model"

        class_names = {cls.name for cls in recreated.get_classes()}
        assert "Library" in class_names
        assert "Book" in class_names

        assert len(recreated.associations) == 1

    def test_file_extension_appended(self, tmp_path):
        """If path lacks .py, the builder appends it."""
        model = self._build_library_model()
        file_path = str(tmp_path / "model_no_ext")

        domain_model_to_code(model, file_path)

        assert os.path.exists(file_path + ".py")

    def test_output_dir_created(self, tmp_path):
        """Builder creates intermediate directories."""
        model = self._build_library_model()
        nested_dir = tmp_path / "sub" / "dir"
        file_path = str(nested_dir / "model.py")

        domain_model_to_code(model, file_path)

        assert os.path.exists(file_path)

    def test_custom_var_name(self, tmp_path):
        """Generated code uses the specified variable name."""
        model = self._build_library_model()
        file_path = str(tmp_path / "model.py")

        domain_model_to_code(model, file_path, model_var_name="my_model")

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        assert "my_model = DomainModel(" in code

        namespace = {}
        exec(code, namespace)
        assert "my_model" in namespace

    def test_enumerations(self, tmp_path):
        """Enumerations are correctly generated and recoverable."""
        lit_a = EnumerationLiteral(name="RED")
        lit_b = EnumerationLiteral(name="GREEN")
        lit_c = EnumerationLiteral(name="BLUE")
        color_enum = Enumeration(name="Color", literals={lit_a, lit_b, lit_c})

        prop = Property(name="color", type=color_enum)
        widget = Class(name="Widget", attributes={prop})

        model = DomainModel(
            name="EnumModel",
            types={widget, color_enum},
            associations=set(),
        )

        file_path = str(tmp_path / "enum_model.py")
        domain_model_to_code(model, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        compile(code, file_path, "exec")
        namespace = {}
        exec(code, namespace)

        recreated = namespace["domain_model"]
        enum_names = {t.name for t in recreated.types if isinstance(t, Enumeration)}
        assert "Color" in enum_names

    def test_is_id_roundtrip(self, tmp_path):
        """is_id flag must survive domain_model_to_code -> exec round-trip.

        Regression guard for the is_id propagation work (issue #468 / PR #486):
        the builder previously emitted Property(...) without is_id, so a model
        exported to code and re-executed would silently lose the flag.
        """
        isbn = Property(name="isbn", type=StringType, is_id=True)
        title = Property(name="title", type=StringType)
        book = Class(name="Book", attributes={isbn, title})
        model = DomainModel(name="Shop", types={book}, associations=set())

        file_path = str(tmp_path / "is_id_model.py")
        domain_model_to_code(model, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        # The generated code must contain is_id=True on the PK attribute
        # and must NOT attach it to the non-PK attribute.
        assert 'name="isbn"' in code and "is_id=True" in code
        isbn_line = next(line for line in code.splitlines() if 'name="isbn"' in line)
        title_line = next(line for line in code.splitlines() if 'name="title"' in line)
        assert "is_id=True" in isbn_line
        assert "is_id=True" not in title_line

        namespace: dict = {}
        exec(code, namespace)
        recreated = namespace["domain_model"]
        recreated_book = recreated.get_class_by_name("Book")
        attrs = {a.name: a for a in recreated_book.attributes}
        assert attrs["isbn"].is_id is True
        assert attrs["title"].is_id is False

    def test_is_external_id_roundtrip(self, tmp_path):
        """is_external_id flag must survive domain_model_to_code round-trip.

        Supports user-facing identifiers distinct from the surrogate PK
        (issue #230 / #225). A class may carry both an internal ``is_id``
        and one or more ``is_external_id`` attributes.
        """
        pk = Property(name="id", type=IntegerType, is_id=True)
        isbn = Property(name="isbn", type=StringType, is_external_id=True)
        title = Property(name="title", type=StringType)
        book = Class(name="Book", attributes={pk, isbn, title})
        model = DomainModel(name="Shop", types={book}, associations=set())

        file_path = str(tmp_path / "ext_id_model.py")
        domain_model_to_code(model, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        isbn_line = next(line for line in code.splitlines() if 'name="isbn"' in line)
        title_line = next(line for line in code.splitlines() if 'name="title"' in line)
        assert "is_external_id=True" in isbn_line
        assert "is_external_id=True" not in title_line

        namespace: dict = {}
        exec(code, namespace)
        recreated = namespace["domain_model"]
        attrs = {a.name: a for a in recreated.get_class_by_name("Book").attributes}
        assert attrs["isbn"].is_external_id is True
        assert attrs["id"].is_id is True and attrs["id"].is_external_id is False
        assert attrs["title"].is_external_id is False

    def test_value_range_roundtrip(self, tmp_path):
        """min_value / max_value survive domain_model_to_code, and only appear when set."""
        age = Property(name="age", type=IntegerType, min_value=0, max_value=130)
        score = Property(name="score", type=FloatType, min_value=0.5)
        limit = Property(name="limit", type=FloatType, max_value=1e-7)
        name = Property(name="name", type=StringType)
        count = Property(name="count", type=IntegerType)
        person = Class(name="Person", attributes={age, score, limit, name, count})
        model = DomainModel(name="People", types={person}, associations=set())

        file_path = str(tmp_path / "range_model.py")
        domain_model_to_code(model, file_path)
        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        lines = {n: next(line for line in code.splitlines() if f'name="{n}"' in line)
                 for n in ("age", "score", "limit", "name", "count")}
        assert "min_value=0, max_value=130" in lines["age"]
        assert "min_value=0.5" in lines["score"] and "max_value" not in lines["score"]
        assert "max_value=1e-07" in lines["limit"] and "min_value" not in lines["limit"]
        for unbounded in ("name", "count"):
            assert "min_value" not in lines[unbounded] and "max_value" not in lines[unbounded]

        namespace: dict = {}
        exec(code, namespace)
        attrs = {a.name: a for a in namespace["domain_model"].get_class_by_name("Person").attributes}
        assert (attrs["age"].min_value, attrs["age"].max_value) == (0, 130)
        assert (attrs["score"].min_value, attrs["score"].max_value) == (0.5, None)
        assert (attrs["limit"].min_value, attrs["limit"].max_value) == (None, 1e-7)
        assert (attrs["count"].min_value, attrs["count"].max_value) == (None, None)

    def test_max_length_roundtrip(self, tmp_path):
        """max_length survives domain_model_to_code, and only appears when set."""
        code_field = Property(name="code", type=StringType, max_length=50)
        note = Property(name="note", type=StringType)
        person = Class(name="Person", attributes={code_field, note})
        model = DomainModel(name="People", types={person}, associations=set())

        file_path = str(tmp_path / "length_model.py")
        domain_model_to_code(model, file_path)
        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        lines = {n: next(line for line in code.splitlines() if f'name="{n}"' in line)
                 for n in ("code", "note")}
        assert "max_length=50" in lines["code"]
        assert "max_length" not in lines["note"]

        namespace: dict = {}
        exec(code, namespace)
        attrs = {a.name: a for a in namespace["domain_model"].get_class_by_name("Person").attributes}
        assert attrs["code"].max_length == 50
        assert attrs["note"].max_length is None

    def test_precision_scale_roundtrip(self, tmp_path):
        """precision and scale survive domain_model_to_code, and only appear when set."""
        price = Property(name="price", type=FloatType, precision=10, scale=2)
        ratio = Property(name="ratio", type=FloatType, precision=5)
        weight = Property(name="weight", type=FloatType)
        item = Class(name="Item", attributes={price, ratio, weight})
        model = DomainModel(name="Shop", types={item}, associations=set())

        file_path = str(tmp_path / "decimal_model.py")
        domain_model_to_code(model, file_path)
        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        lines = {n: next(line for line in code.splitlines() if f'name="{n}"' in line)
                 for n in ("price", "ratio", "weight")}
        assert "precision=10, scale=2" in lines["price"]
        assert "precision=5, scale=0" in lines["ratio"]
        assert "precision" not in lines["weight"] and "scale" not in lines["weight"]

        namespace: dict = {}
        exec(code, namespace)
        attrs = {a.name: a for a in namespace["domain_model"].get_class_by_name("Item").attributes}
        assert (attrs["price"].precision, attrs["price"].scale) == (10, 2)
        assert (attrs["ratio"].precision, attrs["ratio"].scale) == (5, 0)
        assert (attrs["weight"].precision, attrs["weight"].scale) == (None, None)

    def test_generalization(self, tmp_path):
        """Generalization relationships are generated."""
        animal = Class(name="Animal")
        dog = Class(name="Dog")
        gen = Generalization(general=animal, specific=dog)

        model = DomainModel(
            name="InheritModel",
            types={animal, dog},
            associations=set(),
            generalizations={gen},
        )

        file_path = str(tmp_path / "gen_model.py")
        domain_model_to_code(model, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        compile(code, file_path, "exec")
        namespace = {}
        exec(code, namespace)

        recreated = namespace["domain_model"]
        assert len(recreated.generalizations) == 1

    def test_method_with_parameters(self, tmp_path):
        """Methods with parameters are correctly generated."""
        param = Parameter(name="amount", type=IntegerType)
        method = Method(name="deposit", parameters={param}, type=BooleanType)
        cls = Class(name="Account", methods={method})

        model = DomainModel(
            name="MethodModel",
            types={cls},
            associations=set(),
        )

        file_path = str(tmp_path / "method_model.py")
        domain_model_to_code(model, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        compile(code, file_path, "exec")
        namespace = {}
        exec(code, namespace)

        recreated = namespace["domain_model"]
        classes = list(recreated.get_classes())
        account = [c for c in classes if c.name == "Account"][0]
        methods = list(account.methods)
        assert len(methods) == 1
        assert methods[0].name == "deposit"

    def test_abstract_class(self, tmp_path):
        """Abstract classes are correctly flagged."""
        cls = Class(name="Shape", is_abstract=True)
        model = DomainModel(name="AbstractModel", types={cls}, associations=set())

        file_path = str(tmp_path / "abstract.py")
        domain_model_to_code(model, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        assert "is_abstract=True" in code
        namespace = {}
        exec(code, namespace)
        recreated = namespace["domain_model"]
        shape = [c for c in recreated.get_classes() if c.name == "Shape"][0]
        assert shape.is_abstract is True

    def test_metadata_on_model(self, tmp_path):
        """Domain model metadata (description, uri, icon) is generated."""
        meta = Metadata(description="Test model", uri="http://example.com", icon="test.png")
        cls = Class(name="Foo")
        model = DomainModel(name="MetaModel", types={cls}, associations=set(), metadata=meta)

        file_path = str(tmp_path / "meta.py")
        domain_model_to_code(model, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        assert "Test model" in code
        assert "http://example.com" in code

        namespace = {}
        exec(code, namespace)
        recreated = namespace["domain_model"]
        assert recreated.metadata is not None
        assert recreated.metadata.description == "Test model"

    def test_optional_property(self, tmp_path):
        """Optional properties have is_optional=True."""
        prop = Property(name="nickname", type=StringType, is_optional=True)
        cls = Class(name="User", attributes={prop})
        model = DomainModel(name="OptModel", types={cls}, associations=set())

        file_path = str(tmp_path / "opt.py")
        domain_model_to_code(model, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        assert "is_optional=True" in code

    def test_special_chars_in_names(self, tmp_path):
        """Names with quotes are safely escaped.

        Note: The structural metamodel rejects names with spaces, so we
        test only quote characters within otherwise valid identifiers.
        """
        # The metamodel forbids spaces in names, so use an underscore-separated name
        cls = Class(name="It_s_Test")
        model = DomainModel(name="Escape_Model", types={cls}, associations=set())

        file_path = str(tmp_path / "escape.py")
        domain_model_to_code(model, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        # Must be syntactically valid
        compile(code, file_path, "exec")


class TestContainsUserClass:
    """Tests for contains_user_class helper."""

    def test_model_with_user_class(self):
        user = Class(name="User")
        model = DomainModel(name="M", types={user}, associations=set())
        assert contains_user_class(model) is True

    def test_model_without_user_class(self):
        person = Class(name="Person")
        model = DomainModel(name="M", types={person}, associations=set())
        assert contains_user_class(model) is False

    def test_none_model(self):
        assert contains_user_class(None) is False


class TestGetImplTypeName:
    """Tests for _get_impl_type_name."""

    def test_none_input(self):
        assert _get_impl_type_name(None) is None

    def test_enum_value(self):
        assert _get_impl_type_name(MethodImplementationType.CODE) == "CODE"

    def test_string_value(self):
        assert _get_impl_type_name("CODE") == "CODE"
        assert _get_impl_type_name("code") == "CODE"

    def test_prefixed_string(self):
        assert _get_impl_type_name("MethodImplementationType.CODE") == "CODE"

    def test_neural_network_value(self):
        assert _get_impl_type_name("neural_network") == "NEURAL_NETWORK"


class TestFormatMethodCodeLiteral:
    """Tests for _format_method_code_literal."""

    def test_simple_code(self):
        result = _format_method_code_literal("return 42")
        assert result == '"""return 42"""'

    def test_triple_quotes_escaped(self):
        result = _format_method_code_literal('x = """hello"""')
        assert '"""' not in result[3:-3]  # inner part should have no unescaped triple quotes


# ---------------------------------------------------------------------------
# state_machine_builder.py
# ---------------------------------------------------------------------------
from besser.BUML.metamodel.state_machine.state_machine import (
    StateMachine, Body, Event,
)
from besser.utilities.buml_code_builder.common import _sanitize_identifier
from besser.utilities.buml_code_builder.state_machine_builder import state_machine_to_code


class TestSanitizeIdentifier:
    """Tests for _sanitize_identifier."""

    def test_simple(self):
        assert _sanitize_identifier("hello") == "hello"

    def test_special_chars(self):
        assert _sanitize_identifier("my-state!") == "my_state_"

    def test_leading_digit(self):
        result = _sanitize_identifier("1state")
        assert result == "state"

    def test_empty_string(self):
        assert _sanitize_identifier("") == "unnamed"


class TestStateMachineBuilder:
    """Tests for state_machine_to_code."""

    @staticmethod
    def _build_simple_sm():
        """Create a simple state machine with 2 states and a transition."""
        sm = StateMachine(name="TestSM")
        s1 = sm.new_state("Idle", initial=True)
        s2 = sm.new_state("Active")

        evt = Event(name="start_event")
        s1.when_event(evt).go_to(s2)

        return sm

    def test_returns_code_string(self):
        """state_machine_to_code returns a string."""
        sm = self._build_simple_sm()
        code = state_machine_to_code(sm)
        assert isinstance(code, str)
        assert len(code) > 0

    def test_generates_valid_python(self):
        """Returned code compiles without errors."""
        sm = self._build_simple_sm()
        code = state_machine_to_code(sm)
        compile(code, "<sm>", "exec")

    def test_writes_to_file(self, tmp_path):
        """When file_path is provided, code is written to file."""
        sm = self._build_simple_sm()
        file_path = str(tmp_path / "sm.py")
        code = state_machine_to_code(sm, file_path=file_path)

        assert os.path.exists(file_path)
        with open(file_path, "r", encoding="utf-8") as f:
            file_code = f.read()
        assert file_code == code

    def test_custom_var_name(self):
        """Custom variable name is used in the generated code."""
        sm = self._build_simple_sm()
        code = state_machine_to_code(sm, model_var_name="my_sm")
        assert "my_sm = StateMachine(" in code

    def test_state_names_present(self):
        """Both state names appear in the generated code."""
        sm = self._build_simple_sm()
        code = state_machine_to_code(sm)
        assert "Idle" in code
        assert "Active" in code

    def test_event_name_present(self):
        """Event names appear in the generated code."""
        sm = self._build_simple_sm()
        code = state_machine_to_code(sm)
        assert "start_event" in code

    def test_initial_state_flag(self):
        """Initial state flag is correctly emitted."""
        sm = self._build_simple_sm()
        code = state_machine_to_code(sm)
        assert "initial=True" in code

    def test_metadata_on_state(self):
        """State metadata is emitted."""
        sm = StateMachine(name="MetaSM")
        s1 = sm.new_state("Start", initial=True)
        s1.metadata = Metadata(description="This is the start state")
        code = state_machine_to_code(sm)
        assert "This is the start state" in code

    def test_metadata_on_machine(self):
        """Machine-level metadata is emitted."""
        sm = StateMachine(name="MetaSM")
        sm.new_state("Start", initial=True)
        sm.metadata = Metadata(description="Top level comment")
        code = state_machine_to_code(sm)
        assert "Top level comment" in code


# ---------------------------------------------------------------------------
# quantum_model_builder.py
# ---------------------------------------------------------------------------
from besser.BUML.metamodel.quantum.quantum import (
    QuantumCircuit, HadamardGate, PauliXGate, Measurement,
    ClassicalRegister, ControlState,
)
from besser.utilities.buml_code_builder.quantum_model_builder import (
    quantum_model_to_code,
)


class TestQuantumModelBuilder:
    """Tests for quantum_model_to_code."""

    @staticmethod
    def _build_simple_circuit():
        """Build a simple quantum circuit: H(0), CNOT(0->1), Measure(0)."""
        qc = QuantumCircuit(name="TestCircuit", qubits=2)
        h_gate = HadamardGate(target_qubit=0)
        qc.add_operation(h_gate)

        x_gate = PauliXGate(target_qubit=1)
        x_gate.control_qubits = [0]
        x_gate.control_states = [ControlState.CONTROL]
        qc.add_operation(x_gate)

        qc.add_creg(ClassicalRegister("c", 2))
        m = Measurement(target_qubit=0, output_bit=0)
        qc.add_operation(m)

        return qc

    def test_generates_valid_python(self, tmp_path):
        """Generated quantum code compiles."""
        qc = self._build_simple_circuit()
        file_path = str(tmp_path / "quantum.py")
        quantum_model_to_code(qc, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        compile(code, file_path, "exec")

    def test_roundtrip_exec(self, tmp_path):
        """Generated code produces a QuantumCircuit when executed."""
        qc = self._build_simple_circuit()
        file_path = str(tmp_path / "quantum.py")
        quantum_model_to_code(qc, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        namespace = {}
        exec(code, namespace)

        recreated = namespace["qc"]
        assert isinstance(recreated, QuantumCircuit)
        assert recreated.name == "TestCircuit"
        # Should have 3 operations: H, X (controlled), Measurement
        assert len(recreated.operations) == 3

    def test_custom_var_name(self, tmp_path):
        """Custom variable name is used."""
        qc = QuantumCircuit(name="Simple", qubits=1)
        file_path = str(tmp_path / "q.py")
        quantum_model_to_code(qc, file_path, model_var_name="my_qc")

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        assert "my_qc = QuantumCircuit(" in code

    def test_classical_register(self, tmp_path):
        """Classical registers are emitted."""
        qc = QuantumCircuit(name="CRegTest", qubits=1)
        qc.add_creg(ClassicalRegister("c", 1))
        file_path = str(tmp_path / "creg.py")
        quantum_model_to_code(qc, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        assert "ClassicalRegister" in code
        assert "'c'" in code

    def test_control_qubits_emitted(self, tmp_path):
        """Control qubits/states are written for controlled gates."""
        qc = self._build_simple_circuit()
        file_path = str(tmp_path / "ctrl.py")
        quantum_model_to_code(qc, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        assert "control_qubits" in code
        assert "ControlState.CONTROL" in code

    def test_the_same_circuit_gives_the_same_code(self, tmp_path):
        """Gate variables are numbered in order, not named after the gate object's id()."""
        first, second = self._build_simple_circuit(), self._build_simple_circuit()
        quantum_model_to_code(first, str(tmp_path / "first.py"))
        quantum_model_to_code(second, str(tmp_path / "second.py"))

        code = (tmp_path / "first.py").read_text(encoding="utf-8")
        assert code == (tmp_path / "second.py").read_text(encoding="utf-8")
        assert "gate_HadamardGate_1 = HadamardGate(target_qubit=0)" in code
        assert "gate_Measurement_3 = Measurement(" in code


# ---------------------------------------------------------------------------
# agent_model_builder.py
# ---------------------------------------------------------------------------
from besser.BUML.metamodel.gui import GUIModel, Module, Screen, Text
from besser.BUML.metamodel.state_machine.agent import (
    Agent, AgentReply, Auto, DBReply, GUIEvent, GUIReplyAction, LLMChatReply, LLMReply,
    RAGReply, RAGTextSplitter, RAGVectorStore, WebCrawlLLMReply, WebSocketReplyHTML,
    WebSocketReplyMarkdown, WebSocketReplySpeech,
)
from besser.utilities.buml_code_builder.agent_model_builder import agent_model_to_code
from besser.utilities.buml_code_builder.gui_model_builder import gui_model_to_code


class TestAgentModelBuilder:
    """Tests for agent_model_to_code."""

    @staticmethod
    def _build_simple_agent():
        """Create a simple agent with 2 states, 1 intent, and transitions."""
        agent = Agent(name="Greeter")

        greet_intent = agent.new_intent("greeting", ["hello", "hi", "hey"])

        s1 = agent.new_state("Welcome", initial=True)
        s2 = agent.new_state("Respond")

        # Set body on s1
        body = Body(name="welcome_body")
        body.add_action(AgentReply("Hello! How can I help?"))
        s1.set_body(body)

        # Transition: when greeting intent matched
        s1.when_intent_matched(greet_intent).go_to(s2)

        # Auto-transition from s2 back to s1
        s2.go_to(s1)

        return agent

    def test_generates_valid_python(self, tmp_path):
        """Agent code compiles."""
        agent = self._build_simple_agent()
        file_path = str(tmp_path / "agent.py")
        agent_model_to_code(agent, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        compile(code, file_path, "exec")

    def test_agent_name_in_code(self, tmp_path):
        """Agent name appears in the generated code."""
        agent = self._build_simple_agent()
        file_path = str(tmp_path / "agent.py")
        agent_model_to_code(agent, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        assert "'Greeter'" in code

    def test_intent_present(self, tmp_path):
        """Intent names and training sentences are in the code."""
        agent = self._build_simple_agent()
        file_path = str(tmp_path / "agent.py")
        agent_model_to_code(agent, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        assert "'greeting'" in code
        assert "'hello'" in code
        assert "'hi'" in code

    def test_state_names_present(self, tmp_path):
        """State names appear in generated code."""
        agent = self._build_simple_agent()
        file_path = str(tmp_path / "agent.py")
        agent_model_to_code(agent, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        assert "'Welcome'" in code
        assert "'Respond'" in code

    def test_body_actions_present(self, tmp_path):
        """Body with AgentReply is present in code."""
        agent = self._build_simple_agent()
        file_path = str(tmp_path / "agent.py")
        agent_model_to_code(agent, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        assert "AgentReply" in code
        assert "Hello! How can I help?" in code

    def test_custom_var_name(self, tmp_path):
        """Custom agent variable name is used."""
        agent = self._build_simple_agent()
        file_path = str(tmp_path / "agent.py")
        agent_model_to_code(agent, file_path, model_var_name="my_agent")

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        assert "my_agent = Agent(" in code

    def test_file_extension_appended(self, tmp_path):
        """If path lacks .py, the builder appends it."""
        agent = self._build_simple_agent()
        file_path = str(tmp_path / "agent_no_ext")
        agent_model_to_code(agent, file_path)
        assert os.path.exists(file_path + ".py")

    def test_initial_state_flag(self, tmp_path):
        """Initial state flag is emitted."""
        agent = self._build_simple_agent()
        file_path = str(tmp_path / "agent.py")
        agent_model_to_code(agent, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        assert "initial=True" in code

    def test_metadata_on_agent(self, tmp_path):
        """Agent metadata (description) is emitted when present."""
        agent = Agent(name="MetaAgent")
        agent.metadata = Metadata(description="A helpful agent")
        agent.new_state("Start", initial=True)
        file_path = str(tmp_path / "agent_meta.py")
        agent_model_to_code(agent, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        assert "A helpful agent" in code


class TestAgentModelBuilderLiveTesting:
    """Exec round trip (Agent -> code -> exec -> Agent) of the live-testing parameters."""

    TRICKY = "It's C:\\dir 'q' \"dq\" \\n tail\\"

    @staticmethod
    def _signup_gui():
        title = Text(name="title", content="Sign up")
        screen = Screen(name="Signup", description="Signup page", view_elements={title}, is_main_page=True)
        return GUIModel(
            name="SignupGUI", package="app", versionCode="1", versionName="1.0",
            modules={Module(name="SignupModule", screens={screen})}, description="Signup",
        )

    @classmethod
    def _build_agent(cls):
        agent = Agent("LiveAgent")
        agent.new_llm(name="fast", provider="openai", parameters={"model": "gpt-4o-mini"})
        agent.new_rag(
            name="docs",
            vector_store=RAGVectorStore(
                embedding_provider="openai", embedding_parameters={}, persist_directory="vector_store/docs",
            ),
            splitter=RAGTextSplitter(splitter_type="recursive_character", chunk_size=100, chunk_overlap=10),
            llm_name="fast",
        )
        agent.add_gui_model("signup", cls._signup_gui())
        ask = agent.new_state("ask", initial=True)
        think = agent.new_state("think")
        files = agent.new_state("files")
        ask.set_body(Body("ask_body", actions=[
            AgentReply(cls.TRICKY, use_session_vars=True),
            GUIReplyAction("signup", persist=False, width="420px", is_form=True),
            WebSocketReplyMarkdown(message="**{name}**", use_session_vars=True),
            WebSocketReplyHTML(message="<b>{name}</b>", use_session_vars=True),
            WebSocketReplySpeech(message="Hi {name}", audio_speed=1.5, use_session_vars=True),
        ]))
        ask.set_fallback_body(Body("ask_fallback_body", actions=[
            GUIReplyAction("signup"),
            LLMReply(prompt=cls.TRICKY, llm_name="fast", input_prompt_mode="custom",
                     custom_input_prompt="Retry {email}", send_reply=False),
        ]))
        think.set_body(Body("think_body", actions=[
            LLMReply(prompt=cls.TRICKY, llm_name="fast", input_prompt_mode="custom",
                     custom_input_prompt="Summarise {email}", custom_input_prompt_use_session_vars=True,
                     system_prompt_use_session_vars=True, store_in_session="summary", send_reply=False),
            LLMChatReply(prompt="Chat {summary}", llm_name="fast", system_prompt_use_session_vars=True,
                         store_in_session="chat", send_reply=False),
            RAGReply("docs", prompt="Cite {summary}", input_prompt_mode="custom", custom_input_prompt="Find {x}",
                     custom_input_prompt_use_session_vars=True, prompt_use_session_vars=True,
                     store_in_session="rag", send_reply=False),
            DBReply(llm_name="fast", input_prompt_mode="custom", custom_input_prompt="Rows {x}",
                    custom_input_prompt_use_session_vars=True, store_in_session="rows", send_reply=False),
            WebCrawlLLMReply(initial_url="https://example.org", system_message_prefix="Site {x}",
                             llm_name="fast", system_message_prefix_use_session_vars=True,
                             store_in_session="crawl", send_reply=False),
        ]))
        ask.when_form_submitted(form_id="signup").go_to(think)
        think.when_event(GUIEvent(message_id="signup")).go_to(files)
        files.when_event(GUIEvent()).go_to(ask)
        files.when_file_received(["application/pdf", "text/csv"]).go_to(ask)
        return agent

    @staticmethod
    def _exec_agent(agent, tmp_path, name="agent.py"):
        file_path = str(tmp_path / name)
        agent_model_to_code(agent, file_path)
        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()
        namespace = {}
        exec(compile(code, file_path, "exec"), namespace)
        return code, namespace["agent"]

    @staticmethod
    def _gui_code(gui_model, tmp_path, name):
        file_path = str(tmp_path / name)
        gui_model_to_code(gui_model, file_path)
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    def test_no_future_import(self, tmp_path):
        code, _ = self._exec_agent(self._build_agent(), tmp_path)
        assert "from __future__" not in code

    def test_actions_roundtrip(self, tmp_path):
        agent = self._build_agent()
        _, restored = self._exec_agent(agent, tmp_path)
        for original, copy_ in zip(agent.states, restored.states):
            for body_attr in ("body", "fallback_body"):
                original_body = getattr(original, body_attr)
                restored_body = getattr(copy_, body_attr)
                assert [repr(a) for a in (original_body.actions if original_body else [])] == \
                       [repr(a) for a in (restored_body.actions if restored_body else [])]

    def test_strings_are_not_double_escaped(self, tmp_path):
        _, restored = self._exec_agent(self._build_agent(), tmp_path)
        ask = next(s for s in restored.states if s.name == "ask")
        assert ask.body.actions[0].message == self.TRICKY
        think = next(s for s in restored.states if s.name == "think")
        assert think.body.actions[0].prompt == self.TRICKY

    def test_transitions_roundtrip(self, tmp_path):
        _, restored = self._exec_agent(self._build_agent(), tmp_path)
        by_name = {s.name: s for s in restored.states}
        form = by_name["ask"].transitions[0]
        assert isinstance(form.event, GUIEvent) and form.event.message_id == "signup"
        assert form.conditions[0].form_id == "signup"
        gui_event = by_name["think"].transitions[0]
        assert isinstance(gui_event.event, GUIEvent) and gui_event.event.message_id == "signup"
        any_gui_event, files = by_name["files"].transitions
        assert isinstance(any_gui_event.event, GUIEvent) and any_gui_event.event.message_id is None
        assert files.conditions[0].allowed_types == ["application/pdf", "text/csv"]

    def test_gui_models_roundtrip(self, tmp_path):
        agent = self._build_agent()
        code, restored = self._exec_agent(agent, tmp_path)
        assert "GUI MODEL" not in code
        assert set(restored.gui_models) == {"signup"}
        assert self._gui_code(restored.gui_models["signup"], tmp_path, "restored_gui.py") == \
               self._gui_code(agent.gui_models["signup"], tmp_path, "original_gui.py")
        assert restored.validate(raise_exception=False)["success"]

    def test_gui_variables_do_not_leak(self, tmp_path):
        """GUI code is scoped in a builder function: a screen named like the agent variable is harmless."""
        agent = self._build_agent()
        agent.add_gui_model("clash", GUIModel(
            name="Clash", package="", versionCode="1", versionName="1",
            modules={Module(name="agent", screens={Screen(name="ask", description="", view_elements=set())})},
            description="",
        ))
        _, restored = self._exec_agent(agent, tmp_path)
        assert isinstance(restored, Agent)
        assert set(restored.gui_models) == {"signup", "clash"}


# ---------------------------------------------------------------------------
# gui_model_builder.py
# ---------------------------------------------------------------------------
from besser.BUML.metamodel.gui import GUIModel
from besser.BUML.metamodel.gui.graphical_ui import (
    Screen, Module, Button, Text, ButtonType, ButtonActionType,
)
from besser.utilities.buml_code_builder.gui_model_builder import gui_model_to_code


class TestGUIModelBuilder:
    """Tests for gui_model_to_code."""

    @staticmethod
    def _build_simple_gui():
        """Build a minimal GUI model with one screen and two components."""
        btn = Button(
            name="SubmitBtn",
            label="Submit",
            description="A submit button",
            buttonType=ButtonType.RaisedButton,
            actionType=ButtonActionType.Navigate,
        )
        txt = Text(name="WelcomeText", content="Hello World", description="Welcome text")

        screen = Screen(
            name="MainScreen",
            description="The main screen",
            view_elements={btn, txt},
            is_main_page=True,
        )

        module = Module(name="MainModule", screens={screen})

        gui = GUIModel(
            name="TestGUI",
            package="com.test",
            versionCode="1",
            versionName="1.0",
            modules={module},
            description="Test GUI model",
        )
        return gui

    def test_generates_valid_python(self, tmp_path):
        """GUI code compiles without errors."""
        gui = self._build_simple_gui()
        file_path = str(tmp_path / "gui.py")
        gui_model_to_code(gui, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        compile(code, file_path, "exec")

    def test_screen_name_present(self, tmp_path):
        """Screen name appears in generated code."""
        gui = self._build_simple_gui()
        file_path = str(tmp_path / "gui.py")
        gui_model_to_code(gui, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        assert "MainScreen" in code

    def test_component_names_present(self, tmp_path):
        """Component names appear in generated code."""
        gui = self._build_simple_gui()
        file_path = str(tmp_path / "gui.py")
        gui_model_to_code(gui, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        assert "SubmitBtn" in code
        assert "WelcomeText" in code

    def test_module_present(self, tmp_path):
        """Module name appears in generated code."""
        gui = self._build_simple_gui()
        file_path = str(tmp_path / "gui.py")
        gui_model_to_code(gui, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        assert "MainModule" in code

    def test_custom_var_name(self, tmp_path):
        """Custom GUI model variable name is used."""
        gui = self._build_simple_gui()
        file_path = str(tmp_path / "gui.py")
        gui_model_to_code(gui, file_path, model_var_name="my_gui")

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        assert "my_gui" in code

    def test_roundtrip_exec(self, tmp_path):
        """Generated GUI code can be exec()'d and produces a GUIModel."""
        gui = self._build_simple_gui()
        file_path = str(tmp_path / "gui.py")
        gui_model_to_code(gui, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        namespace = {}
        exec(code, namespace)

        recreated = namespace["gui_model"]
        assert isinstance(recreated, GUIModel)
        assert recreated.name == "TestGUI"

    def test_transition_without_target_screen_compiles(self, tmp_path):
        """A Transition with no target screen emits ``target_screen=None``.

        The TODO note used to be inlined into the constructor call, so its
        ``#`` commented out the closing paren and the output did not compile.
        """
        from besser.BUML.metamodel.gui.events_actions import Event, EventType, Transition

        btn = Button(
            name="GoBtn", label="Go", description="",
            buttonType=ButtonType.RaisedButton, actionType=ButtonActionType.Navigate,
        )
        btn.events = {Event(name="go", event_type=EventType.OnClick,
                            actions={Transition(name="nowhere", target_screen=None)})}
        screen = Screen(name="Home", description="", view_elements={btn})
        gui = GUIModel(name="G", package="p", versionCode="1", versionName="1.0",
                       modules={Module(name="M", screens={screen})}, description="")

        file_path = str(tmp_path / "gui.py")
        gui_model_to_code(gui, file_path)
        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        compile(code, file_path, "exec")
        namespace = {}
        exec(code, namespace)
        transition = next(iter(next(iter(
            namespace["gui_model"].modules)).screens)).view_elements.pop().events.pop().actions.pop()
        assert isinstance(transition, Transition)
        assert transition.target_screen is None

    def test_keyword_named_screen_compiles(self, tmp_path):
        """A screen named after a Python keyword gets a suffixed variable.

        Every reference to it (module screens, button targetScreen,
        Transition target) must use the same suffixed name.
        """
        from besser.BUML.metamodel.gui.events_actions import Event, EventType, Transition

        target = Screen(name="class", description="", view_elements=set())
        btn = Button(
            name="GoBtn", label="Go", description="",
            buttonType=ButtonType.RaisedButton, actionType=ButtonActionType.Navigate,
            targetScreen=target,
        )
        btn.events = {Event(name="go", event_type=EventType.OnClick,
                            actions={Transition(name="to_class", target_screen=target)})}
        home = Screen(name="Home", description="", view_elements={btn})
        gui = GUIModel(name="G", package="p", versionCode="1", versionName="1.0",
                       modules={Module(name="M", screens={home, target})}, description="")

        file_path = str(tmp_path / "gui.py")
        gui_model_to_code(gui, file_path)
        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        assert "class_ = Screen(" in code
        compile(code, file_path, "exec")
        namespace = {}
        exec(code, namespace)
        screens = {s.name: s for s in next(iter(namespace["gui_model"].modules)).screens}
        assert set(screens) == {"Home", "class"}
        button = next(iter(screens["Home"].view_elements))
        assert button.targetScreen is screens["class"]
        assert next(iter(next(iter(button.events)).actions)).target_screen is screens["class"]


# ---------------------------------------------------------------------------
# project_builder.py
# ---------------------------------------------------------------------------
from besser.BUML.metamodel.project import Project
from besser.BUML.metamodel.bpmn import BPMNModel
from besser.BUML.metamodel.object import (
    Object, AttributeLink, DataValue, ObjectModel,
)
from besser.BUML.metamodel.uml_component import ComponentModel
from besser.BUML.metamodel.uml_deployment import DeploymentModel
from besser.utilities.buml_code_builder.project_builder import project_to_code
from tests.bpmn_models import _poolless_model


class TestProjectBuilder:
    """Tests for project_to_code."""

    def test_two_component_and_two_deployment_models_with_relationships_exec(self, tmp_path):
        """Each diagram's relationships attach to its own suffixed model variable."""
        from besser.BUML.metamodel.uml_component import Component, ComponentDependency
        from besser.BUML.metamodel.uml_deployment import Artifact, DeploymentRelation, Node

        def component_model(label):
            a, b = Component(name=f"{label}A"), Component(name=f"{label}B")
            return ComponentModel(name=label, components={a, b},
                                  relationships={ComponentDependency(source=a, target=b)})

        def deployment_model(label):
            node, artifact = Node(name=f"{label}Host"), Artifact(name=f"{label}App")
            return DeploymentModel(name=label, nodes={node}, artifacts={artifact},
                                   relationships={DeploymentRelation(source=artifact, target=node)})

        project = Project(
            name="Multi",
            models=[component_model("C1"), component_model("C2"),
                    deployment_model("D1"), deployment_model("D2")],
            owner="tester", metadata=Metadata(description="d"),
        )
        file_path = str(tmp_path / "project.py")
        project_to_code(project, file_path)
        with open(file_path, encoding="utf-8") as f:
            namespace: dict = {}
            exec(f.read(), namespace)
        for var in ("component_model_1", "component_model_2",
                    "deployment_model_1", "deployment_model_2"):
            assert len(namespace[var].relationships) == 1, var

    @staticmethod
    def _build_simple_project():
        """Build a minimal project with one domain model."""
        cls = Class(name="Person")
        prop = Property(name="name", type=StringType)
        cls.attributes = {prop}

        dm = DomainModel(name="PersonModel", types={cls}, associations=set())

        meta = Metadata(description="Test project")
        project = Project(
            name="TestProject",
            models=[dm],
            owner="tester",
            metadata=meta,
        )
        return project

    def test_generates_valid_python(self, tmp_path):
        """Project code compiles."""
        project = self._build_simple_project()
        file_path = str(tmp_path / "project.py")
        project_to_code(project, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        compile(code, file_path, "exec")

    def test_project_name_in_code(self, tmp_path):
        """Project name appears in generated code."""
        project = self._build_simple_project()
        file_path = str(tmp_path / "project.py")
        project_to_code(project, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        assert "TestProject" in code

    def test_project_without_metadata_is_written(self, tmp_path):
        """``Project(name, models)`` leaves metadata unset; the code gets an empty description."""
        project = self._build_simple_project()
        project.metadata = None
        file_path = str(tmp_path / "project.py")
        project_to_code(project, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            assert 'metadata = Metadata(description="")' in f.read()

    def test_domain_model_included(self, tmp_path):
        """Domain model content is embedded in the project code."""
        project = self._build_simple_project()
        file_path = str(tmp_path / "project.py")
        project_to_code(project, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        assert "PersonModel" in code
        assert "Person" in code

    def test_file_extension_appended(self, tmp_path):
        """If path lacks .py, the builder appends it."""
        project = self._build_simple_project()
        file_path = str(tmp_path / "proj_no_ext")
        project_to_code(project, file_path)
        assert os.path.exists(file_path + ".py")

    def test_roundtrip_exec(self, tmp_path):
        """Generated project code can be exec()'d and produces a Project."""
        project = self._build_simple_project()
        file_path = str(tmp_path / "project.py")
        project_to_code(project, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        namespace = {}
        exec(code, namespace)

        recreated = namespace["project"]
        assert isinstance(recreated, Project)
        assert recreated.name == "TestProject"

    def test_project_with_domain_model_and_agent_execs(self, tmp_path):
        """A project export with a structural model AND an agent (with a GUI) is valid Python.

        The agent section sits mid-file, so it must not carry ``from __future__`` imports,
        and its embedded GUI must not open a new ``GUI MODEL`` section.
        """
        domain_project = self._build_simple_project()
        agent = TestAgentModelBuilderLiveTesting._build_agent()
        project = Project(
            name="AgentProject", models=[*domain_project.models, agent], owner="tester",
            metadata=Metadata(description="Domain + agent"),
        )
        file_path = str(tmp_path / "project.py")
        project_to_code(project, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        assert "from __future__" not in code
        assert code.count("GUI MODEL") == 0
        namespace = {}
        exec(compile(code, file_path, "exec"), namespace)
        recreated = namespace["project"]
        assert isinstance(recreated, Project)
        restored_agent = next(m for m in recreated.models if isinstance(m, Agent))
        assert set(restored_agent.gui_models) == {"signup"}
        assert any(isinstance(m, DomainModel) for m in recreated.models)

    def test_multi_model_project(self, tmp_path):
        """Project with multiple domain models generates suffixed variable names."""
        cls1 = Class(name="Alpha")
        dm1 = DomainModel(name="Model1", types={cls1}, associations=set())

        cls2 = Class(name="Beta")
        dm2 = DomainModel(name="Model2", types={cls2}, associations=set())

        meta = Metadata(description="Multi-model project")
        project = Project(
            name="MultiProject",
            models=[dm1, dm2],
            owner="tester",
            metadata=meta,
        )

        file_path = str(tmp_path / "multi.py")
        project_to_code(project, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        compile(code, file_path, "exec")
        # With multiple domain models, variable names get numeric suffixes
        assert "domain_model_1" in code
        assert "domain_model_2" in code

    @pytest.mark.parametrize(
        ("model_class", "heading"),
        [
            (ComponentModel, "COMPONENT"),
            (DeploymentModel, "DEPLOYMENT"),
        ],
    )
    def test_multiline_diagram_names_keep_project_python_valid(
        self, tmp_path, model_class, heading
    ):
        project = Project(
            name="MultilineProject",
            models=[
                model_class(name="First\nline"),
                model_class(name="Second"),
            ],
            metadata=Metadata(description=""),
        )
        path = tmp_path / f"{heading.lower()}_project.py"

        project_to_code(project, str(path))
        source = path.read_text(encoding="utf-8")

        ast.parse(source)
        assert f'# {heading} MODEL 1: "First line" #' in source
        assert f'# {heading} MODEL 2: "Second" #' in source

    def test_project_with_state_machine(self, tmp_path):
        """Project containing a StateMachine generates state machine code."""
        sm = StateMachine(name="SimpleSM")
        sm.new_state("Init", initial=True)

        cls = Class(name="Foo")
        dm = DomainModel(name="FooModel", types={cls}, associations=set())

        meta = Metadata(description="SM project")
        project = Project(
            name="SMProject",
            models=[dm, sm],
            owner="tester",
            metadata=meta,
        )

        file_path = str(tmp_path / "sm_proj.py")
        project_to_code(project, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        compile(code, file_path, "exec")
        assert "SimpleSM" in code
        assert "StateMachine" in code

    def test_project_with_quantum(self, tmp_path):
        """Project containing a QuantumCircuit generates quantum code."""
        qc = QuantumCircuit(name="SimpleQC", qubits=2)
        qc.add_operation(HadamardGate(target_qubit=0))

        cls = Class(name="Bar")
        dm = DomainModel(name="BarModel", types={cls}, associations=set())

        meta = Metadata(description="Quantum project")
        project = Project(
            name="QProject",
            models=[dm, qc],
            owner="tester",
            metadata=meta,
        )

        file_path = str(tmp_path / "q_proj.py")
        project_to_code(project, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        compile(code, file_path, "exec")
        assert "SimpleQC" in code
        assert "QuantumCircuit" in code

    def test_project_with_bpmn(self, tmp_path):
        """Project containing a BPMNModel generates a '# BPMN MODEL #' section
        that round-trips through exec()."""
        bpmn = _poolless_model()

        cls = Class(name="Baz")
        dm = DomainModel(name="BazModel", types={cls}, associations=set())

        meta = Metadata(description="BPMN project")
        project = Project(
            name="BPMNProject",
            models=[dm, bpmn],
            owner="tester",
            metadata=meta,
        )

        file_path = str(tmp_path / "bpmn_proj.py")
        project_to_code(project, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        compile(code, file_path, "exec")
        assert "BPMN MODEL" in code
        assert "Poolless" in code

        namespace = {}
        exec(code, namespace)

        recreated = namespace["project"]
        assert isinstance(recreated, Project)
        assert any(isinstance(m, BPMNModel) for m in recreated.models)

    def test_several_bpmn_models_keep_their_titles(self, tmp_path):
        """With more than one BPMN model each section carries a numbered,
        titled header, which project_to_json reads back as the diagram title."""
        from tests.bpmn_models import _gateway_model
        from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.project_converter import (
            project_to_json,
        )
        first, second = _poolless_model(), _gateway_model()
        first.name, second.name = "OrderFlow", "Approval"
        project = Project(name="Flows", models=[DomainModel(name="D", types={Class(name="C")}), first, second],
                          owner="tester", metadata=Metadata(description="two flows"))

        file_path = str(tmp_path / "flows.py")
        project_to_code(project, file_path)
        with open(file_path, "r", encoding="utf-8") as f:
            diagrams = project_to_json(f.read())["diagrams"]["BPMN"]

        assert [d["title"] for d in diagrams] == ["OrderFlow", "Approval"]
        assert all(d["model"]["nodes"] for d in diagrams)

    def test_owner_in_code(self, tmp_path):
        """Owner field appears in generated project code."""
        project = self._build_simple_project()
        file_path = str(tmp_path / "project.py")
        project_to_code(project, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        assert "tester" in code

    def test_metadata_in_code(self, tmp_path):
        """Project metadata appears in generated code."""
        project = self._build_simple_project()
        file_path = str(tmp_path / "project.py")
        project_to_code(project, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        assert "Test project" in code

    def test_project_multiple_object_models_are_exported(self, tmp_path):
        """Regression for WME #161.

        A project with ONE domain model and MULTIPLE object models must export
        every object model to the generated BUML Python file. Previously the
        "standalone object models" loop gated on a non-existent
        ``ObjectModel.domain_model`` attribute, so all object models were
        silently dropped (JSON export was fine; only the .py export lost them).
        """
        # --- Domain model: Library + Book -------------------------------
        title = Property(name="title", type=StringType)
        pages = Property(name="pages", type=IntegerType)
        book = Class(name="Book", attributes={title, pages})
        lib_name = Property(name="name", type=StringType)
        library = Class(name="Library", attributes={lib_name})
        dm = DomainModel(name="LibraryModel", types={library, book}, associations=set())

        # --- Two distinct object models over that same domain -----------
        book_one = Object(
            name="BookOne",
            classifier=book,
            slots=[
                AttributeLink(attribute=title, value=DataValue(classifier=StringType, value="Book One")),
                AttributeLink(attribute=pages, value=DataValue(classifier=IntegerType, value=100)),
            ],
        )
        om1 = ObjectModel(name="ObjectModelOne", objects={book_one})

        book_two = Object(
            name="BookTwo",
            classifier=book,
            slots=[
                AttributeLink(attribute=title, value=DataValue(classifier=StringType, value="Book Two")),
                AttributeLink(attribute=pages, value=DataValue(classifier=IntegerType, value=200)),
            ],
        )
        om2 = ObjectModel(name="ObjectModelTwo", objects={book_two})

        meta = Metadata(description="Multi object-model project")
        project = Project(
            name="MultiObjectProject",
            models=[dm, om1, om2],
            owner="tester",
            metadata=meta,
        )

        file_path = str(tmp_path / "multi_object.py")
        project_to_code(project, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        # Both object models must be emitted as ObjectModel(...) definitions...
        assert code.count("ObjectModel(") == 2
        # ...and both must be referenced in the final Project(models=[...]) list.
        assert "object_model_1" in code
        assert "object_model_2" in code

        # The generated file must be valid, runnable Python that reconstructs a
        # project holding BOTH object models (i.e. nothing was dropped).
        compile(code, file_path, "exec")
        namespace: dict = {}
        exec(code, namespace)
        recreated = namespace["project"]
        assert isinstance(recreated, Project)
        object_models = [m for m in recreated.models if isinstance(m, ObjectModel)]
        assert len(object_models) == 2

    def test_object_names_with_spaces_and_colons_roundtrip(self, tmp_path):
        """Object names are user text: ``"my Book : Book"`` must not leak into
        an identifier. The exported file must compile, and the link and the
        ObjectModel must reference the same sanitized variables."""
        from besser.BUML.metamodel.object import Link, LinkEnd

        title = Property(name="title", type=StringType)
        book = Class(name="Book", attributes={title})
        library = Class(name="Library", attributes=set())
        book_end = Property(name="books", type=book, multiplicity=Multiplicity(0, "*"))
        library_end = Property(name="library", type=library, multiplicity=Multiplicity(1, 1))
        holds = BinaryAssociation(name="holds", ends={book_end, library_end})
        dm = DomainModel(name="LibraryModel", types={library, book}, associations={holds})

        my_book = Object(
            name="my Book : Book",
            classifier=book,
            slots=[AttributeLink(attribute=title, value=DataValue(classifier=StringType, value="1984"))],
        )
        # Linked objects: the metamodel derives the re-created Link's name
        # from both object names, and NamedElement forbids spaces there, so
        # these use colons/dots only.
        city_lib = Object(name="cityLib:Library", classifier=library)
        other_book = Object(name="book.2:Book", classifier=book)
        Link(name="holds_link", association=holds, connections=[
            LinkEnd(name="library", association_end=library_end, object=city_lib),
            LinkEnd(name="books", association_end=book_end, object=other_book),
        ])
        om = ObjectModel(name="Instances", objects={my_book, city_lib, other_book})

        file_path = str(tmp_path / "odd_object_names.py")
        project_to_code(Project(
            name="OddNames", models=[dm, om], owner="tester", metadata=Metadata(description="odd names"),
        ), file_path)
        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        compile(code, file_path, "exec")
        assert "my_book_book_obj = " in code
        assert 'citylib_library_obj.add_link(book_2_book_obj, "books", name="holds_link")' in code

        namespace: dict = {}
        exec(code, namespace)
        recreated = next(m for m in namespace["project"].models if isinstance(m, ObjectModel))
        assert {obj.name for obj in recreated.objects} == {"my Book : Book", "cityLib:Library", "book.2:Book"}
        assert len(recreated.links) == 1

    def test_project_multiple_object_models_roundtrip_no_empty_diagrams(self, tmp_path):
        """Regression for the WME #161 follow-up (round-trip import).

        Re-importing the exported ``.py`` must yield EXACTLY the object models it
        contains — not extra empty ones. ``project_builder`` used to emit both a
        ``# OBJECT MODEL N #`` section header AND the ``# OBJECT MODEL #`` banner
        per model; the importer's section splitter matched both, so every model
        produced one real object diagram plus a spurious import-only (empty) one.
        The builder now writes a single numbered+titled banner per model.
        """
        import re
        from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.project_converter import (
            project_to_json,
        )

        title = Property(name="title", type=StringType)
        pages = Property(name="pages", type=IntegerType)
        book = Class(name="Book", attributes={title, pages})
        library = Class(name="Library", attributes={Property(name="name", type=StringType)})
        dm = DomainModel(name="LibraryModel", types={library, book}, associations=set())

        om1 = ObjectModel(name="ObjectModelOne", objects={Object(
            name="BookOne", classifier=book,
            slots=[AttributeLink(attribute=title, value=DataValue(classifier=StringType, value="Book One")),
                   AttributeLink(attribute=pages, value=DataValue(classifier=IntegerType, value=100))])})
        om2 = ObjectModel(name="ObjectModelTwo", objects={Object(
            name="BookTwo", classifier=book,
            slots=[AttributeLink(attribute=title, value=DataValue(classifier=StringType, value="Book Two")),
                   AttributeLink(attribute=pages, value=DataValue(classifier=IntegerType, value=200))])})

        project = Project(name="MultiObjectProject", models=[dm, om1, om2], owner="tester",
                          metadata=Metadata(description="roundtrip"))

        file_path = str(tmp_path / "multi_object_roundtrip.py")
        project_to_code(project, file_path)
        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        # Exactly one "# OBJECT MODEL ... #" banner per object model (no duplicate).
        headers = re.findall(r'#\s*OBJECT\s+MODEL[^\n#]*#', code, flags=re.IGNORECASE)
        assert len(headers) == 2, headers

        result = project_to_json(code)
        object_diagrams = result["diagrams"].get("ObjectDiagram", [])
        # Exactly two object diagrams come back — no spurious empty ones.
        assert len(object_diagrams) == 2
        # Object-model names survive the round-trip.
        assert {d["title"] for d in object_diagrams} == {"ObjectModelOne", "ObjectModelTwo"}
        # Each diagram carries real content, not an empty import-only shell.
        for d in object_diagrams:
            assert d["model"]["nodes"], f"object diagram {d['title']!r} came back empty"


# ---------------------------------------------------------------------------
# domain_model_builder: advanced scenarios
# ---------------------------------------------------------------------------
class TestDomainModelBuilderAdvanced:
    """Additional domain model builder tests for edge cases."""

    def test_empty_model_compiles(self, tmp_path):
        """A model with no classes or associations generates syntactically valid code."""
        model = DomainModel(name="EmptyModel", types=set(), associations=set())
        file_path = str(tmp_path / "empty.py")
        domain_model_to_code(model, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        # Generated code must at least compile
        compile(code, file_path, "exec")
        # Note: exec() currently fails because the builder emits types={}
        # (a dict literal) instead of set() for empty type collections.
        # This is a known limitation of the builder.

    def test_single_class_model(self, tmp_path):
        """A model with a single class (no associations) roundtrips correctly."""
        cls = Class(name="Singleton")
        model = DomainModel(name="SingleModel", types={cls}, associations=set())
        file_path = str(tmp_path / "single.py")
        domain_model_to_code(model, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        namespace = {}
        exec(code, namespace)
        recreated = namespace["domain_model"]
        assert recreated.name == "SingleModel"
        class_names = {c.name for c in recreated.get_classes()}
        assert "Singleton" in class_names

    def test_private_visibility_property(self, tmp_path):
        """Private attributes have visibility='private' in generated code."""
        prop = Property(name="secret", type=StringType, visibility="private")
        cls = Class(name="Vault", attributes={prop})
        model = DomainModel(name="PrivModel", types={cls}, associations=set())

        file_path = str(tmp_path / "priv.py")
        domain_model_to_code(model, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        assert 'visibility="private"' in code

    def test_default_value_string(self, tmp_path):
        """String default values are generated correctly."""
        prop = Property(name="status", type=StringType, default_value="active")
        cls = Class(name="Task", attributes={prop})
        model = DomainModel(name="DefaultModel", types={cls}, associations=set())

        file_path = str(tmp_path / "default.py")
        domain_model_to_code(model, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        assert 'default_value="active"' in code

    def test_default_value_numeric(self, tmp_path):
        """Numeric default values are generated correctly."""
        prop = Property(name="count", type=IntegerType, default_value=42)
        cls = Class(name="Counter", attributes={prop})
        model = DomainModel(name="NumDefaultModel", types={cls}, associations=set())

        file_path = str(tmp_path / "num_default.py")
        domain_model_to_code(model, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        assert "default_value=42" in code

    def test_composite_association(self, tmp_path):
        """Composite associations have is_composite=True in generated code."""
        parent = Class(name="Parent")
        child = Class(name="Child")

        parent_end = Property(
            name="parent", type=parent,
            multiplicity=Multiplicity(1, 1),
        )
        children_end = Property(
            name="children", type=child,
            multiplicity=Multiplicity(0, "*"),
            is_composite=True,
        )
        assoc = BinaryAssociation(name="parent_children", ends={parent_end, children_end})

        model = DomainModel(
            name="CompositeModel",
            types={parent, child},
            associations={assoc},
        )

        file_path = str(tmp_path / "composite.py")
        domain_model_to_code(model, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        assert "is_composite=True" in code

    def test_non_navigable_end(self, tmp_path):
        """Non-navigable association ends include is_navigable=False."""
        a = Class(name="A")
        b = Class(name="B")

        end_a = Property(name="a", type=a, multiplicity=Multiplicity(1, 1), is_navigable=False)
        end_b = Property(name="b", type=b, multiplicity=Multiplicity(0, "*"))
        assoc = BinaryAssociation(name="a_b_assoc", ends={end_a, end_b})

        model = DomainModel(name="NavModel", types={a, b}, associations={assoc})

        file_path = str(tmp_path / "nav.py")
        domain_model_to_code(model, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        assert "is_navigable=False" in code

    def test_navigability_roundtrip_exec(self, tmp_path):
        """Per-end navigability survives DomainModel -> code -> exec() for plain and composite associations."""
        a = Class(name="A")
        b = Class(name="B")
        one_way = BinaryAssociation(name="a_b_assoc", ends={
            Property(name="a", type=a, multiplicity=Multiplicity(1, 1), is_navigable=False),
            Property(name="b", type=b, multiplicity=Multiplicity(0, "*")),
        })
        # Composition whose composite (whole) end is non-navigable; the part end stays navigable.
        composition = BinaryAssociation(name="a_parts", ends={
            Property(name="whole", type=a, multiplicity=Multiplicity(1, 1), is_composite=True, is_navigable=False),
            Property(name="parts", type=b, multiplicity=Multiplicity(0, "*")),
        })
        model = DomainModel(name="NavModel", types={a, b}, associations={one_way, composition})

        file_path = str(tmp_path / "nav_roundtrip.py")
        domain_model_to_code(model, file_path)
        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()
        namespace = {}
        exec(code, namespace)

        recreated = namespace["domain_model"]
        ends = {end.name: end for assoc in recreated.associations for end in assoc.ends}
        assert ends["a"].is_navigable is False
        assert ends["b"].is_navigable is True
        assert ends["whole"].is_navigable is False and ends["whole"].is_composite is True
        assert ends["parts"].is_navigable is True and ends["parts"].is_composite is False
        assert recreated.validate(raise_exception=False)["success"] is True

    def test_constraint_generated(self, tmp_path):
        """OCL constraints appear in the generated code."""
        cls = Class(name="Order")
        prop = Property(name="total", type=FloatType)
        cls.attributes = {prop}

        # The metamodel rejects hyphens in names, so use underscores
        constraint = Constraint(
            name="positive_total",
            context=cls,
            expression="self.total > 0",
            language="OCL",
        )

        model = DomainModel(
            name="ConstraintModel",
            types={cls},
            associations=set(),
            constraints={constraint},
        )

        file_path = str(tmp_path / "constraint.py")
        domain_model_to_code(model, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        compile(code, file_path, "exec")
        assert "positive_total" in code
        assert "self.total > 0" in code

    def test_method_with_implementation_type(self, tmp_path):
        """Methods with implementation_type are generated correctly."""
        method = Method(
            name="calculate",
            type=IntegerType,
            implementation_type=MethodImplementationType.CODE,
        )
        method.code = "return 42"

        cls = Class(name="Calculator", methods={method})
        model = DomainModel(name="ImplModel", types={cls}, associations=set())

        file_path = str(tmp_path / "impl.py")
        domain_model_to_code(model, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        assert "MethodImplementationType.CODE" in code
        assert "return 42" in code

    def test_method_with_neural_network_implementation(self, tmp_path):
        """NN-implemented methods keep their type and link to the project's NN variable."""
        method = Method(
            name="predict",
            type=StringType,
            implementation_type=MethodImplementationType.NEURAL_NETWORK,
        )
        cls = Class(name="Classifier", methods={method})
        model = DomainModel(name="NNImplModel", types={cls}, associations=set())

        file_path = str(tmp_path / "nn_impl.py")
        domain_model_to_code(model, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()

        compile(code, file_path, "exec")
        assert "implementation_type=MethodImplementationType.NEURAL_NETWORK" in code
        assert ".neural_network = nn_model" in code


# ---------------------------------------------------------------------------
# nn_model_builder.py
# ---------------------------------------------------------------------------
from besser.BUML.metamodel.nn import (
    NN, Conv1D, Conv2D, Conv3D, PoolingLayer,
    SimpleRNNLayer, LSTMLayer, GRULayer,
    LinearLayer, FlattenLayer, EmbeddingLayer,
    DropoutLayer, LayerNormLayer, BatchNormLayer,
    TensorOp, Configuration, Dataset, Image,
)
from besser.utilities.buml_code_builder.nn_model_builder import nn_model_to_code


class TestNNModelBuilder:
    """Tests for nn_model_to_code."""

    @staticmethod
    def _build_simple_nn():
        nn = NN(name="SimpleNet")
        nn.add_layer(Conv2D(name="c1", kernel_dim=[3, 3], out_channels=16, actv_func="relu"))
        nn.add_layer(FlattenLayer(name="f1"))
        nn.add_layer(LinearLayer(name="l1", out_features=10))
        return nn

    def test_generates_valid_python(self, tmp_path):
        """Generated NN code compiles."""
        nn = self._build_simple_nn()
        file_path = str(tmp_path / "nn.py")
        nn_model_to_code(nn, file_path)
        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()
        compile(code, file_path, "exec")

    def test_roundtrip_exec(self, tmp_path):
        """Generated code produces an NN when executed."""
        nn = self._build_simple_nn()
        file_path = str(tmp_path / "nn.py")
        nn_model_to_code(nn, file_path)
        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()
        namespace = {}
        exec(code, namespace)
        recreated = namespace["simplenet"]
        assert isinstance(recreated, NN)
        assert recreated.name == "SimpleNet"
        assert len(recreated.modules) == 3

    def test_configuration_emitted(self, tmp_path):
        """Configuration is written and attached via add_configuration."""
        nn = self._build_simple_nn()
        nn.add_configuration(Configuration(
            batch_size=32, epochs=10, learning_rate=0.001,
            optimizer="adam", loss_function="crossentropy", metrics=["accuracy"],
        ))
        file_path = str(tmp_path / "nn.py")
        nn_model_to_code(nn, file_path)
        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()
        assert "Configuration(" in code
        assert "add_configuration(config)" in code

    def test_train_dataset_emitted(self, tmp_path):
        """Training dataset with an Image is written and attached via add_train_data."""
        nn = self._build_simple_nn()
        image = Image(shape=[32, 32, 3], normalize=False)
        nn.add_train_data(Dataset(
            name="train", path_data="/data/train",
            task_type="multi_class", input_format="images", image=image,
        ))
        file_path = str(tmp_path / "nn.py")
        nn_model_to_code(nn, file_path)
        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()
        assert "Image(shape=[32, 32, 3]" in code
        assert "Dataset(" in code
        assert "add_train_data(train_data)" in code

    def test_test_dataset_emitted(self, tmp_path):
        """Minimal test dataset (no image) is written and attached via add_test_data."""
        nn = self._build_simple_nn()
        nn.add_test_data(Dataset(name="test", path_data="/data/test"))
        file_path = str(tmp_path / "nn.py")
        nn_model_to_code(nn, file_path)
        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()
        assert "Dataset(name='test'" in code
        assert "add_test_data(test_data)" in code
        assert "image=image" not in code

    @staticmethod
    def _nn_imports_block(code: str) -> str:
        """Return the body of the first `from besser.BUML.metamodel.nn import (...)` block."""
        marker = "from besser.BUML.metamodel.nn import ("
        start = code.index(marker) + len(marker)
        end = code.index(")", start)
        return code[start:end]

    def test_dataset_imports_emitted(self, tmp_path):
        """Dataset and Image are present in the generated imports when needed."""
        nn = self._build_simple_nn()
        nn.add_train_data(Dataset(
            name="t", path_data="/d", input_format="images",
            image=Image(shape=[8, 8, 3], normalize=True),
        ))
        file_path = str(tmp_path / "nn.py")
        nn_model_to_code(nn, file_path)
        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()
        imports = self._nn_imports_block(code)
        assert "Dataset" in imports
        assert "Image" in imports

    def test_no_dataset_no_dataset_import(self, tmp_path):
        """When NN has no datasets, Dataset/Image are not imported."""
        nn = self._build_simple_nn()
        file_path = str(tmp_path / "nn.py")
        nn_model_to_code(nn, file_path)
        with open(file_path, "r", encoding="utf-8") as f:
            code = f.read()
        imports = self._nn_imports_block(code)
        assert "Dataset" not in imports
        assert "Image" not in imports

    # ------------------------------------------------------------------ #
    # Exec-round-trip coverage per layer class                            #
    # ------------------------------------------------------------------ #
    # Each test constructs an NN with one instance of the layer, serializes
    # via nn_model_to_code, then exec()'s the output and asserts the layer
    # survived. Regression guard against any future emitter change that
    # drops required kwargs or generates syntactically invalid Python for
    # a specific class.

    @staticmethod
    def _exec_and_get_nn(tmp_path, nn):
        path = str(tmp_path / f"nn_{nn.name}.py")
        nn_model_to_code(nn, path)
        with open(path, "r", encoding="utf-8") as f:
            code = f.read()
        ns: dict = {}
        exec(code, ns)
        # The main NN binding matches _name_to_var(nn.name); with safe_var_name
        # this is the lowercase identifier form of nn.name.
        candidates = [v for v in ns.values() if isinstance(v, NN) and v.name == nn.name]
        assert candidates, f"No NN named {nn.name!r} in exec namespace"
        return candidates[0]

    def test_conv1d_exec_roundtrip(self, tmp_path):
        nn = NN(name="Conv1DNet")
        nn.add_layer(Conv1D(name="c", kernel_dim=[3], out_channels=8))
        out = self._exec_and_get_nn(tmp_path, nn)
        assert any(type(m).__name__ == "Conv1D" for m in out.modules)

    def test_conv3d_exec_roundtrip(self, tmp_path):
        nn = NN(name="Conv3DNet")
        nn.add_layer(Conv3D(name="c", kernel_dim=[3, 3, 3], out_channels=4))
        out = self._exec_and_get_nn(tmp_path, nn)
        assert any(type(m).__name__ == "Conv3D" for m in out.modules)

    def test_pooling_exec_roundtrip(self, tmp_path):
        nn = NN(name="PoolNet")
        nn.add_layer(PoolingLayer(
            name="p", pooling_type="max", dimension="2D", kernel_dim=[2, 2],
        ))
        out = self._exec_and_get_nn(tmp_path, nn)
        assert any(type(m).__name__ == "PoolingLayer" for m in out.modules)

    def test_rnn_variants_exec_roundtrip(self, tmp_path):
        nn = NN(name="RNNs")
        nn.add_layer(SimpleRNNLayer(name="r", hidden_size=8))
        nn.add_layer(LSTMLayer(name="l", hidden_size=16))
        nn.add_layer(GRULayer(name="g", hidden_size=32))
        out = self._exec_and_get_nn(tmp_path, nn)
        names = {type(m).__name__ for m in out.modules}
        assert {"SimpleRNNLayer", "LSTMLayer", "GRULayer"} <= names

    def test_embedding_dropout_exec_roundtrip(self, tmp_path):
        nn = NN(name="EmbDrop")
        nn.add_layer(EmbeddingLayer(name="emb", num_embeddings=1000, embedding_dim=64))
        nn.add_layer(DropoutLayer(name="drop", rate=0.5))
        out = self._exec_and_get_nn(tmp_path, nn)
        names = {type(m).__name__ for m in out.modules}
        assert "EmbeddingLayer" in names and "DropoutLayer" in names

    def test_norm_layers_exec_roundtrip(self, tmp_path):
        nn = NN(name="Norms")
        nn.add_layer(LayerNormLayer(name="ln", normalized_shape=[32]))
        nn.add_layer(BatchNormLayer(name="bn", num_features=32, dimension="2D"))
        out = self._exec_and_get_nn(tmp_path, nn)
        names = {type(m).__name__ for m in out.modules}
        assert {"LayerNormLayer", "BatchNormLayer"} <= names

    # ------------------------------------------------------------------ #
    # Regression: attributes set in plain Python must survive the builder  #
    # ------------------------------------------------------------------ #
    # The "was this explicitly set?" sidecar is only ever populated by the
    # web editor's JSON importer. Everything else -- hand-written BUML, the
    # BUML AST parser behind /get-json-model -- leaves it empty, so the
    # builder has to fall back to comparing each value against the default
    # declared by the metamodel constructor.

    def test_conv2d_explicit_attributes_survive_without_sidecar(self, tmp_path):
        """All nine non-default Conv2D kwargs must reach the generated call.

        Before the default-comparison fallback this emitted only
        ``Conv2D(name='c1', kernel_dim=[3, 3], out_channels=8,
        stride_dim=[1, 1])`` -- seven of nine kwargs silently dropped.
        """
        nn = NN(name="ConvRepro")
        nn.add_layer(Conv2D(
            name="c1", kernel_dim=[3, 3], out_channels=8, bias=False,
            permute_in=True, permute_out=True, is_layer_call=True,
            dilation=[2, 2], groups=4, input_reused=True,
        ))
        path = str(tmp_path / "conv_repro.py")
        nn_model_to_code(nn, path)
        with open(path, "r", encoding="utf-8") as f:
            code = f.read()
        for fragment in (
            "name='c1'", "kernel_dim=[3, 3]", "out_channels=8", "bias=False",
            "permute_in=True", "permute_out=True", "is_layer_call=True",
            "dilation=[2, 2]", "groups=4", "input_reused=True",
        ):
            assert fragment in code, f"{fragment} missing from generated code"

        out = self._exec_and_get_nn(tmp_path, nn)
        conv = out.modules[0]
        assert conv.bias is False
        assert conv.permute_in is True
        assert conv.permute_out is True
        assert conv.is_layer_call is True
        assert conv.dilation == [2, 2]
        assert conv.groups == 4
        assert conv.input_reused is True

    def test_conv2d_defaults_are_not_emitted(self, tmp_path):
        """The fallback must stay quiet for values left at their default,
        otherwise every generated call turns into noise."""
        nn = NN(name="ConvDefaults")
        nn.add_layer(Conv2D(name="c1", kernel_dim=[3, 3], out_channels=8))
        path = str(tmp_path / "conv_defaults.py")
        nn_model_to_code(nn, path)
        with open(path, "r", encoding="utf-8") as f:
            code = f.read()
        for fragment in ("bias=", "permute_in=", "permute_out=",
                         "is_layer_call=", "groups=", "input_reused="):
            assert fragment not in code, f"default {fragment} should not be emitted"

    def test_embedding_and_dropout_permute_flags_emitted(self, tmp_path):
        """_write_embedding / _write_dropout never emitted permute_in and
        permute_out, although both are real constructor parameters."""
        nn = NN(name="PermuteFlags")
        nn.add_layer(EmbeddingLayer(
            name="emb", num_embeddings=10, embedding_dim=4,
            permute_in=True, permute_out=True,
        ))
        nn.add_layer(DropoutLayer(
            name="drop", rate=0.25, dimension="1D",
            permute_in=True, permute_out=True,
        ))
        out = self._exec_and_get_nn(tmp_path, nn)
        emb, drop = out.modules[0], out.modules[1]
        assert (emb.permute_in, emb.permute_out) == (True, True)
        assert (drop.permute_in, drop.permute_out) == (True, True)
        assert drop.dimension == "1D"

    def test_batch_norm_permute_flags_emitted(self, tmp_path):
        """BatchNormLayer gained permute_in/permute_out in the metamodel."""
        nn = NN(name="BNPermute")
        nn.add_layer(BatchNormLayer(
            name="bn", num_features=8, dimension="2D",
            permute_in=True, permute_out=True, affine=False, eps=0.001,
        ))
        out = self._exec_and_get_nn(tmp_path, nn)
        bn = out.modules[0]
        assert (bn.permute_in, bn.permute_out) == (True, True)
        assert bn.affine is False
        assert bn.eps == 0.001

    def test_rnn_non_default_attributes_survive(self, tmp_path):
        """LSTM flags that only differ from their defaults (no sidecar entry)."""
        nn = NN(name="LSTMFlags")
        nn.add_layer(LSTMLayer(
            name="lstm", hidden_size=8, bidirectional=True, dropout=0.3,
            batch_first=False, bias=False, cell_unused=True,
        ))
        out = self._exec_and_get_nn(tmp_path, nn)
        lstm = out.modules[0]
        assert lstm.bidirectional is True
        assert lstm.dropout == 0.3
        assert lstm.batch_first is False
        assert lstm.bias is False
        assert lstm.cell_unused is True

    def test_tensor_op_shape_dim_emitted(self, tmp_path):
        """shape_dim was never written by _write_tensor_op."""
        nn = NN(name="ShapeDimOp")
        nn.add_tensor_op(TensorOp(
            name="op", tns_type="shape_dim", reduce_dim=0, shape_dim=2,
        ))
        out = self._exec_and_get_nn(tmp_path, nn)
        op = out.modules[0]
        assert op.tns_type == "shape_dim"
        assert op.reduce_dim == 0
        assert op.shape_dim == 2

    def test_tensor_op_subscript_indices_survive(self, tmp_path):
        """subscript_indices is a list[dict]; make sure the emitted literal
        both compiles and reproduces the structure."""
        indices = [{"type": "index", "value": 0},
                   {"type": "slice", "start": 1, "stop": 3, "step": None}]
        nn = NN(name="SubscriptOp")
        nn.add_tensor_op(TensorOp(
            name="op", tns_type="subscript", subscript_indices=indices,
        ))
        out = self._exec_and_get_nn(tmp_path, nn)
        assert out.modules[0].subscript_indices == indices

    def test_tensor_op_exec_roundtrip_for_every_tns_type(self, tmp_path):
        """Build one NN per tns_type and assert exec() produces a TensorOp
        with the right type. Regression guard against the per-branch emit
        logic in _write_tensor_op."""
        cases = [
            ("concatenate", {"concatenate_dim": 1, "layers_of_tensors": ["a", "b"]}),
            ("multiply",    {"layers_of_tensors": ["a", "b"]}),
            ("matmultiply", {"layers_of_tensors": ["a", "b"]}),
            ("reshape",     {"layers_of_tensors": ["a"], "reshape_dim": [1, -1]}),
            ("transpose",   {"layers_of_tensors": ["a"], "transpose_dim": [0, 2]}),
            ("permute",     {"permute_dim": [0, 3, 1, 2]}),
        ]
        for tns_type, kwargs in cases:
            nn = NN(name=f"OP_{tns_type}")
            nn.add_tensor_op(TensorOp(name=f"op_{tns_type}", tns_type=tns_type, **kwargs))
            out = self._exec_and_get_nn(tmp_path, nn)
            ops = [m for m in out.modules if type(m).__name__ == "TensorOp"]
            assert ops, f"No TensorOp exec'd for {tns_type}"
            assert ops[0].tns_type == tns_type, (
                f"tns_type mismatch: expected {tns_type}, got {ops[0].tns_type}"
            )

    def test_explicit_but_none_attrs_do_not_emit_empty_strings(self, tmp_path):
        """A field marked explicit while still holding None must be omitted
        by the builder, never emitted as input_var='' / output_var='' /
        dimension='' — the metamodel rejects '' as an identifier, so the
        generated file would fail to exec()."""
        from besser.utilities.buml_code_builder.nn_explicit_attrs import (
            mark_explicit,
        )

        nn = NN(name="ExplicitNone")
        layer = EmbeddingLayer(name="e1", num_embeddings=10, embedding_dim=4)
        for attr in ("input_var", "output_var"):
            mark_explicit(layer, attr)
        nn.add_layer(layer)
        drop = DropoutLayer(name="d1", rate=0.5)
        for attr in ("dimension", "input_var", "output_var"):
            mark_explicit(drop, attr)
        nn.add_layer(drop)
        op = TensorOp(name="r1", tns_type="repeat", repeat_dim=[2],
                      layers_of_tensors=["e1"])
        for attr in ("input_var", "output_var"):
            mark_explicit(op, attr)
        nn.add_tensor_op(op)

        path = str(tmp_path / f"nn_{nn.name}.py")
        nn_model_to_code(nn, path)
        with open(path, "r", encoding="utf-8") as f:
            code = f.read()
        assert "input_var=''" not in code
        assert "output_var=''" not in code
        assert "dimension=''" not in code

        out = self._exec_and_get_nn(tmp_path, nn)
        assert {type(m).__name__ for m in out.modules} == {
            "EmbeddingLayer", "DropoutLayer", "TensorOp"}
