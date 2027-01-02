import pytest

from besser.BUML.metamodel.structural import *
from besser.BUML.notations.action_language.ActionLanguageASTBuilder import parse_bal
from besser.generators.action_language.PythonGenerator import bal_to_python
from besser.generators.action_language.RESTGenerator import bal_to_rest


def get_model() -> DomainModel:
    # Classes
    Book = Class(name="Book")
    Library = Class(name="Library")
    Author = Class(name="Author")

    # Book class attributes and methods
    Book_title: Property = Property(name="title", type=StringType)
    Book_pages: Property = Property(name="pages", type=IntegerType)
    Book_stock: Property = Property(name="stock", type=IntegerType)
    Book_price: Property = Property(name="price", type=FloatType)
    Book_release: Property = Property(name="release", type=DateType)
    Book_time: Property = Property(name="time", type=TimeType)
    Book_m_decrease_stock: Method = Method(name="decrease_stock", parameters={Parameter(name='qty', type=IntegerType)}, implementation_type=MethodImplementationType.NONE)

    Book.attributes={Book_title, Book_release, Book_pages, Book_stock, Book_time, Book_price}
    Book.methods={Book_m_decrease_stock}

    # Library class attributes and methods
    Library_name: Property = Property(name="name", type=StringType)
    Library.attributes={Library_name}

    # Author class attributes and methods
    Author_name: Property = Property(name="name", type=StringType)
    Author.attributes={Author_name}

    # Relationships
    books: BinaryAssociation = BinaryAssociation(
        name="books",
        ends={
            Property(name="library", type=Library, multiplicity=Multiplicity(0, 9999)),
            Property(name="books", type=Book, multiplicity=Multiplicity(0, 9999))
        }
    )
    books_1: BinaryAssociation = BinaryAssociation(
        name="books_1",
        ends={
            Property(name="authors", type=Author, multiplicity=Multiplicity(0, 9999)),
            Property(name="books", type=Book, multiplicity=Multiplicity(1, 9999))
        }
    )

    return DomainModel(
        name="Class_Diagram",
        types={Book, Library, Author},
        associations={books, books_1},
        generalizations={},
        metadata=None
    )

def test_REST_API_Generation():
    # setup
    model = get_model()
    library:Class = model.get_type_by_name("Library")
    rename: Method = Method(name="rename",
                            parameters=[
                                Parameter(name='new_name', type=StringType)
                            ],
                            type=None,
                            implementation_type=MethodImplementationType.BAL
                    )
    rename.code = """def rename(new_name:str) -> nothing {
            this.name = new_name;
        }"""
    library.add_method(rename)

    # parse and generate
    function = parse_bal(model, library, rename.code)
    code = bal_to_rest(function, library.name)

    # oracle
    signature = "async def rename(self, new_name: str) -> None :"
    instance_save = "inst_to_update = _library_object"
    update_call = "await update_library(inst_to_update.id, LibraryCreate(name = new_name, books = [x.id for x in inst_to_update.books]), database)"

    # checks
    assert signature in code
    assert instance_save in code
    assert update_call in code


NESTED_LOOPS = """def count_long(min_pages:int) -> int {
    count = 0;
    for(book in this.books){
        for(other in this.books){
            if(book.pages > min_pages){
                count = count + 1;
            }
        }
    }
    return count;
}"""

TWO_ITERATORS = """def count_pairs() -> int {
    count = 0;
    for(first in this.books, second in this.books){
        count = count + 1;
    }
    return count;
}"""


def _generate_twice(code: str, to_text):
    """Two parses of one method, both alive, so no object identity can repeat."""
    model = get_model()
    library: Class = model.get_type_by_name("Library")
    functions = [parse_bal(model, library, code) for _ in range(2)]
    return [to_text(function, library) for function in functions]


@pytest.mark.parametrize("to_text", [
    lambda function, cls: bal_to_rest(function, cls.name),
    lambda function, cls: bal_to_python(function),
], ids=["rest", "python"])
def test_for_loop_code_is_the_same_on_every_parse(to_text):
    """Loop variables were named after the For node's object hash, so each
    generation wrote different code for the same method."""
    first, second = _generate_twice(NESTED_LOOPS, to_text)

    assert first == second
    assert "_book_seq1 = " in first
    assert "_other_seq2 = " in first


@pytest.mark.parametrize("to_text", [
    lambda function, cls: bal_to_rest(function, cls.name),
    lambda function, cls: bal_to_python(function),
], ids=["rest", "python"])
def test_for_loop_iterators_keep_their_written_order(to_text):
    for code in _generate_twice(TWO_ITERATORS, to_text):
        assigned = [line.strip().split(" = ")[0] for line in code.splitlines() if "_seq" in line]
        assert assigned[:2] == ["_first_seq1", "_second_seq1"], code

def test_a_literal_named_like_a_python_keyword_is_read_by_name():
    model = get_model()
    model.types = model.types | {Enumeration("Mood", {EnumerationLiteral("None"), EnumerationLiteral("GOOD")})}
    library = model.get_type_by_name("Library")
    code = "def mood() -> str {{ mood = Mood::{}; return 'x'; }}"
    for literal, expected in (("None", 'Mood["None"]'), ("GOOD", "Mood.GOOD")):
        assert expected in bal_to_rest(parse_bal(model, library, code.format(literal)), library.name)


def test_new_takes_the_inherited_attributes_first():
    """The order was that of a set, so it could change from one generation to the next."""
    child = Class("Novel", {Property("genre", StringType), Property("words", IntegerType)})
    parent = Class("Work", {Property("title", StringType), Property("id", IntegerType)})
    model = DomainModel("M", types={child, parent}, generalizations={Generalization(general=parent, specific=child)})
    code = "def f() -> Novel { return new Novel('Emma', 'romance', 160000); }"
    assert "NovelCreate(title = 'Emma', genre = 'romance', words = 160000)" in bal_to_rest(
        parse_bal(model, child, code), "Novel")


@pytest.mark.parametrize("condition", [
    "!this.pages == 3", '!this.title != "x"', "3 == !this.pages", "(!this.pages == 3) == true",
])
def test_a_negated_value_that_is_no_boolean_is_refused_in_a_comparison(condition):
    """``!`` applies to the next operand only: ``!this.pages == 3`` generated ``(not pages) == 3``, never true."""
    model = get_model()
    book = model.get_class_by_name("Book")
    with pytest.raises(ValueError, match="Sub-expression of a not operator is not a boolean"):
        bal_to_rest(parse_bal(model, book, "def f() -> bool { return " + condition + "; }"), "Book")


@pytest.mark.parametrize("condition, expected", [
    ("!(this.pages == 3)", "(not (_book_object.pages == 3))"),
    ("!(this.pages > 3) == true", "((not (_book_object.pages > 3)) == True)"),
    ("this.title == 3", "(_book_object.title == 3)"),
    ("this.title != null", "(_book_object.title != None)"),
])
def test_a_comparison_of_any_two_values_is_accepted(condition, expected):
    model = get_model()
    book = model.get_class_by_name("Book")
    code = bal_to_rest(parse_bal(model, book, "def f() -> bool { return " + condition + "; }"), "Book")
    assert expected in str(code)
