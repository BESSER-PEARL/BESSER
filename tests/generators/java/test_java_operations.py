"""Operations and attributes of a class: accessors written once, package visibility, several values."""

import subprocess

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DateType, DomainModel, Enumeration, EnumerationLiteral, FloatType, Generalization,
    IntegerType, Method, Multiplicity, Parameter, Property, StringType,
)
from besser.generators.java_classes import JavaGenerator


def _account():
    task = Class("Task")
    account = Class("Account", {Property("name", StringType), Property("balance", FloatType)}, methods={
        Method("getName", type=StringType), Method("setName", parameters=[Parameter("value", StringType)]),
        Method("setBalance", parameters=[Parameter("text", StringType)]),
        Method("addTask", parameters=[Parameter("title", StringType), Parameter("hours", IntegerType)])})
    return DomainModel("Work", types={task, account}, associations={BinaryAssociation("Does", {
        Property("account", account, multiplicity=Multiplicity(1, 1)),
        Property("tasks", task, multiplicity=Multiplicity(0, "*"))})})


def test_an_operation_that_is_an_accessor_is_written_once(tmp_path):
    """One of the same name with other parameters is a method of its own."""
    JavaGenerator(_account(), output_dir=str(tmp_path)).generate()
    code = (tmp_path / "Account.java").read_text(encoding="utf-8")
    assert code.count("getName(") == code.count("setName(") == 1
    assert "public void setBalance(String text)" in code and "public void setBalance(double balance)" in code
    assert "public void addTask(String title, int hours)" in code and "public void addTask(Task task)" in code


def test_the_accessors_compile(tmp_path, javac):
    _compile(_account(), tmp_path, javac)


def _compile(model, tmp_path, javac, **sources):
    JavaGenerator(model, output_dir=str(tmp_path)).generate()
    for name, source in sources.items():
        (tmp_path / f"{name}.java").write_text(source, encoding="utf-8")
    done = subprocess.run([javac, "-d", str(tmp_path / "classes"), *map(str, tmp_path.glob("*.java"))],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr


def _note():
    many = Multiplicity(0, "*")
    color = Enumeration("Color", {EnumerationLiteral("RED")})
    base = Class("Base", {Property("scores", IntegerType, multiplicity=many), Property("days", DateType, multiplicity=many)})
    note = Class("Note", {Property("tags", StringType, multiplicity=many), Property("title", StringType),
                          Property("colors", color, multiplicity=Multiplicity(1, 3))},
                 methods={Method("save", visibility="package"), Method("hide", visibility="private")})
    return DomainModel("Notes", types={color, base, note}, generalizations={Generalization(general=base, specific=note)})


def test_package_visibility_and_several_values(tmp_path):
    """``package`` is no word of Java for a method, and an attribute with several values held one."""
    JavaGenerator(_note(), output_dir=str(tmp_path)).generate()
    code = (tmp_path / "Note.java").read_text(encoding="utf-8")
    assert "\n    void save() {" in code and "\n    private void hide() {" in code
    assert "private List<String> tags;" in code and "private List<Color> colors;" in code
    assert "public List<String> getTags()" in code and "public void setTags(List<String> tags)" in code
    assert "private String title;" in code
    assert "private List<Integer> scores;" in (tmp_path / "Base.java").read_text(encoding="utf-8")


def test_several_values_compile_in_a_class_and_its_parent(tmp_path, javac):
    _compile(_note(), tmp_path, javac, Use="""import java.util.List;
class Use {
    static List<Integer> scores(List<java.time.LocalDate> days) {
        Note note = new Note(List.of("a", "b"), "t", List.of(Color.RED), List.of(1, 2), days);
        note.save();
        return note.getScores();
    }
}
""")
