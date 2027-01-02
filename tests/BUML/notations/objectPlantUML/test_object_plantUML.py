import os

import pytest
from antlr4 import *
from besser.BUML.notations.objectPlantUML.ODLexer import ODLexer
from besser.BUML.notations.objectPlantUML.ODParser import ODParser
from besser.BUML.notations.objectPlantUML.ODListener import ODListener

model_dir = os.path.dirname(os.path.abspath(__file__))
od = os.path.join(model_dir, "libraryObjectDiagram.plantuml")

def test_simple_OD(): 
    all_objs = []
    input_stream = FileStream(od)
    lexer = ODLexer(input_stream)
    stream = CommonTokenStream(lexer)
    parser = ODParser(stream)
    tree = parser.objectDiagram()
    listener = ODListener(all_objs)
    walker = ParseTreeWalker()
    walker.walk(listener, tree)
    assert parser.getNumberOfSyntaxErrors() == 0

def test_number_of_objects():
    all_objs = []
    input_stream = FileStream(od)
    lexer = ODLexer(input_stream)
    stream = CommonTokenStream(lexer)
    parser = ODParser(stream)
    tree = parser.objectDiagram()
    listener = ODListener(all_objs)
    walker = ParseTreeWalker()
    walker.walk(listener, tree)
    assert len(all_objs) == 5

def test_number_of_slots_for_libaray():
    all_objs = []
    input_stream = FileStream(od)
    lexer = ODLexer(input_stream)
    stream = CommonTokenStream(lexer)
    parser = ODParser(stream)
    tree = parser.objectDiagram()
    listener = ODListener(all_objs)
    walker = ParseTreeWalker()
    walker.walk(listener, tree)
    assert len(all_objs[0].slots) == 2

def test_number_of_slots_for_libaray1():
    all_objs = []
    input_stream = FileStream(od)
    lexer = ODLexer(input_stream)
    stream = CommonTokenStream(lexer)
    parser = ODParser(stream)
    tree = parser.objectDiagram()
    listener = ODListener(all_objs)
    walker = ParseTreeWalker()
    walker.walk(listener, tree)
    assert len(all_objs[1].slots) == 3

def test_number_of_slots_for_book():
    all_objs = []
    input_stream = FileStream(od)
    lexer = ODLexer(input_stream)
    stream = CommonTokenStream(lexer)
    parser = ODParser(stream)
    tree = parser.objectDiagram()
    listener = ODListener(all_objs)
    walker = ParseTreeWalker()
    walker.walk(listener, tree)
    assert len(all_objs[2].slots) == 2

def _read(text):
    objects = []
    parser = ODParser(CommonTokenStream(ODLexer(InputStream(text))))
    tree = parser.objectDiagram()
    assert parser.getNumberOfSyntaxErrors() == 0
    ParseTreeWalker().walk(ODListener(objects), tree)
    return {obj.name_: obj for obj in objects}


def test_a_link_without_a_name_is_read():
    found = _read("@startuml Object ada Object dune ada -- dune @enduml")
    assert [link.name for link in found["ada"].links] == ["ada_dune"]


def test_the_name_of_a_link_may_hold_a_colon():
    found = _read('@startuml Object ada Object dune ada -- dune : "wrote: 1965" @enduml')
    assert [link.name for link in found["dune"].links] == ["wrote:_1965"]


def test_the_class_of_an_object_and_its_booleans_are_read():
    found = _read("@startuml Object ada : Author { alive : true } Object bob : Author Object odd @enduml")
    assert found["ada"].classifier.name == "Author"
    assert found["ada"].classifier is found["bob"].classifier
    assert found["odd"].classifier == "not found"
    assert found["ada"].slots[0].value.value is True


def test_a_link_to_an_object_that_is_not_declared_is_refused_by_name():
    with pytest.raises(ValueError, match="names the object 'dune', which is not declared before it"):
        _read("@startuml Object ada ada -- dune : wrote @enduml")
