"""The object model of the object metamodel page: one instance of a Person class."""

from besser.BUML.metamodel.object import AttributeLink, DataValue, Object, ObjectModel
from besser.BUML.metamodel.structural import Class, Property, StringType

# A Person class with a name attribute
name_attr = Property(name="name", type=StringType)
person_class = Class(name="Person", attributes={name_attr})

# Create an instance
john_name = AttributeLink(attribute=name_attr, value=DataValue(classifier=StringType, value="John"))
john = Object(name="john", classifier=person_class, slots=[john_name])

object_model = ObjectModel(name="TestInstances", objects={john})
